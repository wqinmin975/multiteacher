# -*- coding: utf-8 -*-
"""
Measurement-based validation on the KU Leuven MaMIMO-UAV 3D CSI dataset.

Why the surrogate is built this way
-----------------------------------
The campaign measures an uplink from a *single-antenna* drone to a 64-element
base-station patch array over 100 subcarriers (18 MHz, 2.61 GHz).  A single
transmit antenna cannot excite more than one spatial mode, so a synthetic
8 x 4 spatial MIMO matrix cannot be extracted from these files.  What the
measurement does provide, per snapshot, is:

  * the 8-element receive channel vector h_b(f) of four 4.5 MHz sub-bands
    (MMO/OFDMA resource blocks with measured frequency selectivity),
  * the per-band link gain g_b = sum_f ||h_b(f)||^2, i.e. the true path loss
    and frequency-selective fading of the flight,
  * the measured Rice factor and the measured spatial correlation of the array.

The scheduler is therefore replayed over 4 measured frequency bands, each band
carrying one semantic stream, with the closed-form SINR-target allocation of the
paper (P* = gamma_th sigma^2 / g).  Every gain used below is measured; nothing
is synthesised.
"""
import os, re, json, time
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm

DATA = r"E:\U2UData-2\MaMIMO-UAV_3D_CSI"
OUT = r"D:\ace\uavsenmatic"
TMP = os.path.join(OUT, ".tmp")

ANT = list(range(8))          # 8-element subarray of the 64-element patch
BANDS = [(0, 25), (25, 50), (50, 75), (75, 100)]
NB = len(BANDS)
W, DS, BETA_IB = 5, 8, 0.1
SEEDS = [0, 1, 2, 3, 4]
SNR_DB = np.arange(0, 31, 5)
P_MAX, GAMMA_TH, SIG2 = 1.0, 1.0, 0.01
ALPHAS = [0.1, 1.0, 5.0]
LABEL_SNR = [5, 15, 25]

FILES = [
    ("20230316_154153_n64_l1_s50000_sr2_f2.610G_g30.0.bin", 50, "A"),
    ("20230316_160527_n64_l1_s50000_sr2_f2.610G_g30.0.bin", 50, "A"),
    ("20220621_094410_n64_l1_s40000_sr1_f2.610G_g15.0.bin", 40, "B"),
    ("20220621_130754_n64_l1_s40000_sr2_f2.610G_g15.0.bin", 40, "B"),
]
TRAIN_GROUP, TEST_GROUP = "A", "B"


# ------------------------------------------------------------------ data loading
def read_config(fn):
    parts = re.findall(r'[^,_]+', os.path.basename(fn))
    return dict(antennas=int(parts[2][1:]), symbols=int(parts[4][1:]))


def read_snapshots(path, step):
    cfg = read_config(path)
    M, F = cfg['antennas'], 100
    n = cfg['symbols'] // step
    H = np.empty((n, M, F), dtype=np.complex64)
    sym_len = M * F
    with open(path, 'rb') as f:
        for k in range(n):
            f.seek(k * step * 4 * sym_len)
            t = np.frombuffer(f.read(4 * sym_len), dtype='>i2').astype(np.float32) * 2 ** -8
            x = t[1::2] + 1j * t[0::2]
            H[k] = x.reshape(F, M).T
    return H


def extract():
    cache = os.path.join(TMP, "meas_cache2.npz")
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    Hb_all, g_all, grp, Kf, sel, corr = [], [], [], [], [], []
    for fn, step, g in FILES:
        print(f"  reading {fn} (step {step})", flush=True)
        Hs = read_snapshots(os.path.join(DATA, fn), step)[:, ANT, :]     # n x 8 x 100
        a = np.abs(Hs) ** 2
        mu1, mu2 = a.mean(axis=(1, 2)), (a ** 2).mean(axis=(1, 2))
        var = np.maximum(mu2 - mu1 ** 2, 1e-30)
        Kf.append(np.sqrt(var) / np.maximum(mu1 - np.sqrt(var), 1e-12))
        # per-band coherent channel (feature) and incoherent gain (link budget)
        hb = np.stack([Hs[:, :, s:e].mean(axis=2) for s, e in BANDS], axis=2)
        gb = np.stack([a[:, :, s:e].sum(axis=(1, 2)) for s, e in BANDS], axis=1)
        Hb_all.append(hb); g_all.append(gb); grp += [g] * len(hb)
        sel.append(10 * np.log10(gb.max(axis=1) / np.maximum(gb.min(axis=1), 1e-20)))
        corr.append(np.abs((Hs[:, 0:1, :].conj() * Hs[:, 1:, :]).mean(axis=2)) /
                    np.sqrt(a[:, 0, :].mean(1)[:, None] * a[:, 1:, :].mean(2)))
    Hb = np.concatenate(Hb_all); gb = np.concatenate(g_all)
    gbar = gb.mean()
    Hb = Hb / np.sqrt(gbar)          # normalise so that mean band gain = 1
    gb = gb / gbar
    data = dict(H=Hb.astype(np.complex64), g=gb.astype(np.float32),
                group=np.array(grp), K=np.concatenate(Kf),
                sel=np.concatenate(sel), corr=np.concatenate(corr))
    np.savez_compressed(cache, **data)
    return data


# ------------------------------------------------------------------ schedulers
def req_power(g, sig2):
    """Closed-form SINR-target power of the paper, band by band."""
    return GAMMA_TH * sig2 / np.maximum(g, 1e-30)


def sched_uniform(g, sig2):
    """Equal power split, independent of the channel (power-blind baseline)."""
    return np.full_like(g, P_MAX / NB)


def sched_wf(g, sig2):
    """Water-filling over the four measured bands (rate maximisation)."""
    p = np.zeros_like(g)
    s2 = np.full(g.shape[0], sig2) if np.isscalar(sig2) else np.asarray(sig2).reshape(-1)
    for k in range(g.shape[0]):
        lo, hi = 0.0, 1e6
        for _ in range(80):
            mu = 0.5 * (lo + hi)
            pk = np.maximum(0.0, 1.0 / mu - s2[k] / g[k])
            if pk.sum() > P_MAX:
                lo = mu
            else:
                hi = mu
        p[k] = np.maximum(0.0, 1.0 / ((lo + hi) / 2) - s2[k] / g[k])
    return np.minimum(p, P_MAX)


def sched_target_all(g, sig2):
    """Greedy SINR-target allocation over every band, budget permitting."""
    need = req_power(g, sig2)
    p = np.zeros_like(g)
    left = np.full(g.shape[0], P_MAX)
    for b in range(NB):
        p[:, b] = np.minimum(need[:, b], left)
        left = np.maximum(left - p[:, b], 0.0)
    return p


def _prioritise(g, sig2, val):
    """Allocate the required power to bands in order of value, budget permitting."""
    need = req_power(g, sig2)
    # greedy knapsack on value density v_b / P_b, i.e. on v(x) - alpha * P
    order = np.argsort(-(val / np.maximum(need, 1e-12)), axis=1)
    p = np.zeros_like(g)
    left = np.full(g.shape[0], P_MAX)
    row = np.arange(g.shape[0])
    for j in range(NB):
        b = order[:, j]
        ok = need[row, b] <= left
        p[row, b] = np.where(ok, need[row, b], 0.0)
        left = np.where(ok, left - need[row, b], left)
    return p


def _normalise(v):
    """Map arbitrary real values to [0, 1] per row without division by zero.

    Positive rows keep the original min-max behaviour (v / row_max, clipped to
    [0, 1]).  Rows where every entry is <= 0 use a logistic compression so the
    target stays strictly inside (0, 0.5] and no -1e12 outlier is produced.
    """
    v = np.asarray(v, dtype=np.float64)
    vmax = v.max(axis=1, keepdims=True)
    pos = np.clip(v / np.maximum(vmax, 1e-12), 0.0, 1.0)
    neg = 0.5 / (1.0 + np.exp(-v))
    return np.where(vmax > 0, pos, neg)


def sched_dpp(g, sig2, alphas=None):
    """Hand-crafted DPP value: analytic marginal gain minus alpha * power."""
    need = req_power(g, sig2)
    r = np.log2(1 + g * (P_MAX / NB) / sig2)
    if alphas is None:
        val = r - 1.0 * (P_MAX / NB)
        val = _normalise(val)
        return _prioritise(g, sig2, val), val
    out = []
    for a in alphas:
        v = _normalise(r - a * (P_MAX / NB))
        out.append(v)
    return out


# ------------------------------------------------------------------ value network
class ValueNet(nn.Module):
    def __init__(self, nf=66, nt=NB, ds=DS, beta=BETA_IB):
        super().__init__()
        self.beta = beta
        self.conv1 = spectral_norm(nn.Conv1d(nf, 32, 3, padding=1))
        self.conv2 = spectral_norm(nn.Conv1d(32, 32, 3, padding=1))
        self.enc = spectral_norm(nn.Linear(64, 2 * ds))
        self.sem = spectral_norm(nn.Linear(ds, ds))
        self.val = spectral_norm(nn.Linear(ds, nt))

    def forward(self, x, sample=True):
        x = x.transpose(1, 2)                       # (N, F, W)
        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1)
        mu, lv = self.enc(h).chunk(2, dim=1)
        lv = torch.clamp(lv, -6, 3)
        std = torch.exp(0.5 * lv)
        z = mu + std * torch.randn_like(std) if sample else mu
        v = torch.relu(self.val(torch.relu(self.sem(z)))) + 1e-3
        kl = 0.5 * (mu ** 2 + std ** 2 - 2 * lv - 1).sum(1)
        return v, kl


def build_frames(H, g):
    """Build W x F input windows per sample.

    Channels: [Re(H) 32 | Im(H) 32 | SNR_scalar | g_scalar]  -> 66 channels.
    The g channel carries the per-band log gain (band-mean dB / 10); the SNR
    channel is a placeholder filled per evaluation SNR so that the gain and
    SNR never overwrite each other (P2 fix).
    """
    S = H.shape[0]
    feat = np.concatenate([H.real.reshape(S, -1), H.imag.reshape(S, -1)], axis=1).astype(np.float32)
    gg = (10 * np.log10(np.maximum(g, 1e-20)).mean(axis=1) / 10).astype(np.float32)[:, None]
    snr = np.full((S, 1), 0.5, dtype=np.float32)
    feat = np.concatenate([feat, gg, snr], axis=1)   # (S, 66)
    win = np.stack([feat[i:i + S - W + 1] for i in range(W)], axis=1)
    return win, np.arange(W - 1, S)


def teacher_targets(Hsub, gsub, snrs=LABEL_SNR, alphas=ALPHAS, single=False):
    Y, SG = [], []
    for snr in snrs:
        s2 = P_MAX / (10 ** (snr / 10))
        V = np.stack(sched_dpp(gsub, s2, alphas=[1.0] if single else alphas), axis=1)
        Y.append(V.mean(axis=1))
        SG.append(V.std(axis=1) if V.shape[1] > 1 else np.full(V.shape[:2], 0.06))
    return np.stack(Y, axis=1), np.stack(SG, axis=1)


def train_nets(Htr, gtr, tag, seeds=SEEDS, epochs=60, bs=32, lr=1e-3, single=False):
    win, idx = build_frames(Htr, gtr)
    Y, SG = teacher_targets(Htr[idx], gtr[idx], single=single)
    if single:
        SG = np.full_like(Y, 0.06)
    Y = Y.astype(np.float32); SG = SG.astype(np.float32)
    nets, curves = [], []
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        net = ValueNet()
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        X, Yt, SGt = torch.from_numpy(win), torch.from_numpy(Y), torch.from_numpy(SG)
        hist = []
        for ep in range(epochs):
            perm = torch.randperm(X.shape[0]); tot = 0.0
            for b in range(0, X.shape[0], bs):
                bi = perm[b:b + bs]; loss = 0.0
                for si, snr in enumerate(LABEL_SNR):
                    xb = X[bi].clone(); xb[:, :, -1] = snr / 30.0
                    v, kl = net(xb, True)
                    sg2 = SGt[bi, si] ** 2 + 1e-2
                    loss = loss + (0.5 * ((v - Yt[bi, si]) ** 2 / sg2 + torch.log(sg2)).mean()
                                   + BETA_IB * kl.mean()) / len(LABEL_SNR)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                tot += float(loss.detach()) * len(bi)
            hist.append(tot / X.shape[0])
        nets.append(net); curves.append(hist)
        torch.save(net.state_dict(), os.path.join(TMP, f'net_{tag}_s{seed}.pt'))
    return nets, np.array(curves)


def net_values(net, H, g, snr_db):
    win, idx = build_frames(H, g)
    X = torch.from_numpy(win)
    X[:, :, -1] = float(snr_db) / 30.0
    with torch.no_grad():
        v, _ = net(X, sample=False)
    return v.numpy(), idx


# ------------------------------------------------------------------ evaluation
def _metrics(p, g, s2, w, need, tol=1e-6):
    n = p.shape[0]
    sinr = g[:n] * p / s2
    served = (sinr >= GAMMA_TH * (1 - tol)) & (p > 0)
    sw = (served * w[:n]).sum(axis=1) / np.maximum(w[:n].sum(axis=1), 1e-9)
    crit = np.argmax(w[:n], axis=1)
    outcrit = 1.0 - served[np.arange(n), crit].mean()
    return dict(pow=float(p.sum(axis=1).mean()), served=float(served.mean()),
                swserved=float(sw.mean()), outcrit=float(outcrit),
                outage=float((need[:n] > P_MAX).any(axis=1).mean()))


def evaluate(Hte, gte, nets_single, nets_prop):
    res = {}
    for snr in SNR_DB:
        s2 = P_MAX / (10 ** (snr / 10))
        need = req_power(gte, s2)
        w_all = _normalise(sched_dpp(gte, s2)[1])      # oracle weight, scoring only
        summ = {}
        summ['Uniform'] = _metrics(sched_uniform(gte, s2), gte, s2, w_all, need)
        summ['Water-filling'] = _metrics(sched_wf(gte, s2), gte, s2, w_all, need)
        summ['Handcrafted DPP'] = _metrics(sched_dpp(gte, s2)[0], gte, s2, w_all, need)

        for label, nets in (('Single-teacher', nets_single), ('Proposed', nets_prop)):
            per_seed = []
            for net in nets:
                v, idx = net_values(net, Hte, gte, snr)
                p = _prioritise(gte[idx], s2, _normalise(v))
                per_seed.append(_metrics(p, gte[idx], s2, w_all[idx], need[idx]))
            keys = per_seed[0].keys()
            summ[label] = {k: float(np.mean([d[k] for d in per_seed])) for k in keys}
            summ[label].update({k + '_std': float(np.std([d[k] for d in per_seed]))
                                for k in keys})
        res[float(snr)] = summ
    return res


def main():
    t0 = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    data = extract()
    H, g, grp = data['H'], data['g'], data['group']
    print('frames', H.shape, {k: int((grp == k).sum()) for k in set(grp)})
    Htr, gtr = H[grp == TRAIN_GROUP], g[grp == TRAIN_GROUP]
    Hte, gte = H[grp == TEST_GROUP][:600], g[grp == TEST_GROUP][:600]

    print('training multi-teacher heads ...', flush=True)
    nets_prop, curves = train_nets(Htr, gtr, 'prop')
    print('training single-teacher head ...', flush=True)
    nets_single, _ = train_nets(Htr, gtr, 'single', single=True)

    print('evaluating ...', flush=True)
    res = evaluate(Hte, gte, nets_single, nets_prop)
    summary = dict(frames=dict(train=int(len(Htr)), test=int(len(Hte))),
                   K_median_db=float(10 * np.log10(np.median(data['K']))),
                   sel_median_db=float(np.median(data['sel'])),
                   corr_median=float(np.median(data['corr'])),
                   results=res)
    with open(os.path.join(TMP, 'measured_results.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1)
    np.save(os.path.join(TMP, 'train_curves.npy'), curves)
    np.save(os.path.join(TMP, 'meas_stats.npy'),
            np.stack([data['K'], data['sel'], data['corr']], axis=1))
    np.save(os.path.join(TMP, 'band_gain.npy'), gte)
    for k, v in res.items():
        print('SNR', k)
        for m, x in v.items():
            print('   %-24s pow %.3f served %.3f sw %.3f out %.3f' % (m, x['pow'], x['served'], x['swserved'], x['outage']))
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
