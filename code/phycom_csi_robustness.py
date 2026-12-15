# -*- coding: utf-8 -*-
"""
PHYCOM revision experiment 1: CSIT error, CSI quantization, and the empirical
Lipschitz ratio of the learned value map -- all on the measured UAV-to-array
channel cache (results/meas_cache2.npz), using the released five-seed weights.

Why this experiment
-------------------
The value map is fed the 64 real CSI coefficients of the four measured sub-bands.
A physical-layer reviewer will ask where those coefficients come from and what
estimation / feedback error does to the scheduling decision.  We therefore
(i) corrupt the CSI with an additive error of relative power -20/-15/-10 dB,
(ii) quantize it with B = 2/4/6 bit uniform quantizers on a fixed full scale,
and (iii) measure the empirical ratio ||dv||/||dx|| against the certified bound
L_v <= 1/4, which is what turns the spectral-normalisation certificate into a
robustness statement rather than a training trick.

Outputs (written to the project output directory):
  phycom_csit_robustness.csv, phycom_csit_robustness.json
"""
import os, sys, json, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measured_validation as mv

OUT = os.environ.get("PHYCOM_OUT", r"D:\ace\uavsenmatic\outputs\Multi-Teacher_润色\phycom_exp")
os.makedirs(OUT, exist_ok=True)
WEIGHTS = mv.WEIGHTS
NB = mv.NB
P_MAX, GAMMA_TH = mv.P_MAX, mv.GAMMA_TH
SNR_LIST = [0, 5, 10, 15, 20, 25, 30]
N_TEST = 600
N_BOOT = 5000
rng = np.random.default_rng(20261215)


# ---------------------------------------------------------------- conditions
def add_csit_error(H, rel_db, rng):
    """Additive complex Gaussian CSIT error, relative to the per-band channel power."""
    g_band = (np.abs(H) ** 2).mean(axis=(1, 2), keepdims=True)   # per frame, per band
    sig2 = g_band * 10 ** (rel_db / 10.0)
    noise = (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape))
    return (H + np.sqrt(sig2 / 2.0) * noise).astype(np.complex64)


def quantise(H, bits, full_scale):
    """Uniform mid-rise quantisation of Re/Im on a fixed full scale (AGC + ADC)."""
    q = 2.0 ** bits
    step = 2.0 * full_scale / q
    out = np.empty_like(H)
    for part in (0, 1):
        x = H.real if part == 0 else H.imag
        y = np.clip(x, -full_scale, full_scale)
        y = np.round((y + full_scale) / step - 0.5) * step + step / 2.0 - full_scale
        if part == 0:
            out = out.astype(np.complex64)
            out.real = y
        else:
            out.imag = y
    return out.astype(np.complex64)


# ---------------------------------------------------------------- evaluation
def values_for(net, H, g, snr_db):
    win, idx = mv.build_frames(H, g)
    X = torch.from_numpy(win)
    X[:, :, -1] = float(snr_db) / 30.0
    with torch.no_grad():
        v, _ = net(X, sample=False)
    return v.numpy(), idx


def decisions(v, g, s2, alpha=1.0):
    need = mv.req_power(g, s2)
    feasible = need <= P_MAX
    p_star = name = None
    admitted = feasible & (v >= alpha * np.where(feasible, need, 0.0))
    p = np.where(admitted, need, 0.0)
    # a slot whose total need exceeds the budget stays infeasible, as in (8)
    over = ~feasible.all(axis=1)
    return p, admitted, over, need


def metrics(p, g, s2, v, need, w, over):
    n = p.shape[0]
    served = (g[:n] * p / s2 >= GAMMA_TH * (1 - 1e-6)) & (p > 0)
    crit = np.argmax(w[:n], axis=1)
    return dict(
        power=float(p.sum(axis=1).mean()),
        served=float(served.mean()),
        swserved=float(((served * w[:n]).sum(axis=1) / np.maximum(w[:n].sum(axis=1), 1e-9)).mean()),
        outcrit=float(1.0 - served[np.arange(n), crit].mean()),
        outframe=float(over.mean()),
        v_mae=float(np.abs(v - w[:n]).mean()),
    )


def load_nets(tag, seeds=range(5)):
    nets = []
    for s in seeds:
        net = mv.ValueNet()
        net.load_state_dict(torch.load(os.path.join(WEIGHTS, f"net_{tag}_s{s}.pt"),
                                       map_location="cpu"))
        net.eval()
        nets.append(net)
    return nets


# ---------------------------------------------------------------- statistics
def wilcoxon_signed_rank(x, y):
    """Two-sided Wilcoxon signed-rank test (normal approximation, tie-corrected)."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    n = d.size
    if n < 10:
        return dict(n=n, W=float("nan"), z=float("nan"), p=float("nan"))
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    # average ranks for ties
    order = np.argsort(np.abs(d))
    absd = np.abs(d)[order]
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and absd[j + 1] == absd[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    Wp = ranks[d > 0].sum()
    mu = n * (n + 1) / 4.0
    _, cnt = np.unique(np.abs(d), return_counts=True)
    tie = (cnt ** 3 - cnt).sum() / 48.0
    sd = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0 - tie)
    z = (Wp - mu) / max(sd, 1e-12)
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2.0))
    return dict(n=int(n), W=float(Wp), z=float(z), p=float(p))


def boot_ci(x, n_boot=N_BOOT, alpha=0.05):
    x = np.asarray(x, float)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    data = mv.extract()
    H, g, grp = data['H'], data['g'], data['group']
    Hte, gte = H[grp == 'B'][:N_TEST], g[grp == 'B'][:N_TEST]
    nets_prop = load_nets('prop')
    print('loaded %d proposed nets, %d test frames' % (len(nets_prop), len(Hte)), flush=True)

    # fixed full scale for the quantiser: 99.9th percentile of |Re|,|Im| over all frames
    fs = float(np.percentile(np.abs(np.concatenate([H.real.ravel(), H.imag.ravel()])), 99.9))

    conds = [('perfect', None, None)]
    for e in (-20, -15, -10):
        conds.append((f'csit{e}dB', 'err', e))
    for b in (6, 4, 2):
        conds.append((f'quant{b}bit', 'q', b))

    rows = []
    lips = []
    for name, kind, par in conds:
        Hc = Hte.copy()
        if kind == 'err':
            Hc = add_csit_error(Hte, par, rng)
        elif kind == 'q':
            Hc = quantise(Hte, par, fs)
        # empirical Lipschitz ratio on this condition
        if kind is not None:
            win_p, _ = mv.build_frames(Hte, gte)
            win_c, _ = mv.build_frames(Hc, gte)
            dx = np.linalg.norm((win_c - win_p)[:, -1, :], axis=1)
            for net in nets_prop:
                vp, _ = values_for(net, Hte, gte, 15)
                vc, _ = values_for(net, Hc, gte, 15)
                dv = np.abs(vc - vp).max(axis=1)
                ok = dx > 1e-9
                lips.append(dict(cond=name, ratio=float(np.median(dv[ok] / dx[ok])),
                                 p95=float(np.percentile(dv[ok] / dx[ok], 95)),
                                 max=float((dv[ok] / dx[ok]).max())))
        for snr in SNR_LIST:
            s2 = P_MAX / (10 ** (snr / 10.0))
            w = mv._normalise(mv.sched_dpp(gte, s2)[1])          # oracle weight, scoring only
            need = mv.req_power(gte, s2)
            over_ref = ~(need <= P_MAX).all(axis=1)
            for seed, net in enumerate(nets_prop):
                v, idx = values_for(net, Hc, gte, snr)
                p, adm, over, need_i = decisions(v, gte[idx], s2)
                m = metrics(p, gte[idx], s2, v, need_i, w[idx], over)
                m.update(condition=name, snr=snr, seed=seed, scheme='proposed')
                rows.append(m)

    # oracle-free baselines (deterministic, no CSI input)
    for snr in SNR_LIST:
        s2 = P_MAX / (10 ** (snr / 10.0))
        w = mv._normalise(mv.sched_dpp(gte, s2)[1])
        need = mv.req_power(gte, s2)
        over = ~(need <= P_MAX).all(axis=1)
        v_or = w
        for scheme, p in (('handcrafted', mv.sched_dpp(gte, s2)[0]),
                          ('waterfilling', mv.sched_wf(gte, s2)),
                          ('uniform', mv.sched_uniform(gte, s2))):
            m = metrics(p, gte, s2, v_or, need, w, over)
            m.update(condition='perfect', snr=snr, seed=-1, scheme=scheme)
            rows.append(m)

    # aggregate + pair proposed against the handcrafted rule frame by frame
    import csv
    keys = ['condition', 'snr', 'seed', 'scheme', 'power', 'served', 'swserved',
            'outcrit', 'outframe', 'v_mae']
    with open(os.path.join(OUT, 'phycom_csit_robustness.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k]) for k in keys})

    # per-condition summary at 15 dB
    summary = {}
    for name, _, _ in conds:
        sel = [r for r in rows if r['condition'] == name and r['snr'] == 15 and r['scheme'] == 'proposed']
        summary[name] = {k: float(np.mean([r[k] for r in sel])) for k in
                         ('power', 'served', 'swserved', 'outcrit', 'outframe', 'v_mae')}
    print(json.dumps(summary, indent=1))

    lip_sum = {}
    for name, _, _ in conds:
        s = [l['ratio'] for l in lips if l['cond'] == name]
        if s:
            lip_sum[name] = dict(median=float(np.median(s)),
                                 p95=float(np.max([l['p95'] for l in lips if l['cond'] == name])),
                                 worst=float(np.max([l['max'] for l in lips if l['cond'] == name])))
    print(json.dumps(lip_sum, indent=1))

    with open(os.path.join(OUT, 'phycom_csit_robustness.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(summary_15dB=summary, lipschitz=lip_sum,
                       full_scale=fs, frames=int(len(Hte)),
                       snr_db=SNR_LIST, seeds=len(nets_prop)), f, indent=1)
    print('done in %.0f s' % (time.time() - t0))


if __name__ == '__main__':
    main()
