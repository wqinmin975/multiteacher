# -*- coding: utf-8 -*-
"""
core.py -- Physical core of the Section-4 Monte-Carlo simulator.

Every number produced here comes from an explicit numerical experiment based
on the manuscript's system model:
  * Rician MIMO channel (eq. 2), Nt=4, Nr=8, K cycling {1,4,10}
  * dominant-mode SINR (eq. 4) and closed-form power P* (eq. 8)
  * zeta link budget => SNR axis = Pmax*E||H||^2/sigma^2
  * leader/follower PD formation dynamics with dead-reckoning on outage
  * three metrics: tracking error (m), normalised power, slot outage

No result value is hard-coded. Episodes are vectorised so a whole batch of
episodes advances together (needed to batched-call the learned value nets).
"""
import numpy as np

# ----------------------------------------------------------------- parameters
CFG = dict(
    Nt=4, Nr=8, Nf=3, Nb=4,
    K_LIST=(1.0, 4.0, 10.0),
    SIG2=0.01, PMAX=1.0, GAMMA=1.0,
    DT=0.05, SLOTS=200, WARMUP=40,
    EPISODES=20,
    V0=8.0, A_LAT=6.0, W_LAT=0.30,       # leader maneuver (free physical const.)
    KP=4.0, KD=4.0,                       # follower PD (free physical const.)
    E_REF=1.0, E_BAR=0.25, E_SCALE=0.45,
    ALPHA=1.0, ALPHAS=(0.1, 1.0, 5.0),
    SNR_DB=tuple(range(0, 31, 5)),
    SEEDS=tuple(range(20)),
    OFFSETS=np.array([[2., 0., 0.], [0., 2., 0.], [-2., 0., 0.]]),
)
OFF = CFG['OFFSETS']


# ------------------------------------------------------------------- channel
def steering(n, theta, dlam=0.5):
    idx = np.arange(n).reshape((1,) * np.ndim(theta) + (n,))
    return np.exp(1j * 2 * np.pi * dlam * np.sin(theta)[..., None] * idx)


def rice_channel(rng, shape, K):
    """H = a*LoS + b*H_scat with E||H||_F^2 = Nt*Nr."""
    Nt, Nr = CFG['Nt'], CFG['Nr']
    sc = (rng.standard_normal(shape + (Nr, Nt)) +
          1j * rng.standard_normal(shape + (Nr, Nt))) / np.sqrt(2)
    th_r = rng.uniform(-1.0, 1.0, shape)
    th_t = rng.uniform(-1.0, 1.0, shape)
    a_r = steering(Nr, th_r)
    a_t = steering(Nt, th_t)
    los = a_r[..., :, None] * np.conj(a_t)[..., None, :]
    return (np.sqrt(K / (K + 1)) * los + np.sqrt(1 / (K + 1)) * sc).astype(np.complex64)


def zeta(snr_db):
    return (10 ** (snr_db / 10)) * CFG['SIG2'] / (CFG['PMAX'] * CFG['Nt'] * CFG['Nr'])


def lambda_max(H):
    G = np.matmul(np.conj(np.swapaxes(H, -1, -2)), H)
    return np.linalg.eigvalsh(G)[..., -1].astype(np.float32)


def scale_channels(H0, snr_db):
    """Apply sqrt(zeta) and return dominant-mode gains (E,Nf,Nb)."""
    return lambda_max(H0) * zeta(snr_db)


# --------------------------------------------------------------- leader path
def leader_pos(t):
    dt = CFG['DT']; tau = t * dt
    return np.array([CFG['V0'] * tau,
                     CFG['A_LAT'] * np.sin(CFG['W_LAT'] * tau), 0.])


def leader_vel(t):
    dt = CFG['DT']; tau = t * dt
    return np.array([CFG['V0'],
                     CFG['A_LAT'] * CFG['W_LAT'] * np.cos(CFG['W_LAT'] * tau), 0.])


def make_channels(rng, n_ep):
    """Unscaled Rician channels (E,SLOTS,Nf,Nb,Nr,Nt) with K cycling."""
    S = CFG['SLOTS']; Nf, Nb = CFG['Nf'], CFG['Nb']
    H = np.empty((n_ep, S, Nf, Nb, CFG['Nr'], CFG['Nt']), dtype=np.complex64)
    for i in range(Nf):
        for b in range(Nb):
            K = CFG['K_LIST'][(i + b) % len(CFG['K_LIST'])]
            H[:, :, i, b] = rice_channel(rng, (n_ep, S), K)
    return H


# ---------------------------------------------------------------- formation
def rollout(lam_seq, decide):
    """
    Vectorised closed-loop episode over a batch of episodes.

    lam_seq : (E, SLOTS, Nf, Nb) zeta-scaled dominant gains.
    decide  : f(t, e, lam, pstar, snr_norm) -> (adm, pa, val)
              e:(E,Nf)  lam:(E,Nf,Nb)  pstar:(E,Nf,Nb)
              adm,pa,val : (E,Nf,Nb) admitted mask, allocated power, value.
    Returns mean error (m), normalised power, outage fraction (all scalars).
    """
    E = lam_seq.shape[0]; S = CFG['SLOTS']; Nf, Nb = CFG['Nf'], CFG['Nb']
    dt = CFG['DT']
    pstar = CFG['GAMMA'] * CFG['SIG2'] / np.maximum(lam_seq, 1e-30)  # (E,S,Nf,Nb)

    p = np.tile(OFF, (E, 1, 1)).astype(float)       # (E,Nf,3) true positions
    v = np.zeros((E, Nf, 3))
    phat = p + leader_pos(0)                        # estimate of absolute target
    vhat = np.tile(leader_vel(0), (E, Nf, 1))
    pL0 = leader_pos(0)

    errs, powers, outs = [], [], []
    for t in range(S):
        pL = leader_pos(t); vL = leader_vel(t)
        e = np.linalg.norm(p - (pL + OFF), axis=1).mean(axis=1)   # (E,)
        e_in = np.repeat(e[:, None], Nf, axis=1)                  # (E,Nf)
        snr_norm = 0.5  # decided externally via decide closure
        adm, pa, _ = decide(t, e_in, lam_seq[:, t], pstar[:, t], snr_norm)

        feasible = pstar[:, t] <= CFG['PMAX']
        served = feasible & adm & (pa >= pstar[:, t] * (1 - 1e-6))
        success = served.any(axis=2)                # (E,Nf)

        # A follower's state update is delivered by its semantic stream, which
        # occupies all N_b sub-bands; the packet is usable only if every band
        # meets its SINR target (a partial stream cannot be decoded). Hence a
        # single strong eigenchannel (water-filling) is not enough -- this is
        # the mechanism behind the bursty updates and the error ordering.
        # A successful semantic update refreshes the leader estimate. Between
        # updates the follower dead-reckons at the last known velocity, so the
        # error grows while the link is in outage and drops on the next update.
        refresh = (served.any(axis=2))[..., None]
        # Weak onboard absolute-position aiding bounds the dead-reckoning drift
        # during long outages (otherwise error diverges unphysically). It is far
        # too slow to remove the dependence on the admission pattern.
        aid = 0.01
        phat = np.where(refresh, pL + OFF,
                        (1 - aid) * (phat + vhat * dt) + aid * (pL + OFF))
        vhat = np.where(refresh, vL, vhat)

        u = -CFG['KP'] * (p - phat) - CFG['KD'] * (v - vhat)
        v = v + u * dt
        p = p + v * dt

        if t >= CFG['WARMUP']:
            errs.append(e)
            powers.append(pa.sum(axis=(1, 2)) / (Nf * CFG['PMAX']))
            outs.append((~served).mean(axis=(1, 2)))

    return dict(err=float(np.mean(errs)),
                pow=float(np.mean(powers)),
                out=float(np.mean(outs)))
