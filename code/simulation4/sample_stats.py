# -*- coding: utf-8 -*-
"""Paired statistical inference for the training-set size reduction curve.

For each SNR and metric: bootstrap 95% CI of the mean at each size, and paired
Wilcoxon signed-rank tests of each reduced size against the full 6000-window
configuration (BH-FDR corrected within each metric-SNR family of 3 tests).
"""
import json, os
import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'sample_efficiency.json'), encoding='utf-8'))
SIZES = D['meta']['sizes']; SNRS = D['meta']['snrs']
METRICS = ('err', 'pow', 'out')
reduced = [n for n in SIZES if n != 6000]


def bh(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for i in range(n - 1, -1, -1):
        k = order[i]; prev = min(prev, p[k] * n / (i + 1)); q[k] = prev
    return q


def ci(x, nb=10000, seed=11):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


out = {'meta': D['meta'], 'ci': {}, 'tests': {}}
lines = []
for snr in SNRS:
    k = str(snr)
    out['ci'][k] = {}; out['tests'][k] = {}
    for m in METRICS:
        out['ci'][k][m] = {}
        for n in SIZES:
            v = [r[m] for r in D['results'][k][str(n)]['raw']]
            out['ci'][k][m][str(n)] = {'mean': float(np.mean(v)), 'ci95': ci(v)}
        full = np.array([r[m] for r in D['results'][k]['6000']['raw']])
        rows, ps = [], []
        for n in reduced:
            x = np.array([r[m] for r in D['results'][k][str(n)]['raw']])
            try:
                p = float(st.wilcoxon(x, full, alternative='two-sided').pvalue)
            except ValueError:
                p = 1.0
            rows.append((n, p)); ps.append(p)
        qs = bh(ps)
        out['tests'][k][m] = {}
        for (n, p), q in zip(rows, qs):
            out['tests'][k][m][str(n)] = {
                'p': p, 'q': float(q), 'significant': bool(q < 0.05),
                'delta_mean': out['ci'][k][m][str(n)]['mean'] - out['ci'][k][m]['6000']['mean']}
            lines.append(f'{snr:>2}dB {m:<3} N={n:<4} vs 6000: p={p:.3g} q={q:.3g} '
                         f'delta={out["tests"][k][m][str(n)]["delta_mean"]:+.4f} '
                         f'{"*" if q < 0.05 else ""}')
json.dump(out, open(os.path.join(HERE, 'sample_stats.json'), 'w', encoding='utf-8'), indent=1)
open(os.path.join(HERE, 'sample_stats.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('wrote sample_stats.json / .txt')
print('\n'.join(lines[:20]))
