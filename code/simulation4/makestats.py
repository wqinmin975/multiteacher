# -*- coding: utf-8 -*-
"""Finalise 20-seed statistics: bootstrap CI + paired Wilcoxon + BH-FDR, and
write the standalone LaTeX significance table (stats_table.tex)."""
import json, os
import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
SNRS = ['0', '5', '10', '15', '20', '25', '30']
METRICS = ['err', 'pow', 'out']
SCHEMES = ['proposed', 'single', 'task', 'ablA', 'ablB', 'ablC',
           'handcrafted', 'dqn', 'ppo', 'wf', 'wmmse']
LABEL = {'single': 'Single-teacher', 'task': 'Task-only', 'ablA': 'Abl. A',
         'ablB': 'Abl. B', 'ablC': 'Abl. C', 'handcrafted': 'Handcrafted DPP',
         'dqn': 'DQN', 'ppo': 'PPO', 'wf': 'Water-filling', 'wmmse': 'WMMSE'}
NBOOT, ALPHA = 10000, 0.05


def bootstrap_ci(x, nboot=NBOOT, alpha=ALPHA, seed=12345):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(nboot, len(x)))].mean(axis=1)
    return float(np.percentile(m, 100 * alpha / 2)), float(np.percentile(m, 100 * (1 - alpha / 2)))


def rank_biserial(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = st.rankdata(np.abs(d))
    rp, rn = r[d > 0].sum(), r[d < 0].sum()
    return float((rp - rn) / (rp + rn))


def bh_fdr(p):
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    q = np.empty(n); prev = 1.0
    for i in range(n - 1, -1, -1):
        k = order[i]; prev = min(prev, p[k] * n / (i + 1)); q[k] = prev
    return q


def main():
    d = json.load(open(os.path.join(HERE, 'results.json'), encoding='utf-8'))
    raw = {}
    for snr in SNRS:
        raw[snr] = {k: {m: np.array([r[m] for r in d['results'][snr][k]['raw']])
                        for m in METRICS} for k in SCHEMES if d['results'][snr][k].get('raw')}

    out = {'meta': d['meta'], 'alpha': ALPHA, 'nboot': NBOOT, 'ci': {}, 'tests': {}}
    for snr in SNRS:
        out['ci'][snr] = {}
        for m in METRICS:
            out['ci'][snr][m] = {}
            for k in SCHEMES:
                if k not in raw[snr]:
                    continue
                x = raw[snr][k][m]
                lo, hi = bootstrap_ci(x)
                out['ci'][snr][m][k] = {'mean': float(x.mean()), 'std': float(x.std(ddof=1)),
                                        'ci95': [lo, hi]}
        out['tests'][snr] = {}
        for m in METRICS:
            others = [k for k in SCHEMES if k != 'proposed' and k in raw[snr]]
            rows, pv = [], []
            for k in others:
                try:
                    w = st.wilcoxon(raw[snr]['proposed'][m], raw[snr][k][m],
                                    alternative='two-sided', zero_method='wilcox')
                    stat, p = float(w.statistic), float(w.pvalue)
                except ValueError:
                    stat, p = 0.0, 1.0
                rbc = rank_biserial(raw[snr]['proposed'][m], raw[snr][k][m])
                rows.append((k, stat, p, rbc)); pv.append(p)
            q = bh_fdr(pv)
            out['tests'][snr][m] = {}
            for (k, stat, p, rbc), qv in zip(rows, q):
                out['tests'][snr][m][k] = {'stat': stat, 'p': p, 'q': float(qv),
                                           'rbc': rbc, 'significant': bool(qv < ALPHA)}
    # effect size / discordant-seed summary for the two training-regularisation ablations
    out['ablations_neutral'] = {}
    for m in METRICS:
        disc = []
        for snr in SNRS:
            for k in ('ablA', 'ablB'):
                a, b = raw[snr]['proposed'][m], raw[snr][k][m]
                n_disc = int(np.sum(np.sign(a - b) > 0))  # seeds on which proposed has the smaller value
                sign = -1 if m != 'pow' else 1            # smaller is better for err/out, not for pow
                n_better = int(np.sum(sign * (a - b) > 0)) if m != 'pow' else int(np.sum((a - b) < 0))
                disc.append((snr, k, n_better, int(np.sum((a - b) == 0))))
        out['ablations_neutral'][m] = disc
    json.dump(out, open(os.path.join(HERE, 'stats_summary.json'), 'w', encoding='utf-8'), indent=1)

    # ---- LaTeX table: 15 dB err/out significance per scheme ----
    t = out['tests']['15']
    lines = [r'\begin{table}[htbp]', r'\centering',
             r'\caption{Paired Wilcoxon signed-rank tests of the proposed scheduler against every other scheme at SNR = 15 dB over twenty seeds. $p$ is the two-sided test value and $q$ the Benjamini--Hochberg adjusted value within each metric family; $\rho_{\mathrm{rb}}$ is the rank--biserial effect size, negative when the proposal has the smaller error.}',
             r'\label{tab:s}',
             r'\scriptsize',
             r'\begin{tabularx}{\columnwidth}{lYYY}',
             r'\toprule', r'Scheme & $p$ (error) & $q$ (error) & $\rho_{\mathrm{rb}}$ (error) \\', r'\midrule']
    for k in ['single', 'task', 'ablA', 'ablB', 'ablC', 'handcrafted', 'dqn', 'ppo', 'wf', 'wmmse']:
        r = t['err'][k]
        lines.append(f"{LABEL[k]} & {r['p']:.2g} & {r['q']:.2g} & {r['rbc']:+.2f}" + ('$^*$' if r['significant'] else '') + r' \\')
    lines += [r'\bottomrule', r'\end{tabularx}', r'\end{table}',
              r'% $^*$ marks $q<0.05$ after Benjamini--Hochberg control within the metric family.']
    open(os.path.join(HERE, 'stats_table.tex'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('wrote stats_summary.json and stats_table.tex')
    print('\n'.join(lines[:16]))


if __name__ == '__main__':
    main()
