# -*- coding: utf-8 -*-
"""Figures for the measurement-based validation section."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TMP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 8,
    'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'axes.linewidth': 0.8,
})

res = json.load(open(os.path.join(TMP, 'measured_results.json'), encoding='utf-8'))
stats = np.load(os.path.join(TMP, 'meas_stats.npy'))     # K, band-gain spread dB, |corr|

snr = np.array(sorted(float(k) for k in res['results'].keys()))
R = {s: res['results'][str(float(s))] for s in snr}

METHODS = ['Uniform', 'Water-filling', 'Handcrafted DPP',
           'Single-teacher', 'Proposed']
STYLE = {
    'Uniform':                 dict(c='#7f7f7f', ls=':',  m='v', lw=1.0, lab='Uniform'),
    'Water-filling':           dict(c='#1f77b4', ls='--', m='^', lw=1.1, lab='Water-filling'),
    'Handcrafted DPP':         dict(c='#ff7f0e', ls='-',  m='D', lw=1.1, lab='Hand-crafted DPP'),
    'Single-teacher':          dict(c='#9467bd', ls='--', m='o', lw=1.1, lab='Single-teacher'),
    'Proposed':                dict(c='k',       ls='-',  m='*', lw=1.6, lab='Proposed (multi-teacher)'),
}


def panel_curve(ax, key, ylabel):
    for m in METHODS:
        y = np.array([R[s][m][key] for s in snr])
        st = STYLE[m]
        ax.plot(snr, y, color=st['c'], ls=st['ls'], lw=st['lw'], marker=st['m'], ms=3.0,
                mfc=st['c'], mec=st['c'], label=st['lab'],
                zorder=6 if m == 'Proposed' else 2,
                markevery=1 if m == 'Proposed' else 2)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel(ylabel)
    ax.set_xticks(snr)
    ax.grid(alpha=0.25, lw=0.5)


def cdf(ax, x, color, label, **kw):
    xs = np.sort(x[np.isfinite(x)])
    ys = np.arange(1, len(xs) + 1) / len(xs)
    ax.plot(xs, ys, color=color, lw=1.3, label=label, **kw)


# ---------------------------------------------------------------- Fig. 3
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.62))
ax = axs[0]
K = 10 * np.log10(np.maximum(stats[:, 0], 1e-6))
cdf(ax, np.clip(K, -15, 20), '#d62728', 'measured')
for kdb in (0, 6, 10):
    ax.axvline(kdb, color='0.55', ls='--', lw=0.7, zorder=0)
    ax.text(kdb + 0.25, 0.03, f'{kdb} dB', fontsize=6.0, color='0.35', rotation=90,
            va='bottom')
ax.set_xlim(-15, 20); ax.set_ylim(0, 1.04)
ax.set_xlabel('Rice factor $K$ (dB)'); ax.set_ylabel('CDF')
ax.set_title('(a) Small-scale fading', fontsize=8)
ax.grid(alpha=0.25, lw=0.5)

ax = axs[1]
cache = np.load(os.path.join(TMP, 'meas_cache2.npz'), allow_pickle=True)
g_all = cache['g']
rel = 10 * np.log10(g_all / np.median(g_all, axis=0, keepdims=True))
cdf(ax, np.clip(rel.ravel(), -30, 15), '#1f77b4', 'measured')
ax.axvline(np.median(rel), color='k', lw=0.8)
p10, p90 = np.percentile(rel, 10), np.percentile(rel, 90)
ax.text(-24, 0.55, f'10–90% range\n{p10:.0f} to {p90:.0f} dB', fontsize=6.3)
ax.set_xlim(-25, 10); ax.set_ylim(0, 1.04)
ax.set_xlabel('Per-band gain relative to median (dB)')
ax.set_ylabel('CDF')
ax.set_title('(b) Temporal fading depth', fontsize=8)
ax.grid(alpha=0.25, lw=0.5)

ax = axs[2]
cdf(ax, np.clip(stats[:, 2], 0, 1), '#2ca02c', 'measured')
ax.axvline(np.median(stats[:, 2]), color='k', lw=0.8)
ax.text(np.median(stats[:, 2]) + 0.02, 0.6,
        f'median {np.median(stats[:, 2]):.2f}', fontsize=6.3)
ax.axvline(0.0, color='0.55', ls='--', lw=0.7)
ax.text(0.03, 0.1, 'i.i.d.\n(reference)', fontsize=6.0, color='0.35')
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.04)
ax.set_xlabel('Inter-element correlation'); ax.set_ylabel('CDF')
ax.set_title('(c) Spatial correlation', fontsize=8)
ax.grid(alpha=0.25, lw=0.5)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(os.path.join(OUT, 'fig3.png'), dpi=300, bbox_inches='tight')
plt.close(fig)

# ---------------------------------------------------------------- Fig. 4
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.62))
ax = axs[0]
panel_curve(ax, 'pow', r'Average power ($P_{\max}$)')
ax.set_ylim(0, 1.05)
ax.set_title('(a) Transmit power', fontsize=8)

ax = axs[1]
panel_curve(ax, 'swserved', 'Semantic-weighted served fraction')
ax.set_ylim(0, 1.05)
ax.set_title('(b) Task-relevant service', fontsize=8)

ax = axs[2]
panel_curve(ax, 'outcrit', 'Critical-band outage')
ax.set_yscale('log'); ax.set_ylim(1e-3, 1.05)
ax.set_title('(c) Critical-band outage', fontsize=8)

h, l = [], []
for a in axs:
    for handle, lab in zip(*a.get_legend_handles_labels()):
        if lab not in l:
            h.append(handle); l.append(lab)
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7,
           handlelength=2.2, columnspacing=1.4, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(pad=0.3, w_pad=0.8, rect=[0, 0.11, 1, 1])
fig.savefig(os.path.join(OUT, 'fig4.png'), dpi=300, bbox_inches='tight')
plt.close(fig)
print('figures written')

print(json.dumps({m: {k: round(v, 3) for k, v in R[15][m].items()} for m in METHODS}, indent=1))
