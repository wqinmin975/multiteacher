# -*- coding: utf-8 -*-
"""Training-set size reduction curves from sample_efficiency.json.

Three panels (error / power / outage) versus the number of training windows
(600, 1200, 3000, 6000, log x-axis), one line per SNR; the 15 dB line carries
a 95% bootstrap interval band.  Outputs PNG (300 dpi) and a vector PDF.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
D = json.load(open(os.path.join(HERE, 'sample_efficiency.json'), encoding='utf-8'))
SIZES = D['meta']['sizes']
SNRS = D['meta']['snrs']
RES = D['results']

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans'],
    'font.size': 8, 'axes.linewidth': 0.8, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 6.5,
    'figure.dpi': 300, 'savefig.dpi': 300, 'pdf.fonttype': 42,
})
COLORS = plt.cm.viridis(np.linspace(0.05, 0.92, len(SNRS)))
METRIC = {0: ('err', 'Tracking error (m)'),
          1: ('pow', 'Avg power / $P_{\\max}$'),
          2: ('out', 'Outage probability')}


def boot_ci(x, seed=7, nb=10000):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (nb, len(x)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
x = np.array(SIZES, float)
for ax_i, ax in enumerate(axes):
    key, ylabel = METRIC[ax_i]
    for si, snr in enumerate(SNRS):
        y = np.array([RES[str(snr)][str(n)][key]['mean'] for n in SIZES])
        lw = 1.8 if snr == 15 else 1.0
        ax.plot(x, y, '-o' if snr == 15 else '-', color=COLORS[si], lw=lw,
                ms=4 if snr == 15 else 2.6, label=f'{snr} dB', zorder=3)
        if snr == 15:
            lo = [boot_ci([r[key] for r in RES[str(snr)][str(n)]['raw']])[0] for n in SIZES]
            hi = [boot_ci([r[key] for r in RES[str(snr)][str(n)]['raw']])[1] for n in SIZES]
            ax.fill_between(x, lo, hi, color=COLORS[si], alpha=0.18, lw=0, zorder=2)
    ax.set_xscale('log')
    ax.set_xticks(x); ax.set_xticklabels([str(n) for n in SIZES], ha='center')
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel('Training windows'); ax.set_ylabel(ylabel)
    ax.set_title(['(a)','(b)','(c)'][ax_i], loc='left', fontsize=8, pad=3)
    ax.grid(True, ls=':', lw=0.5, alpha=0.55)
    ax.tick_params(direction='out', length=2.5, width=0.7)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=len(SNRS), frameon=False,
           handlelength=1.2, columnspacing=0.9, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=[0, 0.16, 1, 1], pad=0.3, w_pad=1.0)
png = os.path.join(HERE, 'fig_sample_efficiency.png')
fig.savefig(png, bbox_inches='tight', facecolor='white', pad_inches=0.05)
pdf = os.path.join(ROOT, 'figures_vector', 'fig_sample_efficiency.pdf')
fig.savefig(pdf, bbox_inches='tight', facecolor='white', pad_inches=0.05)
plt.close(fig)
print('saved', png, 'and', pdf)
