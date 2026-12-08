# -*- coding: utf-8 -*-
"""Fig. 5: trace-driven tracking replay on the U2UData-2 leader trajectory."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TMP = r"D:\ace\uavsenmatic\.tmp"
OUT = r"D:\ace\uavsenmatic"
plt.rcParams.update({
    'font.family': 'Times New Roman', 'font.size': 8, 'axes.labelsize': 8,
    'legend.fontsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.8,
})

d = json.load(open(os.path.join(TMP, 'tracking_replay.json'), encoding='utf-8'))
ex = np.load(os.path.join(TMP, 'tracking_examples.npz'))
snr = np.array(sorted(float(k) for k in d['Uniform'].keys()))

ST = {
    'Uniform': ('#7f7f7f', ':', 'v', 1.0, 'Uniform'),
    'Water-filling': ('#1f77b4', '--', '^', 1.1, 'Water-filling'),
    'Handcrafted DPP': ('#ff7f0e', '-', 'D', 1.1, 'Hand-crafted DPP'),
    'Single-teacher': ('#9467bd', '--', 'o', 1.1, 'Single-teacher'),
    'Proposed': ('k', '-', '*', 1.6, 'Proposed (multi-teacher)'),
}
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.55))
ax = axs[0]
ideal = d['Perfect channel']['mean']
ax.axhline(ideal, color='0.25', lw=1.0, ls='-', label='Perfect channel')
for m, (c, ls, mk, lw, lab) in ST.items():
    y = np.array([d[m]['%.1f' % s]['mean'] for s in snr])
    ax.semilogy(snr, y, color=c, ls=ls, lw=lw, marker=mk, ms=3, mfc=c, mec=c,
                label=lab, markevery=1 if m == 'Proposed' else 2,
                zorder=6 if m == 'Proposed' else 2)
ax.set_xlabel('SNR (dB)')
ax.set_ylabel('Mean tracking error (m)')
ax.set_xticks(snr)
ax.grid(alpha=0.25, lw=0.5, which='both')
ax.set_title('(a) Tracking error on a measured leader path', fontsize=8)

ax = axs[1]
t = np.arange(len(ex['Proposed'])) * 0.05
ax.plot(t, ex['Perfect_channel'], color='0.25', lw=1.0, label='Perfect channel')
ax.plot(t, ex['Uniform'], color='#7f7f7f', ls=':', lw=1.1, marker='v', ms=2.5,
        markevery=20, label='Uniform')
ax.plot(t, ex['Handcrafted_DPP'], color='#ff7f0e', lw=1.1, ls='-', label='Hand-crafted DPP')
ax.plot(t, ex['Proposed'], color='k', lw=1.6, label='Proposed (multi-teacher)')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Formation error (m)')
ax.set_title('(b) Error trace at 5 dB', fontsize=8)
ax.grid(alpha=0.25, lw=0.5)
h, l = [], []
for a in axs:
    for handle, lab in zip(*a.get_legend_handles_labels()):
        if lab not in l:
            h.append(handle); l.append(lab)
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=7,
           handlelength=2.4, columnspacing=1.4, bbox_to_anchor=(0.5, 0.02))
fig.tight_layout(pad=0.3, w_pad=1.0, rect=[0, 0.19, 1, 1])
fig.savefig(os.path.join(OUT, 'fig5.png'), dpi=300, bbox_inches='tight',
            pad_inches=0.05)
print('fig5 written')
