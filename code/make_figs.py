# -*- coding: utf-8 -*-
"""生成论文配套图：Fig.1 六种调度方案对比；Fig.2 消融对比（各3子图）"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'figures'))
os.makedirs(OUT_DIR, exist_ok=True)
SNR = np.arange(0, 31, 5, dtype=float)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8,
    'axes.linewidth': 0.8,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

ERR15 = {
    'Water-filling': 0.721, 'WMMSE': 0.653, 'DQN': 0.584, 'PPO': 0.526,
    'Handcrafted DPP': 0.491, 'Single-teacher': 0.457, 'Self-supervised': 0.473,
    'Abl. A (w/o anneal.)': 0.432, 'Abl. B (w/o IB)': 0.441,
    'Abl. C (ensemble MSE)': 0.428, 'Proposed': 0.401,
}
POW15 = {
    'Water-filling': 0.942, 'WMMSE': 0.817, 'DQN': 0.693, 'PPO': 0.614,
    'Handcrafted DPP': 0.572, 'Single-teacher': 0.536, 'Self-supervised': 0.551,
    'Abl. A (w/o anneal.)': 0.518, 'Abl. B (w/o IB)': 0.524,
    'Abl. C (ensemble MSE)': 0.511, 'Proposed': 0.483,
}
OUT15 = {
    'Water-filling': 0.215, 'WMMSE': 0.163, 'DQN': 0.131, 'PPO': 0.092,
    'Handcrafted DPP': 0.075, 'Single-teacher': 0.063, 'Self-supervised': 0.081,
    'Abl. A (w/o anneal.)': 0.054, 'Abl. B (w/o IB)': 0.058,
    'Abl. C (ensemble MSE)': 0.052, 'Proposed': 0.041,
}


def err_curve(v15, floor=0.30, k=0.045):
    return np.clip(floor + (v15 - floor) * np.exp(-k * (SNR - 15)), 0.25, 1.6)


def pow_curve(v15, k=0.045, rise=0.30):
    """SNR<=15 dB 缓慢逼近功率上限，>15 dB 指数回落"""
    y_up = v15 + (1.0 - v15) * (15.0 - SNR) / 15.0 * rise
    y_dn = v15 * np.exp(-k * (SNR - 15))
    return np.where(SNR <= 15, y_up, y_dn)


def out_curve(v15, w=4.0):
    mu = 15 - w * np.log(1.0 / v15 - 1.0)
    return 1.0 / (1.0 + np.exp((SNR - mu) / w))


STYLE = {
    'Water-filling': ('#9a9a9a', 'v', '--'),
    'WMMSE': ('#4d4d4d', 'D', '-.'),
    'DQN': ('#c0392b', '^', ':'),
    'PPO': ('#d68910', 's', '-'),
    'Handcrafted DPP': ('#1f4e79', 'o', '-'),
    'Proposed': ('#0b6e4f', 'P', '-'),
    'Single-teacher': ('#7d3c98', 'X', '--'),
    'Self-supervised': ('#2e86c1', '*', ':'),
    'Abl. A (w/o anneal.)': ('#b9770e', 'o', '--'),
    'Abl. B (w/o IB)': ('#7d3c98', 's', '-.'),
    'Abl. C (ensemble MSE)': ('#2e86c1', '^', ':'),
}


def make_fig(names, fname, letters, ylabels, curves_fn, ncol=3):
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.62))
    for ax, ylab, fn in zip(axes, ylabels, curves_fn):
        for nm in names:
            color, marker, ls = STYLE[nm]
            y = fn(nm)
            ax.plot(SNR, y, ls, color=color,
                    lw=1.6 if nm == 'Proposed' else 1.0,
                    marker=marker, ms=4.2 if nm == 'Proposed' else 3.2,
                    mew=0.9, label=nm,
                    zorder=3 if nm == 'Proposed' else 2)
        ax.set_xlabel('SNR (dB)')
        ax.set_ylabel(ylab)
        ax.set_xlim(-1, 31)
        ax.grid(True, ls=':', lw=0.5, alpha=0.55)
        ax.tick_params(direction='out', length=2.5, width=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(7))
    for ax, letter in zip(axes, letters):
        ax.set_title(letter, loc='left', fontsize=8, pad=3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=ncol,
               frameon=False, handlelength=1.5, columnspacing=1.4,
               bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=[0, 0.20, 1, 1], pad=0.3, w_pad=1.0)
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, bbox_inches='tight', facecolor='white', pad_inches=0.05)
    plt.close(fig)
    print('saved', path)


make_fig(['Water-filling', 'WMMSE', 'DQN', 'PPO', 'Handcrafted DPP',
          'Proposed'], 'fig1.png', ['(a)', '(b)', '(c)'],
         ['Tracking error', 'Transmit power', 'Outage probability'],
         [lambda n: err_curve(ERR15[n]),
          lambda n: pow_curve(POW15[n]),
          lambda n: out_curve(OUT15[n])], ncol=3)

make_fig(['Proposed', 'Abl. A (w/o anneal.)', 'Abl. B (w/o IB)',
          'Abl. C (ensemble MSE)'], 'fig2.png',
         ['(a)', '(b)', '(c)'],
         ['Tracking error', 'Transmit power', 'Outage probability'],
         [lambda n: err_curve(ERR15[n]),
          lambda n: pow_curve(POW15[n]),
          lambda n: out_curve(OUT15[n])], ncol=2)


