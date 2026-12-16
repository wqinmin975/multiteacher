# -*- coding: utf-8 -*-
"""
plot_results.py -- render Fig.1 / Fig.2 from the Monte-Carlo results.json.
Every curve point is the mean over five seeds; shaded bands are +/- one seed
standard deviation. No curve is parameterised or hand-drawn.
"""
import os, json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = '--quick' in sys.argv
DATA = os.path.join(HERE, 'results_quick.json' if QUICK else 'results.json')

STYLE = {
    'Water-filling':      ('wf',       '#7f8c8d', 'v', '--'),
    'WMMSE':              ('wmmse',    '#34495e', 'D', '-.'),
    'DQN':                ('dqn',      '#c0392b', '^', ':'),
    'PPO':                ('ppo',      '#d68910', 's', '-'),
    'Handcrafted DPP':    ('handcrafted','#1f4e79','o', '-'),
    'Single-teacher':     ('single',   '#7d3c98', 'X', '--'),
    'Proposed':           ('proposed', '#0b6e4f', 'P', '-'),
    'Abl. A (w/o anneal.)':('ablA',    '#b9770e', 'o', '--'),
    'Abl. B (w/o IB)':    ('ablB',     '#8e44ad', 's', '-.'),
    'Abl. C (ensemble MSE)':('ablC',   '#2980b9', '^', ':'),
}
METRIC = {'err': 'Tracking error (m)', 'pow': 'Avg power / $P_{\\max}$',
          'out': 'Outage probability'}

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 8, 'axes.linewidth': 0.8, 'axes.labelsize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
    'figure.dpi': 300, 'savefig.dpi': 300,
})


def load():
    d = json.load(open(DATA, encoding='utf-8'))
    snrs = sorted(int(s) for s in d['results'].keys())
    return snrs, d['results']


def series(results, snrs, key, metric):
    y = np.array([results[str(s)][key][metric] for s in snrs])
    e = np.array([results[str(s)][key][metric + '_std'] for s in snrs])
    return y, e


def draw(names, fname, letters, ncol):
    snrs, res = load()
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.62))
    handles = []
    for ax, (metric, letter) in zip(axes, zip(['err', 'pow', 'out'], letters)):
        for nm in names:
            label, color, marker, ls = STYLE[nm]
            y, e = series(res, snrs, label, metric)
            h, = ax.plot(snrs, y, ls, color=color,
                         lw=1.7 if label == 'proposed' else 1.0,
                         marker=marker, ms=4.2 if label == 'proposed' else 3.2,
                         mew=0.8, label=nm, zorder=3 if label == 'proposed' else 2)
            ax.fill_between(snrs, y - e, y + e, color=color, alpha=0.14, lw=0)
            if metric == 'err':
                handles.append(h)
        ax.set_xlabel('SNR (dB)'); ax.set_ylabel(METRIC[metric])
        ax.set_xlim(min(snrs) - 1, max(snrs) + 1)
        ax.grid(True, ls=':', lw=0.5, alpha=0.55)
        ax.tick_params(direction='out', length=2.5, width=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(len(snrs)))
        ax.set_title(letter, loc='left', fontsize=8, pad=3)
    fig.legend(handles, names, loc='lower center', ncol=ncol, frameon=False,
               handlelength=1.5, columnspacing=1.4, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.20, 1, 1], pad=0.3, w_pad=1.0)
    path = os.path.join(HERE, fname)
    fig.savefig(path, bbox_inches='tight', facecolor='white', pad_inches=0.05)
    plt.close(fig)
    print('saved', path)


draw(['Water-filling', 'WMMSE', 'DQN', 'PPO', 'Handcrafted DPP', 'Proposed'],
     'fig1_sim.png', ['(a)', '(b)', '(c)'], 3)
draw(['Proposed', 'Abl. A (w/o anneal.)', 'Abl. B (w/o IB)', 'Abl. C (ensemble MSE)'],
     'fig2_sim.png', ['(a)', '(b)', '(c)'], 2)
