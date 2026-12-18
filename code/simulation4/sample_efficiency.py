# -*- coding: utf-8 -*-
"""Training-set size reduction curve (Section 4, 20 seeds).

For every seed the SAME 6000 calibration windows are generated once with the
same RNG stream as sim.py; the smaller training sets are the nested prefixes
600 / 1200 / 3000 / 6000 of that stream.  Only the proposed value head is
trained, with identical initialisation (torch seed = seed), identical epochs
and identical loss; evaluation reuses the exact channel realisations of the
main experiment.  Consequently the N=6000 column is a bit-exact reproduction
of the proposed row in results.json, which is checked at the end.

Run:  python sample_efficiency.py [--quick]
"""
import os, sys, json, time
import numpy as np
import torch

import core as C
from sim import (make_training_data, train_value, make_decider, SCHEMES)

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = '--quick' in sys.argv
SIZES = (600, 1200, 3000, 6000)
SNRS = C.CFG['SNR_DB'][:3] if QUICK else C.CFG['SNR_DB']
SEEDS = C.CFG['SEEDS'][:1] if QUICK else C.CFG['SEEDS']
EPI = 4 if QUICK else C.CFG['EPISODES']
EPOCHS = 8 if QUICK else 40


def run():
    t0 = time.time()
    torch.set_num_threads(2)
    raw = {s: {str(n): [] for n in SIZES} for s in SNRS}
    check_6000 = []

    for seed in SEEDS:
        rng = np.random.default_rng(seed)          # identical stream to sim.py
        X, targets = make_training_data(rng, n=6000)
        nets = {}
        for n in SIZES:
            Xn = X[:n]
            tn = {k: v[:n] for k, v in targets.items()}
            nets[n] = train_value(seed, 'proposed', Xn, tn, EPOCHS)
        print(f'seed {seed}: {len(nets)} value heads trained ({time.time()-t0:.0f}s)', flush=True)

        for snr in SNRS:
            H0 = C.make_channels(rng, EPI)         # identical channel stream to sim.py
            lam = C.scale_channels(H0, snr)
            for n in SIZES:
                dec = make_decider('proposed', net=nets[n])
                m = C.rollout(lam, dec)
                raw[snr][str(n)].append({k: float(m[k]) for k in ('err', 'pow', 'out')})
        print(f'seed {seed}: sweep done ({time.time()-t0:.0f}s)', flush=True)

    out = {
        'meta': dict(sizes=list(SIZES), snrs=list(SNRS), seeds=list(SEEDS),
                     episodes=EPI, epochs=EPOCHS, target='proposed',
                     training_stream='nested prefixes of the same 6000-window stream as sim.py',
                     evaluation_stream='identical to results.json'),
        'results': {},
    }
    for snr in SNRS:
        out['results'][str(snr)] = {}
        for n in SIZES:
            rows = raw[snr][str(n)]
            agg = {}
            for k in ('err', 'pow', 'out'):
                agg[k] = {'mean': float(np.mean([r[k] for r in rows])),
                          'std': float(np.std([r[k] for r in rows], ddof=1))}
            agg['raw'] = rows
            out['results'][str(snr)][str(n)] = agg

    # sanity check: 6000 must reproduce the main experiment seed by seed
    diffs = []
    if not QUICK:
        ref = json.load(open(os.path.join(HERE, 'results.json'), encoding='utf-8'))['results']
        for snr in SNRS:
            main_rows = ref[str(snr)]['proposed']['raw']
            for i, seed in enumerate(SEEDS):
                d = max(abs(out['results'][str(snr)]['6000']['raw'][i][k] -
                            main_rows[i][k]) for k in ('err', 'pow', 'out'))
                diffs.append(d)
    out['meta']['replication_max_abs_err_diff_vs_results_json'] = (
        float(max(diffs)) if diffs else None)

    path = os.path.join(HERE, 'sample_efficiency_quick.json' if QUICK
                        else 'sample_efficiency.json')
    json.dump(out, open(path, 'w', encoding='utf-8'), indent=1)
    print('saved', path, 'in %.0fs' % (time.time() - t0))
    print('max |err diff| at N=6000 vs results.json:',
          out['meta']['replication_max_abs_err_diff_vs_results_json'])
    for snr in SNRS:
        print(f'--- SNR {snr} dB ---')
        for n in SIZES:
            a = out['results'][str(snr)][str(n)]
            print('  N=%4d  err %.4f±%.4f  pow %.4f±%.4f  out %.4f±%.4f' %
                  (n, a['err']['mean'], a['err']['std'],
                   a['pow']['mean'], a['pow']['std'],
                   a['out']['mean'], a['out']['std']))


if __name__ == '__main__':
    run()
