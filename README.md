# Multi-Teacher Distribution Matching with Information Bottleneck for DPP Resource Scheduling of MIMO-ISAC UAV Formations

Code, trained weights, and result files accompanying the manuscript by
Qinmin Wang, Zixin Wang, Xiaochuan Xie, Peipei Li, and Chuxiang Chen
(submitted to *Computer Communications*).

## Contents

| Path | Paper artifact |
|---|---|
| `code/simulation4/` | Monte-Carlo simulator for Section 4: `sim.py` generates the Rician channels, runs the closed-loop formation and all eight schemes plus three ablations over twenty seeds; `plot_results.py` renders **Figs. 1-2** from `results.json` (mean +/- one seed std). **Table 2** is the 15 dB operating point of the same `results.json`. No curve is parameterised by hand. |
| `code/measured_validation.py` | measurement-driven replay driver: loads the measured UAV-to-array CSI dataset, computes the per-band link gains, trains the value networks over five seeds, and writes the result files |
| `code/plot_measurement_figs.py` | regenerates **Figs. 3-4** and prints the **Table 3** source numbers |
| `code/plot_tracking_replay.py` | regenerates **Fig. 5** from the replayed error traces |
| `weights/net_{prop,single}_s{0..4}.pt` | trained value-network weights: proposed and single-teacher variants, five random seeds |
| `results/` | `measured_results.json` and `tracking_replay.json` (replay summaries used by the plotting code), `meas_stats.npy` (measured Rice factor, band-gain spread and spatial-correlation statistics of Fig. 3a), `meas_cache2.npz` (derived per-band link-gain cache of Figs. 3b-3c and 4), `tracking_examples.npz` (replayed error traces of Fig. 5b) |
| `figures/` | the six figures at 300 dpi as used in the manuscript |

## Requirements

Python >= 3.10 with `numpy`, `matplotlib`, `torch`.
Regenerate the simulated comparison with `cd code/simulation4 && python sim.py`
then `python plot_results.py` (use `--quick` on both for a fast smoke test).
The paired statistics of Table 3 are produced by `python makestats.py`, which reads
`results.json` (including the per-seed raw values) and writes `stats_summary.json`
(bootstrap 95% intervals, two-sided Wilcoxon signed-rank tests, Benjamini-Hochberg
adjusted q-values and rank-biserial effect sizes). The full run takes about 67
minutes on a desktop CPU (twenty seeds x seven SNR points x twenty episodes).
The training-set size reduction curve of Fig. 3 is produced by
`python sample_efficiency.py` (nested prefixes 600/1200/3000/6000 of the same
6000-window stream, twenty seeds), `python sample_stats.py` (paired tests and
bootstrap intervals) and `python plot_sample_efficiency.py` (Fig. 6 / vector PDF).
At N=6000 the script reproduces `results.json` exactly (max absolute difference 0.0).
regenerate the measurement-driven figures with `python code/plot_measurement_figs.py`.
Copy the resulting figures into `figures/` for the manuscript.

## Measured datasets

The measured channel files and flight trajectories remain under their
original licenses and are **not** redistributed here. To re-run
`code/measured_validation.py` from the raw CSI, point the environment
variable `MAMIMO_CSI_DIR` to a local copy of the dataset. The derived
per-band link-gain cache shipped in `results/` allows Figs. 3-4 to be
regenerated without the raw measurements.

The complete synthetic simulation driver of Section 4 is provided in
`code/simulation4/` (no reasonable-request step is needed).

## Contact

Chuxiang Chen (chenchuxiang@gdust.edu.cn),
Guangdong University of Science and Technology.
