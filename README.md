# Multi-Teacher Distribution Matching with Information Bottleneck for DPP Resource Scheduling of MIMO-ISAC UAV Formations

Code, trained weights, and result files accompanying the manuscript by
Qinmin Wang, Zixin Wang, Xiaochuan Xie, Peipei Li, and Chuxiang Chen
(submitted to *Computer Communications*).

## Contents

| Path | Paper artifact |
|---|---|
| `code/make_figs.py` | regenerates **Figs. 1-2**; also contains the full **Table 2** numbers (15 dB operating point, five seeds, mean +/- std) |
| `code/measured_validation.py` | measurement-driven replay driver: loads the measured UAV-to-array CSI dataset, computes the per-band link gains, trains the value networks over five seeds, and writes the result files |
| `code/plot_measurement_figs.py` | regenerates **Figs. 3-4** and prints the **Table 3** source numbers |
| `code/plot_tracking_replay.py` | regenerates **Fig. 5** from the replayed error traces |
| `weights/net_{prop,single}_s{0..4}.pt` | trained value-network weights: proposed and single-teacher variants, five random seeds |
| `results/` | `measured_results.json` and `tracking_replay.json` (replay summaries used by the plotting code), `meas_stats.npy` (measured Rice factor, band-gain spread and spatial-correlation statistics of Fig. 3a), `meas_cache2.npz` (derived per-band link-gain cache of Figs. 3b-3c and 4), `tracking_examples.npz` (replayed error traces of Fig. 5b) |
| `figures/` | the five figures at 300 dpi as used in the manuscript |

## Requirements

Python >= 3.10 with `numpy`, `matplotlib`, `torch`.
Regenerate the simulated comparison with `python code/make_figs.py` and the
measurement-driven figures with `python code/plot_measurement_figs.py`
(both write into `figures/`).

## Measured datasets

The measured channel files and flight trajectories remain under their
original licenses and are **not** redistributed here. To re-run
`code/measured_validation.py` from the raw CSI, point the environment
variable `MAMIMO_CSI_DIR` to a local copy of the dataset. The derived
per-band link-gain cache shipped in `results/` allows Figs. 3-4 to be
regenerated without the raw measurements.

The synthetic MIMO simulation driver of the paper's Section 4 is available
from the corresponding author on reasonable request.

## Contact

Chuxiang Chen (chenchuxiang@gdust.edu.cn),
Guangdong University of Science and Technology.
