# 3-D elastic inverse-source reconstruction with ALOHA

This repository generates the numerical benchmark, six CSV tables and eight figures. It uses synthetic P/S measurements. No external dataset, GPU, MATLAB or document build tools are required.

## Quick start

Use Python 3.12. The tested environment used Python 3.12.16. From this directory run

```sh
python -m pip install -r requirements.txt
python run.py
```

The full run recalibrates the methods, runs 20 paired acquisitions, verifies the results, computes the 12-step sensitivity comparison and saves the plots. Calibration precedes the first trial message. Each run replaces local outputs in results/iter42/. Avoid opening the CSVs in Excel during execution.

After a full run, use these commands independently.

| Command | Action |
|---|---|
| python run.py --task check | Check numerical agreement and forward/inverse operator identities |
| python run.py --task figures | Redraw Figures 1–8 in PDF and PNG |
| python run.py --task tables | Rebuild Tables I–VI as CSV |
| python run.py --task report | Verify results and rebuild tables and plots |
| python run.py --task sensitivity | Recalculate 12-step ALOHA on the same acquisitions |

## Design

The grid has 41 samples per axis and the retained band is [-10,10] cubed. A unitary separable DFT is used. Masks are conjugate symmetric and include a simulated noisy mean, with the first axis used to split the mean into P/S channels. Independent complex perturbations have 5% relative vector RMS in expectation. Each trial uses identical data across all methods. The central spatial sample is at -1/82, while the central Fourier plane is exactly zero.

The 23 calibration candidates share one separate 40% acquisition with 12% of measured pairs held out. Calibration uses 9 ALOHA and 28 CS steps. Evaluation uses 42 outer steps per iterative solver. The combined CS baseline uses soft thresholding and up to five inner Chambolle updates. ALOHA records the best residual-based score separately for each component. The 12-step and last-step comparisons assess sensitivity on these same trials. They are exploratory.

## Fixed seeds

The seed definitions are in code/seeds.py. Calibration uses 91827 for the mask, 91828 for noise and 91829 for the validation split. Trial t at fractional sampling rate r uses 20260825 + round(10000*r) + t - 1 with t from 1 to 5. The noise seed adds 99. All 20 masks and the trial seeds are saved. A separate test generator uses seed 44. The methods use deterministic initializations. The runner requests one numerical library thread. Library and hardware differences can affect floating-point rounding and timing.

## Outputs under results/iter42/

- tables/ contains the settings, rate summary, 40% timing and accuracy, component errors, statistical tests and calibration winners.
- figures/ contains the workflow, source, spectra and mask, sampling curve, component sections, error maps, isosurfaces and distributions. Figure 1 is a Python rendering of the workflow. Figures 2–8 use the experimental arrays and trial records.
- direct3d_trials.csv contains 100 method outcomes with seeds and elapsed seconds. summary.csv uses sample standard deviations.
- masks.npz stores all 20 masks. representative_40pct_recons.npz stores the first 40% trial, including the source, full band, five estimates, mask and grid. Vector arrays use component, x, y, z axis order.
- calibration.csv and iterate_selection.csv provide the search record and one-based selected steps. sensitivity_means.csv compares selected 12-step, selected 42-step and final 42-step errors. sensitivity_trials.csv includes individual results.
- statistics.csv reports Friedman and two-sided paired Wilcoxon tests. EffectValue gives Kendall W for Friedman and rank-biserial correlation for pairs. Positive effects favor ALOHA. Holm adjustment covers three pairs. Zero-fill is excluded from these tests.
- checks.txt and environment.txt record checks and software versions.

## Verification

The reference directory contains regression fixtures and the original Windows trial log. Reconstruction does not load these files. check.py compares deterministic measurements against independent stored values with an absolute tolerance of 1e-9. The expected ALOHA mean relative errors at 20%, 30%, 40% and 50% are 0.3721, 0.2462, 0.1543 and 0.1309. Runtime is measured locally and is excluded from numerical equality checks. To recover the reported Windows timing statistics use the Seconds column of reference/windows_trials.csv at Sampling 0.4, grouped by Method, with sample standard deviation.
