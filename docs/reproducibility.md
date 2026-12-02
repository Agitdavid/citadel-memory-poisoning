# Reproducibility

## What was run, and where

All paper runs were made on Kaggle, one NVIDIA T4 GPU per session.

| Phase | Notebook | Runs | Time on one T4 | Software |
|---|---|---|---|---|
| Baseline | `01_baseline.ipynb` | 3 datasets × 2 configurations × 15 seeds | 0.9 h for UNSW-NB15 and CIC-IDS-2017 | Python 3.13.16, PyTorch 2.11 + CUDA 13.0* |
| Attack | `02_attack.ipynb` | 2 datasets × 13 conditions × 15 seeds | 2.7 h (WUSTL-IIoT), 3.6 h (UNSW-NB15) | Python 3.13.16, PyTorch 2.11 + CUDA 13.0 |
| Defence, quota | `03_defence.ipynb` | 2 × 25 cells × 15 seeds + 111 tuning runs per dataset | 6.6 h (WUSTL-IIoT), 8.6 h (UNSW-NB15) | same |
| Defence, cap | `03_defence.ipynb` | G2 and G12 cells; G0 and G1 reused | 7.4 h, both datasets | same |

\* The WUSTL-IIoT baseline runs were made in an earlier Kaggle image (Python 3.13.15, PyTorch 2.11 + CUDA 12.8)
and reused. The paper's comparisons do not use them: every attack and defence comparison has its own clean runs
from the same session.

## What is deterministic

- **Ungated memory.** The memory update runs on the CPU, so every memory-level quantity (new-task share,
  contamination, persistence) of the ungated runs was bit-identical across the two Kaggle images.
- **Detection.** The detector is trained on the GPU. Its clean lifelong ROC-AUC shifted by about 0.02 between
  the two images, inside the seed-level confidence intervals. All conditions of one dataset were run in one image,
  so every paired comparison is free of this shift. Absolute detection numbers from different images should not
  be mixed.
- **Gated memory.** Gate 1 ranks rows with the GPU-trained detector, so gated memories need not be bit-identical
  across images. All gated runs were made in a single image and were not compared across images.

## How the repository checks itself

- `tests/test_equivalence.py` re-runs the baseline, attack and both defence phases on a small synthetic dataset
  on the CPU and requires every result field to equal the run files that the original experiment notebooks
  produced in the same setting (`tests/reference/`). This shows that the code in `src/` is the code behind the
  paper's runs.
- `notebooks/04_results_and_figures.ipynb` rebuilds every table and figure from `results/runs/` and checks
  88 numbers printed in the paper against the values it computes.

## Running it again

The full experiments need the datasets (README) and a CUDA GPU. Results will match the stored runs exactly in
their memory-level fields and within the image-to-image drift above in their detection scores. A short check is
to run `02_attack.ipynb` and `03_defence.ipynb` for two seeds and compare with the stored files of the same seeds.
