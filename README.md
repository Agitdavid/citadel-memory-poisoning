# Traffic-only memory poisoning of a self-updating IoT intrusion detector

Code, run files and analysis for the paper

> D. O. Agit and T. Ahmad. *Defending a Self-Updating IoT Intrusion Detector Against Traffic-Only Replay Memory
> Poisoning.* Under review.

Self-updating intrusion detectors refill a replay memory from live traffic, so anyone who can send traffic can
reach the memory update without labels, model access or write access. This repository re-implements CITADEL, a
label-free continual detector for IoT networks, traces every memory row to its origin, attacks the memory with
traffic only, and evaluates two admission gates. Every number in the paper is rebuilt from the stored run files by
one notebook.

## Repository layout

```
src/robust_citadel/   the package: data, tasks, features, model, memory, gates, poison, runner, pipeline,
                      metrics, stats, analysis
notebooks/            00 data inventory · 01 baseline · 02 attack · 03 defence · 04 results and figures
results/runs/         the run files behind the paper (one JSON per run), unchanged from the Kaggle runs
results/logs/         the original Kaggle logs
results/tables/       CSV tables written by notebook 04
results/figures/      figures written by notebook 04
docs/                 assumptions, reproducibility, threat model, UNSW-NB15 tuning
tests/                equivalence with the original experiment code, gate invariants, statistics
```

## Where each result comes from

| Paper item | Notebook and section |
|---|---|
| Baseline fidelity to CITADEL, CIC-IDS-2017 realism check | `04_results_and_figures.ipynb` §1 |
| H1: new-task share, plasticity trade-off (figure) | §2, §9 |
| Contamination per attack | §3 |
| H4: quiet versus loud poison (table) | §4 |
| H2, H3: target hiding; poisoned preprocessing | §5 |
| H5: gates and contamination (table and figure), Gate 1 telemetry, recovery | §6, §9 |
| H6: cost and clean detection | §7 |
| Sensitivity check (Wilcoxon) | §8 |
| Severity levels and memory entry (method figures) | §9 |
| Check of 88 printed numbers against the run files | §10 |

The runs themselves are made by notebooks 01–03 (see `docs/reproducibility.md` for runtimes and hardware).

## Quick start

```bash
git clone https://github.com/Agitdavid/citadel-memory-poisoning
cd citadel-memory-poisoning
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
jupyter nbconvert --to notebook --execute notebooks/04_results_and_figures.ipynb   # about one minute
pytest                                                  # about 20 minutes on a CPU
```

Notebooks 01–03 run a small synthetic version on the CPU when no dataset is attached, which takes minutes. The
paper's runs need the datasets and a CUDA GPU.

## Data

The datasets are public and are not redistributed here. Download them into `data/` (or attach them on Kaggle),
keeping the sub-folders below, or set `B0_INPUT_ROOT` to another folder.

| Dataset | Source | Folder |
|---|---|---|
| WUSTL-IIoT-2021 | Washington University in St. Louis; Kaggle mirror `mskrcnis/wustl-iiot-2021-updated` | `data/datasets/mskrcnis/wustl-iiot-2021-updated` |
| UNSW-NB15 | Moustafa and Slay, UNSW Canberra; Kaggle mirror `dhoogla/unswnb15` | `data/datasets/dhoogla/unswnb15` |
| CIC-IDS-2017 | Sharafaldin et al., Canadian Institute for Cybersecurity; Kaggle mirror `dhoogla/cicids2017` | `data/datasets/dhoogla/cicids2017` |

`notebooks/00_data_inventory.ipynb` checks the files before any long run.

## Requirements

Python 3.11 or later; the paper's runs used Python 3.13, NumPy 2.1, pandas 2.3, PyTorch 2.11 and scikit-learn on
Kaggle. Package dependencies are in `pyproject.toml`.

## Citation

See `CITATION.cff`. Please also cite CITADEL (Li et al., *Computer Networks* 285, 2026, 112398), which this work
re-implements.

## Use of AI assistance

The experiment, analysis and plotting code was written with the help of Claude (Anthropic) and reviewed by the
authors, as declared in the paper.

## Licence

MIT (see `LICENSE`).
