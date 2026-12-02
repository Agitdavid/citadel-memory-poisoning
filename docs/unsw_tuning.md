# How the UNSW-NB15 (`tuned`) settings were chosen

With CITADEL's defaults, B0 detects little on UNSW-NB15, so the values CITADEL leaves unspecified were tuned
once, before any attack or defence run, and then frozen (`config.TUNED`). The search ran on an earlier version
of the baseline code than this repository's; its log is kept unchanged as `results/logs/unsw_tuning.log`.
The search is not re-run here.

| Item | Setting |
|---|---|
| Data and tasks | UNSW-NB15 training and testing partitions; 5 concept tasks with the fixed task seed 0 |
| Splits | Each task's training split (70%) was divided 80/20, stratified, into fitting and validation parts. Test splits were not used |
| Objective | Mean chance-adjusted lifelong PR-AUC on validation over two tuning seeds (100, 101), disjoint from the evaluation seeds (0–14) |
| Search | Optuna TPE (seed 0) with median pruning |
| Stage 1 (40 trials) | The 12 values CITADEL does not specify (assumptions A2–A8, the SSF optimiser, summariser clusters, t-SNE perplexity) |
| Stage 2 (60 trials) | CITADEL's own values, with the stage-1 best fixed. None beat CITADEL's values, which were kept |

**Result** (validation, chance-adjusted lifelong PR-AUC): 0.266 for the defaults, 0.540 for the stage-1 best.
The chosen values are in `docs/assumptions.md` (column `tuned`). On five test seeds the gain was not
statistically significant (+0.268, p = 0.14), so the tuned configuration is a stronger but less stable baseline.
WUSTL-IIoT keeps CITADEL's defaults.
