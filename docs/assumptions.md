# Assumptions and design choices

The code refers to these by number (for example, "A6" or "P7"). Equation and section numbers prefixed with *CITADEL* refer to Li et al., *CITADEL: Continual Anomaly Detection for Enhanced Learning in intrusion detection systems*, Computer Networks 285 (2026) 112398.

## Baseline (B0): details CITADEL does not specify

| # | Gap in the CITADEL description | `default` (WUSTL-IIoT) | `tuned` (UNSW-NB15) | Setting |
|---|---|---|---|---|
| A1 | CITADEL Eq. 10 places attack rows in each task's training set, but the method is described as learning from benign traffic | Only benign training rows enter the memory stream | same | `STREAM_INCLUDES_ATTACKS = False` |
| A2 | Whether the MAE is retrained or fine-tuned per task | Fine-tuned from the previous task | same | `MAE_WARM_START` |
| A3 | Level budget ratio γ (CITADEL Eq. 8) not given | 2.0 | 2.70 | `GAMMA` |
| A4 | Number of histogram bins not given | 20 | 30 | `N_BINS` |
| A5 | The forgetting rule is stated inconsistently (CITADEL Eq. 1, Sec. 3.2.2, Sec. 4.1.4) | Remove exactly the `FORGET_K` lowest-weighted rows | same | `FORGET_POLICY` |
| A6 | How the per-feature KS tests combine into one drift decision | Any feature p < α | p < α / d (Bonferroni) | `KS_RULE` |
| A7 | Scaling, and the data used to fit PCA and DeepInsight | Signed log1p + min–max, fitted on the first task's benign training rows only (no look-ahead) | Min–max only, fitted on the first task | `LOG1P`, `FIT_PREPROC_ON` |
| A8 | LOF neighbours | 20 | 23 | `LOF_NEIGHBORS` |
| — | SSF optimiser, summariser clusters, t-SNE perplexity | 300 steps, lr 0.05, 10 clusters, perplexity 5 | 100 steps, lr 0.111, 5 clusters, perplexity 9 | `SSF_*`, `SUMMARY_CLUSTERS`, `TSNE_PERPLEXITY` |
| A9 | Dataset size | Stratified subsample of about `MAX_ROWS` = 400,000 rows | same | `MAX_ROWS` |
| A10 | Which representation SSF and the KS test use | The selected, scaled feature vectors, before image mapping | same | — |
| A11 | Feature cleaning | Identifier, time and label-like columns dropped; `true`/`false` → 1/0 and `0x…` hex → integer; text columns dropped; columns with more than 20% missing values dropped, then rows with NaN/inf, then constant columns; magnitudes clipped to 10³⁰ before the float32 cast | same | `CATEGORICAL_MAX_BAD`, `MAX_NAN_COL`, `F32_CLIP` |
| A12 | Which release of each dataset | WUSTL-IIoT: `wustl_corrected.csv` only; UNSW-NB15: the official training and testing partitions; CIC-IDS-2017: per-day Parquet files | same | `DATASET_SPECS` |

The UNSW-NB15 (`tuned`) values come from a search on validation splits; see `notebooks/supplementary/S1_unsw_tuning.ipynb`. B0 is our re-implementation: report its numbers as such, and do not mix them with CITADEL's own tables.

## Attack

| # | Choice | Setting |
|---|---|---|
| P1 | A poison row starts from a normal training row of the poisoned task and moves a fraction α toward a randomly paired training row of the target attack, in signed-log space, because flow features are heavy-tailed | `alpha` per condition |
| P2 | Valid flows: each poison value is clipped to the range observed in the data, and features that are always whole numbers are rounded | `flow_constraints` |
| P3 | Budget ρ is the poison share of a poisoned task's stream: ρ/(1−ρ) × the task's normal rows | `rho` |
| P4 | Gradual timing: every task after the first is poisoned at ρ, with α rising linearly to the condition's value at the last task | `alpha` |
| P5 | The target attack is chosen from the clean runs by a pre-specified rule (`runner.select_target`). The attacker is grey-box: it knows the method and holds attack traffic, but not the model or the memory | `TARGET_MIN_*` |
| P6 | The preprocessing is fitted on the clean first task, which isolates the memory effect; the `*_bootpre_*` conditions fit it on the poisoned first task instead | `preproc_poisoned` |
| P7 | Attacker's feature view: the attacker re-runs the public feature selection (PCA loadings) on a random half of the first task's normal traffic. Quiet poison moves only features in that view, and each run logs how many of the eight the detector actually uses (`quiet_visible`) | `poison.attacker_feature_view` |
| P8 | The poison random stream depends only on (seed, timing, ρ), so conditions that differ in α, shape, memory or preprocessing use the same base and target rows | `POISON_STREAM` |

## Defence

| # | Choice | Setting |
|---|---|---|
| D1 | Gate 1 thresholds come from the update's own candidates. After drift every new row is atypical for the old memory, so a threshold set against the memory would admit nothing | `gates.Gate1` |
| D2 | Gate 1 settings are chosen on clean runs with held-out seeds (100–102), never on attack data: eligible if mean lifelong ROC-AUC drops by at most 0.02 and the new-task share stays at 0.9 or more of the ungated value; the strictest eligible setting wins | `runner.tune_gate1` |
| D3 | Gate 2 acts inside the summarise-to-budget step, at every summarisation including the first task's | `memory.summarize` |
| D4 | Gate 2, cap form: the multiple (2) was fixed before the runs and not tuned. A multiple of exactly 1 reduces the cap to the quota, because the caps then sum to the whole budget | `GATE2_CAP_MULT` |
