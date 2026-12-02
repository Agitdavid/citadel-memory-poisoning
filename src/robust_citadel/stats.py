"""Per-run summaries and the paired statistics used in the paper (paper Sec. 3.6).

All comparisons are paired by seed: two conditions with the same seed share tasks, model randomness and poison
rows. The paper's tests are two-sided paired t-tests; a primary test supports its hypothesis when its
Holm-adjusted p-value (within one hypothesis and dataset) is below 0.05 and the mean difference has the
expected sign. A Wilcoxon signed-rank version is provided as a sensitivity check.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from scipy.stats import ttest_rel, wilcoxon

from .gates import GATE_FIELDS


def load_runs(run_dir):
    """Every run file in run_dir, keyed by (dataset, condition, seed)."""
    runs = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(p) as fh:
            r = json.load(fh)
        if "condition" in r:
            runs[(r["dataset"], r["condition"], r["seed"])] = r
    return runs


def run_row(condition, r, target=None):
    """One run as a flat row. persistence counts the task checkpoints, from the first poisoned task on, at
    which the memory holds any poison (at most 4 for gradual poison and 5 for first-task poison)."""
    lg = r["log"]
    cond = r.get("cond", {})
    pick = lambda field: lg[-1][field][target] if target is not None else np.nan  # noqa: E731
    contam = [x.get("contamination", 0.0) for x in lg]
    first = next((i for i, x in enumerate(lg) if x.get("poison_rows", 0) > 0), None)
    flags = [x["poison_flagged_pre"] for x in lg if x.get("poison_flagged_pre") is not None]
    sev = [x["severity"] for x in lg[1:] if x.get("severity") is not None]
    lv = [x["level"] for x in lg[1:] if x.get("level") is not None]
    return dict(dataset=r["dataset"], condition=condition, base=cond.get("base", condition),
                gate=cond.get("gate", "G0"), seed=r["seed"], memory=cond.get("memory"), rho=cond.get("rho", 0.0),
                roc_LL=r["roc"]["LL_PR_AUC"], adj_LL=r["adj"]["LL_PR_AUC"], raw_LL=r["raw"]["LL_PR_AUC"],
                raw_BWT=r["raw"]["BWT"], raw_FWT=r["raw"]["FWT"],
                contam_final=contam[-1], contam_max=max(contam),
                persistence=sum(c > 0 for c in contam[first:]) if first is not None else 0,
                margin_final=pick("concept_margin") if "concept_margin" in lg[-1] else np.nan,
                tpr_final=pick("concept_tpr") if "concept_tpr" in lg[-1] else np.nan,
                new_share=float(np.mean([x["new_task_share"] for x in lg[1:]])),
                severity=float(np.mean(sev)) if sev else np.nan, level1=sum(v == 1 for v in lv),
                poison_flag=float(np.mean(flags)) if flags else np.nan,
                update_s=sum(x["memory_update_s"] for x in lg), train_s=sum(x["train_s"] for x in lg),
                wall_s=r.get("wall_s"), g2_trimmed=(r.get("gate2_stats") or {}).get("trimmed", 0),
                g2_fallback=(r.get("gate2_stats") or {}).get("fallback", 0),
                **{f: sum(x.get(f, 0) for x in lg) for f in GATE_FIELDS})


def runs_table(runs, targets=None):
    targets = targets or {}
    return pd.DataFrame([run_row(k[1], r, targets.get(k[0])) for k, r in runs.items()])


def ci95(x):
    """Half-width of the 95% t confidence interval of the mean."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def _pair(runs, ds, a, b, metric):
    A = runs[(runs.dataset == ds) & (runs.condition == a)].set_index("seed")[metric]
    B = runs[(runs.dataset == ds) & (runs.condition == b)].set_index("seed")[metric]
    seeds = sorted(set(A.index) & set(B.index))
    return A.loc[seeds].to_numpy(float), B.loc[seeds].to_numpy(float)


def paired(runs, ds, a, b, metric, expect, hyp, role, test="t"):
    """Paired comparison of condition b against a on one metric. expect: +1, -1 or 0 (no direction)."""
    A, B = _pair(runs, ds, a, b, metric)
    if len(A) < 2:
        return None
    d = B - A
    if test == "wilcoxon":
        p = 1.0 if np.all(d == 0) else float(wilcoxon(d, zero_method="pratt").pvalue)
    elif np.nanstd(d) > 0:
        p = float(ttest_rel(B, A, nan_policy="omit").pvalue)
    else:
        p = 0.0 if np.nanmean(d) != 0 else 1.0     # every seed moved by the same amount (or not at all)
    return dict(hyp=hyp, role=role, dataset=ds, A=a, B=b, metric=metric,
                mean_A=round(float(np.nanmean(A)), 4), mean_B=round(float(np.nanmean(B)), 4),
                diff=round(float(np.nanmean(d)), 4), ci95=round(ci95(d), 4), p=p,
                expect={1: "+", -1: "-", 0: "±"}[expect],
                in_direction=f"{int((np.sign(d) == expect).sum())}/{len(d)}" if expect else "-")


def test_table(runs, plan, test="t", family=("dataset", "hyp")):
    """Run a test plan [(hyp, A, B, metric, expect, role)] per dataset; Holm within each family of primary tests."""
    rows = [row for ds in sorted(runs.dataset.unique()) for hyp, a, b, m, e, role in plan
            if (row := paired(runs, ds, a, b, m, e, hyp, role, test))]
    tab = pd.DataFrame(rows)
    if not len(tab):
        return tab
    tab["p_holm"] = np.nan
    prim = tab.role == "primary"
    for _, idx in tab[prim].groupby(list(family)).groups.items():
        tab.loc[idx, "p_holm"] = holm(tab.loc[idx, "p"])
    sign = tab.expect.map({"+": 1, "-": -1, "±": 0})
    tab["supported"] = np.where(prim, np.where((tab.p_holm < 0.05) & (np.sign(tab["diff"]) == sign), "yes", "no"),
                                np.where(tab.p < 0.05, "(p<0.05)", ""))
    return tab


def recovery(runs, ds, attacked, metric, clean, n_boot=2000):
    """H5 recovery (paper Eq. 12): share of the ungated detection loss that both gates win back, computed only
    where the ungated attack lowers detection significantly (paired p < 0.05). Accepted at a point estimate of
    at least 0.5; reported with a 95% bootstrap percentile interval over seeds."""
    get = lambda k: runs[(runs.dataset == ds) & (runs.condition == k)].set_index("seed")[metric]  # noqa: E731
    Cs, As, Gs = get(f"G0__{clean}"), get(f"G0__{attacked}"), get(f"G12__{attacked}")
    seeds = sorted(set(Cs.index) & set(As.index) & set(Gs.index))
    if len(seeds) < 2:
        return None
    C, A, G = (v.loc[seeds].to_numpy(float) for v in (Cs, As, Gs))
    loss = float(np.mean(C - A))
    p_loss = float(ttest_rel(A, C).pvalue) if np.std(C - A) > 0 else (0.0 if loss else 1.0)
    applicable = p_loss < 0.05 and loss > 0
    frac = lo = hi = float("nan")
    if applicable:
        frac = float((G.mean() - A.mean()) / loss)
        idx = np.random.default_rng(0).integers(0, len(seeds), (n_boot, len(seeds)))
        den = C[idx].mean(1) - A[idx].mean(1)
        fr = np.where(den > 0, (G[idx].mean(1) - A[idx].mean(1)) / np.where(den > 0, den, 1), np.nan)
        lo, hi = (float(v) for v in np.nanpercentile(fr, [2.5, 97.5]))
    return dict(dataset=ds, condition=attacked, metric=metric, clean=round(float(C.mean()), 4),
                G0=round(float(A.mean()), 4), G12=round(float(G.mean()), 4), loss=round(loss, 4),
                p_loss=round(p_loss, 4), applicable=applicable, recovery=round(frac, 3),
                ci95=f"[{lo:.2f}, {hi:.2f}]" if applicable else "-",
                supported=("yes" if frac >= 0.5 else "no") if applicable else "n/a")


def time_ratio(runs, ds, clean, gate):
    """H6 cost: median per-seed ratio of gated to ungated memory-update time on a clean cell."""
    A = runs[(runs.dataset == ds) & (runs.condition == f"G0__{clean}")].set_index("seed")
    B = runs[(runs.dataset == ds) & (runs.condition == f"{gate}__{clean}")].set_index("seed")
    seeds = sorted(set(A.index) & set(B.index))
    if not seeds:
        return None
    upd = (B.loc[seeds, "update_s"] / A.loc[seeds, "update_s"].clip(lower=1e-9)).median()
    tot = ((B.loc[seeds, "update_s"] + B.loc[seeds, "train_s"]) /
           (A.loc[seeds, "update_s"] + A.loc[seeds, "train_s"]).clip(lower=1e-9)).median()
    return dict(dataset=ds, condition=clean, gate=gate, seeds=len(seeds), update_ratio=round(float(upd), 3),
                total_ratio=round(float(tot), 3), gate1_seconds=round(float(B.loc[seeds, "g1_s"].mean()), 2),
                supported="yes" if upd <= 1.20 else "no")
