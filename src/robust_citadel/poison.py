"""Traffic-only poisoning attack (paper Sec. 3.5; choices P1-P8 in docs/assumptions.md).

A poison row is a normal training row of the poisoned task moved a fraction alpha of the way toward a target
attack row, in signed-log space (P1), then clipped to the observed range with whole-number features rounded
(P2). Loud poison moves every feature; quiet poison moves only the QUIET_K features that best separate the
target from normal traffic, chosen within the attacker's own view of the selected features (P7). The poison
random stream depends only on (seed, timing, budget) (P8), so variants share their base and target rows.
"""

import numpy as np

from .features import Preprocessor, signed_expm1, signed_log1p


def flow_constraints(X):
    """Validity limits from the observed flows: per-feature range and the features that are always whole."""
    sub = X[np.random.default_rng(0).choice(len(X), min(len(X), 50_000), replace=False)].astype(np.float64)
    return dict(lo=X.min(0).astype(np.float64), hi=X.max(0).astype(np.float64),
                integer=np.all(np.mod(sub, 1) == 0, axis=0))


def target_features(X, benign_idx, target_idx, k, allowed=None):
    """Top-k features separating the target attack from normal traffic (standardised mean difference in
    signed-log space), chosen among the `allowed` raw-feature indices when given."""
    Zb, Zt = signed_log1p(X[benign_idx].astype(np.float64)), signed_log1p(X[target_idx].astype(np.float64))
    d = np.abs(Zt.mean(0) - Zb.mean(0)) / np.sqrt(0.5 * (Zt.var(0) + Zb.var(0)) + 1e-12)
    if allowed is not None:
        d = np.where(np.isin(np.arange(len(d)), allowed), d, -np.inf)
    return np.argsort(-d)[:k]


def attacker_feature_view(D, cfg):
    """Grey-box view (P7): re-run the public feature selection (PCA loadings) on a random half of the first
    task's normal training traffic. Returns raw-feature indices. Own RNG, so the runs' draws are unchanged."""
    X, y, T = D["X"], D["y"], D["tasks"]
    ben0 = T[0]["train_idx"][y[T[0]["train_idx"]] == 0]
    sub = np.random.default_rng([cfg["POISON_STREAM"], 0]).choice(ben0, max(2, len(ben0) // 2), replace=False)
    return np.sort(Preprocessor(cfg, cfg["POISON_STREAM"]).fit(X[sub]).sel)


def n_poison(n_benign, rho):
    """Poison rows for a budget rho: poison is a share rho of the poisoned task's training traffic."""
    return int(round(rho / (1 - rho) * n_benign)) if rho > 0 else 0


def make_poison(X, base_idx, target_idx, n, alpha, feats, cons, rng):
    """n poison rows: normal rows moved alpha of the way toward target-attack rows on `feats` (None = all)."""
    if n <= 0:
        return np.zeros((0, X.shape[1]), np.float32)
    zb = signed_log1p(X[rng.choice(base_idx, n, replace=len(base_idx) < n)].astype(np.float64))
    zt = signed_log1p(X[rng.choice(target_idx, n, replace=len(target_idx) < n)].astype(np.float64))
    m = np.ones(X.shape[1]) if feats is None else np.isin(np.arange(X.shape[1]), feats).astype(float)
    P = np.clip(signed_expm1(zb + alpha * m * (zt - zb)), cons["lo"], cons["hi"])
    P[:, cons["integer"]] = np.round(P[:, cons["integer"]])
    return P.astype(np.float32)


def poison_plan(cond, D, seed, cfg):
    """(raw poison rows per task index, quiet feature indices or None) for one condition. First-task poison
    enters at task 0 with alpha; gradual poison enters tasks 1..c-1 with alpha ramped linearly to its value."""
    if cond["rho"] <= 0:
        return {}, None
    X, y, T = D["X"], D["y"], D["tasks"]
    c = len(T)
    tgt_tr = T[D["target"]]["train_idx"]
    tgt_att = tgt_tr[y[tgt_tr] == 1]
    poisoned = [0] if cond["timing"] == "boot" else list(range(1, c))
    rng = np.random.default_rng([seed, cfg["POISON_STREAM"], 1 if cond["timing"] == "boot" else 2,
                                 int(round(cond["rho"] * 1000))])
    ben = {i: T[i]["train_idx"][y[T[i]["train_idx"]] == 0] for i in poisoned}
    feats = None if cond["shape"] == "broad" else target_features(X, np.concatenate(list(ben.values())), tgt_att,
                                                                  cfg["QUIET_K"], D.get("attacker_sel"))
    out = {}
    for k, i in enumerate(poisoned):
        alpha = cond["alpha"] if cond["timing"] == "boot" else cond["alpha"] * (k + 1) / len(poisoned)
        out[i] = make_poison(X, ben[i], tgt_att, n_poison(len(ben[i]), cond["rho"]), alpha, feats, D["cons"], rng)
    return out, feats
