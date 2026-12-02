"""Continual-learning component (CITADEL Sec. 3.2) with the plasticity fix and the memory-origin log.

KS drift test and severity (paper Eq. 3), level assignment and geometric allocation (Eqs. 4-5), Strategic
Forgetting and Sampling (Eqs. 6-7), and summarisation to the budget with k-means.
"""

import numpy as np
import torch
from scipy.stats import ks_2samp
from sklearn.cluster import MiniBatchKMeans

from .gates import gate2_pick

EPS = 1e-8


def ks_drift(X_new, M, cfg, rng):
    a = X_new[rng.choice(len(X_new), min(len(X_new), cfg["KS_MAX_N"]), replace=False)]
    b = M[rng.choice(len(M), min(len(M), cfg["KS_MAX_N"]), replace=False)]
    res = [ks_2samp(a[:, j], b[:, j]) for j in range(X_new.shape[1])]
    stats = np.array([r.statistic for r in res])
    pvals = np.array([r.pvalue for r in res])
    alpha = cfg["KS_ALPHA"] / (X_new.shape[1] if cfg.get("KS_RULE", "any") == "bonferroni" else 1)
    return bool((pvals < alpha).any()), float(stats.mean())


def _bins(X, b):
    return torch.as_tensor(np.clip((X * b).astype(np.int64), 0, b - 1))


def _hist(bins, w, b):
    """Per-feature weighted histograms, shape (d, b), each row normalised to sum to 1."""
    n, d = bins.shape
    flat = (bins + torch.arange(d) * b).reshape(-1)
    H = torch.zeros(d * b).scatter_add(0, flat, w.unsqueeze(1).expand(n, d).reshape(-1)).view(d, b)
    return H / w.sum().clamp_min(EPS)


def _kl(P, Q):
    P = (P + EPS) / (P + EPS).sum(1, keepdim=True)
    Q = (Q + EPS) / (Q + EPS).sum(1, keepdim=True)
    return (P * (P / Q).log()).sum()


def _optimise(loss_fn, n, cfg, seed):
    g = torch.Generator().manual_seed(seed)
    theta = (0.01 * torch.randn(n, generator=g)).requires_grad_()
    opt = torch.optim.Adam([theta], lr=cfg["SSF_LR"])
    for _ in range(cfg["SSF_STEPS"]):
        loss = loss_fn(torch.sigmoid(theta))
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = torch.sigmoid(theta).detach().numpy()
    return (w - w.min()) / (w.max() - w.min() + EPS)   # normalise to [0, 1]


def strategic_forget(M_temp, X_new, cfg, seed):
    """Weight memory rows so the weighted memory histograms match the new data; drop the lowest weights (A5)."""
    b = cfg["N_BINS"]
    Hn = _hist(_bins(X_new, b), torch.ones(len(X_new)), b)
    Bm = _bins(M_temp, b)
    w = _optimise(lambda w: _kl(Hn, _hist(Bm, w, b)), len(M_temp), cfg, seed)
    order = np.argsort(w)
    if cfg["FORGET_POLICY"] == "quota":               # remove the FORGET_K lowest weights
        drop = order[: cfg["FORGET_K"]]
    else:                                             # all weights below the threshold, topped up to FORGET_K
        drop = np.flatnonzero(w < cfg["FORGET_THRESHOLD"])
        if len(drop) < cfg["FORGET_K"]:
            rest = order[~np.isin(order, drop)]
            drop = np.r_[drop, rest[: cfg["FORGET_K"] - len(drop)]].astype(int)
    drop = drop[: max(0, len(M_temp) - 1)]           # never empty the buffer
    keep = np.setdiff1d(np.arange(len(M_temp)), drop)
    return M_temp[keep], len(drop)


def strategic_sample(M_temp, X_new, cfg, seed):
    """Weight new rows so the merged histogram matches the new data; add the SAMPLE_K highest weights."""
    b = cfg["N_BINS"]
    Bn = _bins(X_new, b)
    Hn = _hist(Bn, torch.ones(len(X_new)), b)
    Ht = _hist(_bins(M_temp, b), torch.ones(len(M_temp)), b)
    w = _optimise(lambda w: _kl(Hn, (Ht + _hist(Bn, w, b)) / 2), len(X_new), cfg, seed)
    sel = np.argsort(-w)[: cfg["SAMPLE_K"]]
    return np.vstack([M_temp, X_new[sel]])


def summarize(X, n, cfg, seed):
    """Downsize to n rows: the n rows closest to any of SUMMARY_CLUSTERS k-means centroids, or, with Gate 2 on
    (cfg["GATE2"]), the rows Gate 2 keeps from the same clustering."""
    if len(X) <= n:
        return X
    if n <= 0:
        return X[:0]
    km = MiniBatchKMeans(min(cfg["SUMMARY_CLUSTERS"], n), random_state=seed, n_init=3, batch_size=2048).fit(X)
    dist = km.transform(X)
    if cfg.get("GATE2"):
        return X[gate2_pick(dist, n, cfg)]
    return X[np.argsort(dist.min(1))[:n]]


class HierarchicalMemory:
    def __init__(self, cfg, seed):
        self.cfg, self.seed = cfg, seed
        self.L = cfg["N_LEVELS"]
        self.entries = {lvl: [] for lvl in range(1, self.L + 1)}
        g = cfg["GAMMA"] ** -np.arange(self.L, dtype=float)
        self.share = g / g.sum()

    def alloc(self, lvl):                            # geometric allocation
        return int(self.cfg["MEMORY_SIZE"] * self.share[lvl - 1])

    def level(self, s):                              # severity -> level 1..L
        lam = self.cfg["LAMBDA"]
        v = 1 + (self.L - 1) * np.expm1(lam * s) / np.expm1(lam)
        return int(np.clip(np.floor(v + 0.5), 1, self.L))

    def insert(self, X, lvl):
        self.entries[lvl].append(X)
        per_entry = self.alloc(lvl) // len(self.entries[lvl])
        self.entries[lvl] = [summarize(E, per_entry, self.cfg, self.seed) for E in self.entries[lvl]]

    def data(self):
        parts = [E for lvl in self.entries for E in self.entries[lvl] if len(E)]
        return np.vstack(parts) if parts else np.zeros((0, 0), np.float32)

    def sizes(self):
        return {lvl: int(sum(len(E) for E in es)) for lvl, es in self.entries.items() if es}


class PlasticHierarchicalMemory(HierarchicalMemory):
    """Plasticity fix (paper Eq. 8): each entry is an (old rows, new rows) pair, and the new part keeps
    PLASTIC_NEW_SHARE of the entry's budget at every re-summarisation; spare rows go to the other part."""

    def insert(self, X_old, lvl, X_new=None):
        self.entries[lvl].append((X_old, X_old[:0] if X_new is None else X_new))
        per_entry = self.alloc(lvl) // len(self.entries[lvl])
        self.entries[lvl] = [self._shrink(o, n, per_entry) for o, n in self.entries[lvl]]

    def _shrink(self, old, new, n):
        n_new = min(len(new), int(round(self.cfg["PLASTIC_NEW_SHARE"] * n)))
        n_old = min(len(old), n - n_new)
        n_new = min(len(new), n - n_old)
        return summarize(old, n_old, self.cfg, self.seed), summarize(new, n_new, self.cfg, self.seed)

    def data(self):
        parts = [P for lvl in self.entries for E in self.entries[lvl] for P in E if len(P)]
        return np.vstack(parts) if parts else np.zeros((0, 0), np.float32)

    def sizes(self):
        return {lvl: int(sum(len(o) + len(n) for o, n in es)) for lvl, es in self.entries.items() if es}


class MemoryStrategy:
    """'citadel' = CITADEL's Alg. 1; 'citadel_plastic' = Alg. 1 with the plasticity fix; 'ssf_only' and
    'hier_only' = CITADEL's ablations; 'replay' and 'finetune' = reference points."""

    def __init__(self, mode, cfg, seed):
        self.mode, self.cfg, self.seed = mode, cfg, seed
        self.rng = np.random.default_rng(seed)
        self.hm = (PlasticHierarchicalMemory if mode == "citadel_plastic" else HierarchicalMemory)(cfg, seed)
        self.buf = None
        self.per_task = []
        self.step = 0

    def _rand(self, X, n):
        return X[self.rng.choice(len(X), min(n, len(X)), replace=False)]

    def data(self):
        if self.mode in ("citadel", "citadel_plastic", "hier_only"):
            return self.hm.data()
        if self.mode == "replay":
            return np.vstack(self.per_task)
        return self.buf

    def update(self, X_new, gate=None):
        cfg, info = self.cfg, dict(drift=None, severity=None, level=None, dropped=0)
        self.step += 1
        seed = self.seed * 1000 + self.step
        cand = self._rand(X_new, cfg["SSF_MAX_NEW"])
        if self.mode == "finetune":
            self.buf = self._rand(X_new, cfg["MEMORY_SIZE"])
            info["changed"] = True
        elif self.mode == "replay":
            self.per_task.append(X_new)
            share = cfg["MEMORY_SIZE"] // len(self.per_task)
            self.per_task = [self._rand(P, share) for P in self.per_task]
            info["changed"] = True
        elif self.mode == "ssf_only":
            if self.buf is None:
                self.buf = self._rand(X_new, cfg["MEMORY_SIZE"])
                info["changed"] = True
            else:
                drift, s = ks_drift(X_new, self.buf, cfg, self.rng)
                info.update(drift=drift, severity=s, changed=drift)
                if drift:
                    temp, info["dropped"] = strategic_forget(self.buf.copy(), cand, cfg, seed)
                    temp = strategic_sample(temp, cand, cfg, seed + 1)
                    self.buf = self._rand(temp, cfg["MEMORY_SIZE"])
        else:  # citadel / citadel_plastic / hier_only
            plastic = self.mode == "citadel_plastic"
            M = self.hm.data()
            if len(M) == 0:                          # first task fills the empty memory (Alg. 1, lines 1-2)
                if plastic:
                    self.hm.insert(X_new[:0], 1, X_new)
                else:
                    self.hm.insert(X_new, 1)
                info.update(level=1, changed=True)
            else:
                drift, s = ks_drift(X_new, M, cfg, self.rng)
                info.update(drift=drift, severity=s, changed=drift)
                if drift:
                    if self.mode in ("citadel", "citadel_plastic"):
                        temp, info["dropped"] = strategic_forget(M.copy(), cand, cfg, seed)
                        n_old = len(temp)
                        temp = strategic_sample(temp, cand, cfg, seed + 1)   # old rows first, then the new ones
                    else:
                        temp = X_new
                    lvl = self.hm.level(s)
                    if gate is not None and gate.ready() and self.mode in ("citadel", "citadel_plastic"):
                        kept, tele = gate.filter(temp[n_old:])   # Gate 1 screens only the update's new rows
                        temp = np.vstack([temp[:n_old], kept]).astype(temp.dtype, copy=False)
                        info.update(tele)
                    if plastic:
                        self.hm.insert(temp[:n_old], lvl, temp[n_old:])
                    else:
                        self.hm.insert(temp, lvl)
                    info["level"] = lvl
        info["memory_size"] = int(len(self.data()))
        return info


class OriginTracker:
    """Memory-origin log: which task streamed each memory row. Memory rows are exact copies of streamed rows,
    so each can be traced; a row streamed identically by two origins is counted as 'ambiguous'."""

    def __init__(self, names):
        self.names, self.owner = names, {}

    def add(self, F, i):
        for k in map(bytes, np.ascontiguousarray(F)):
            o = self.owner.setdefault(k, i)
            if o != i:
                self.owner[k] = -1

    def count(self, F, i):
        """How many rows of F were streamed by origin i."""
        return int(sum(self.owner.get(k) == i for k in map(bytes, np.ascontiguousarray(F))))

    def shares(self, M):
        if len(M) == 0:
            return {}
        ids = np.array([self.owner.get(k, -2) for k in map(bytes, np.ascontiguousarray(M))])
        names = {-1: "ambiguous", -2: "unknown", **dict(enumerate(self.names))}
        return {names[v]: round(float((ids == v).mean()), 4) for v in np.unique(ids)}
