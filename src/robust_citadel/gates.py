"""The two admission gates (paper Sec. 3.4).

Gate 1 (admission and quarantine) screens an update's new rows with the current detector before they are
inserted. Gate 2 (share rule) limits how many rows each k-means cluster keeps when the memory is summarised
to its budget, in one of two forms: the quota (every cluster gets exactly its share of the batch) or the cap
(the summariser's own choice, trimmed only where a cluster holds more than GATE2_CAP_MULT times its share).
"""

import time

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .model import encode

GATE_FIELDS = ["g1_candidates", "g1_admitted", "g1_quarantined", "g1_rejected", "g1_promoted", "g1_expired",
               "g1_poison_admitted", "g1_poison_quarantined", "g1_poison_rejected", "g1_poison_promoted", "g1_s"]

GATE2_STATS = dict(calls=0, trimmed=0, fallback=0)   # rows trimmed by the cap and filled by its last resort


def reset_gate2_stats():
    GATE2_STATS.update(calls=0, trimmed=0, fallback=0)


def share_quota_pick(dist, n):
    """Gate 2, quota form: indices of n rows; cluster c keeps n * |c| / |X| rows (largest remainder), nearest
    its centroid first. dist is the k-means transform of the rows (n < len(dist)). Returned nearest-first."""
    lab, d = dist.argmin(1), dist.min(1)
    counts = np.bincount(lab, minlength=dist.shape[1])
    quota = n * counts / counts.sum()
    q = np.floor(quota).astype(int)
    q[np.argsort(-(quota - q), kind="stable")[: n - int(q.sum())]] += 1
    keep = [idx[np.argsort(d[idx], kind="stable")[:k]]
            for idx, k in ((np.flatnonzero(lab == c), q[c]) for c in range(len(counts))) if k > 0]
    keep = np.concatenate(keep) if keep else np.zeros(0, int)
    return keep[np.argsort(d[keep], kind="stable")]


def share_capped_pick(dist, n, mult=2.0):
    """Gate 2, cap form: indices of n rows. Start from the summariser's own choice (the n rows nearest any
    centroid); trim each cluster to at most ceil(mult * n * |c| / |X|) rows, keeping those nearest its centroid;
    give the freed rows to under-cap clusters in proportion to what the summariser already gave them. Only if
    they are all full are the remaining rows taken from clusters the summariser ignored. Returned nearest-first.
    mult must exceed 1: at exactly 1 the caps sum to n, and trimming forces rows into ignored clusters, which
    is the quota again."""
    lab, d = dist.argmin(1), dist.min(1)
    k = dist.shape[1]
    counts = np.bincount(lab, minlength=k)
    cap = np.ceil(mult * n * counts / counts.sum() - 1e-9).astype(int)
    s = np.bincount(lab[np.argsort(d, kind="stable")[:n]], minlength=k)   # the summariser's choice, per cluster
    keep = np.minimum(s, cap)
    trimmed = int((s - keep).sum())
    free = n - int(keep.sum())
    while free > 0:
        room = cap - keep
        w = np.where((room > 0) & (s > 0), s, 0).astype(float)
        if w.sum() == 0:
            break
        add = np.minimum(np.floor(free * w / w.sum()).astype(int), room)
        if add.sum() == 0:                        # remainder: one row each, most-favoured clusters first
            for c in np.argsort(-w, kind="stable")[:free]:
                if w[c] > 0:
                    add[c] = 1
        keep += add
        free -= int(add.sum())
    idx = [np.flatnonzero(lab == c) for c in range(k)]
    order = [i[np.argsort(d[i], kind="stable")] for i in idx]
    fallback = 0
    if free > 0:                                  # last resort: under-cap clusters the summariser ignored
        extra = np.concatenate([o[keep[c]:cap[c]] for c, o in enumerate(order)])
        pick = extra[np.argsort(d[extra], kind="stable")[:free]]
        np.add.at(keep, lab[pick], 1)
        fallback = int(len(pick))
    GATE2_STATS["calls"] += 1
    GATE2_STATS["trimmed"] += trimmed
    GATE2_STATS["fallback"] += fallback
    out = np.concatenate([o[:keep[c]] for c, o in enumerate(order) if keep[c] > 0])
    return out[np.argsort(d[out], kind="stable")]


def gate2_pick(dist, n, cfg):
    """The rows Gate 2 keeps, in the form set by cfg["GATE2_MODE"]."""
    if cfg.get("GATE2_MODE", "cap") == "quota":
        return share_quota_pick(dist, n)
    return share_capped_pick(dist, n, cfg.get("GATE2_CAP_MULT", 2.0))


class Gate1:
    """Gate 1, admission and quarantine. Scores an update's new rows with the current detector (MAE encoder +
    LOF fitted on the current memory); inactive until the first detector exists. Thresholds come from the
    update's own candidates: after drift every new row is atypical for the old memory, so a threshold set
    against the memory would admit nothing, whereas ranking within the batch keeps the memory able to learn.
    The least typical GATE1_Q_ADMIT share is held back; rows within GATE1_MARGIN SDs below the cut are
    quarantined and promoted if, within GATE1_W gate calls, at least GATE1_M_CORR later candidates lie within
    GATE1_R_CORR times the memory's median nearest-neighbour latent distance. The rest are rejected."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.Q, self.age = None, np.zeros(0, int)   # quarantined feature rows, and their age in gate calls
        self.model = self.pre = self.lof = None
        self.last = None                            # row groups of the last call, for the poison telemetry

    def bind(self, model, pre, lof):
        self.model, self.pre, self.lof = model, pre, lof

    def ready(self):
        return self.lof is not None

    def _latent(self, F):
        return encode(self.model, self.pre.images(F))

    def _radius(self):
        nn = self.lof.kneighbors(n_neighbors=1)[0][:, 0]   # each memory row's nearest other memory row
        pos = nn[nn > 0]
        return self.cfg["GATE1_R_CORR"] * float(np.median(pos) if len(pos) else 0.0)

    def filter(self, cand):
        t0, cfg, lof = time.time(), self.cfg, self.lof
        z = self._latent(cand) if len(cand) else None
        g = lof.decision_function(z) if len(cand) else np.zeros(0)
        t_admit = float(np.quantile(g, cfg["GATE1_Q_ADMIT"])) if len(g) else 0.0
        t_quar = t_admit - cfg["GATE1_MARGIN"] * (float(g.std()) if len(g) else 0.0)
        admit = g >= t_admit
        hold = (g >= t_quar) & ~admit
        promoted, n_exp = cand[:0], 0
        if self.Q is not None and len(self.Q):
            self.age += 1
            if len(cand):
                hits = NearestNeighbors().fit(z).radius_neighbors(self._latent(self.Q), self._radius(),
                                                                  return_distance=False)
                prom = np.array([len(h) for h in hits]) >= cfg["GATE1_M_CORR"]
            else:
                prom = np.zeros(len(self.Q), bool)
            exp = ~prom & (self.age >= cfg["GATE1_W"])
            promoted, n_exp = self.Q[prom], int(exp.sum())
            stay = ~prom & ~exp
            self.Q, self.age = self.Q[stay], self.age[stay]
        held = cand[hold]
        self.Q = held if self.Q is None else np.vstack([self.Q, held])
        self.age = np.r_[self.age, np.zeros(len(held), int)]
        self.last = dict(admitted=cand[admit], quarantined=held, rejected=cand[~admit & ~hold], promoted=promoted)
        kept = np.vstack([cand[admit], promoted])
        return kept, dict(g1_candidates=int(len(cand)), g1_admitted=int(admit.sum()), g1_quarantined=int(hold.sum()),
                          g1_rejected=int((~admit & ~hold).sum()), g1_promoted=int(len(promoted)), g1_expired=n_exp,
                          g1_held=int(len(self.Q)), g1_tau_admit=round(t_admit, 4), g1_s=round(time.time() - t0, 3))
