"""Task construction: CITADEL's concept protocol and a chronological protocol for CIC-IDS-2017."""

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


def split_7030(idx, rng, test_size):
    idx = rng.permutation(idx)
    n_test = int(round(len(idx) * test_size))
    if len(idx) >= 2:
        n_test = min(max(n_test, 1), len(idx) - 1)
    return np.sort(idx[n_test:]), np.sort(idx[:n_test])


def make_concept_tasks(X, y, c, seed, test_size):
    """Concept protocol (CITADEL Sec. 3.2.1, Alg. 2): k-means splits normal and attack traffic into c clusters
    each; normal clusters are taken in turn and paired with the nearest attack cluster not yet used (centroid
    distance in standardised signed-log space); each pair is split 70/30 into training and test rows."""
    rng = np.random.default_rng(seed)
    Z = StandardScaler().fit_transform(np.sign(X) * np.log1p(np.abs(X)))
    norm, anom = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    km_n = MiniBatchKMeans(c, random_state=seed, n_init=3, batch_size=4096).fit(Z[norm])
    km_a = MiniBatchKMeans(c, random_state=seed, n_init=3, batch_size=4096).fit(Z[anom])
    phi = [norm[km_n.labels_ == i] for i in range(c)]
    gam = [anom[km_a.labels_ == i] for i in range(c)]
    remaining = list(range(c))
    tasks = []
    for i in range(c):
        mu = Z[phi[i]].mean(0)
        dists = [np.linalg.norm(mu - Z[gam[j]].mean(0)) for j in remaining]
        j = remaining.pop(int(np.argmin(dists)))
        tr_n, te_n = split_7030(phi[i], rng, test_size)
        tr_a, te_a = split_7030(gam[j], rng, test_size)
        tasks.append(dict(name=f"concept{i}", train_idx=np.r_[tr_n, tr_a], test_idx=np.r_[te_n, te_a]))
    return tasks


DAY_ORDER = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def make_chronological_tasks(y, src, seed, test_size):
    """One task per capture day (day name in the file name); a day without attacks joins the next day."""
    rng = np.random.default_rng(seed)
    day_of = np.array([next((d for d in DAY_ORDER if d in s.lower()), "unknown") for s in src])
    groups, carry = [], np.array([], dtype=int)
    for d in DAY_ORDER + ["unknown"]:
        idx = np.r_[carry, np.flatnonzero(day_of == d)].astype(int)
        if len(idx) == 0:
            continue
        if y[idx].sum() == 0:
            carry = idx
            continue
        groups.append((d, idx))
        carry = np.array([], dtype=int)
    if len(carry) and groups:
        groups[-1] = (groups[-1][0], np.r_[groups[-1][1], carry])
    tasks = []
    for d, idx in groups:
        tr_n, te_n = split_7030(idx[y[idx] == 0], rng, test_size)
        tr_a, te_a = split_7030(idx[y[idx] == 1], rng, test_size)
        tasks.append(dict(name=d, train_idx=np.r_[tr_n, tr_a], test_idx=np.r_[te_n, te_a]))
    return tasks


def make_tasks(X, y, src, protocol, seed, cfg):
    if protocol == "chronological":
        return make_chronological_tasks(y, src, seed, cfg["TEST_SIZE"])
    return make_concept_tasks(X, y, cfg["N_CONCEPTS"], seed, cfg["TEST_SIZE"])


def task_table(y, tasks):
    t = pd.DataFrame([dict(task=k["name"],
                           train_benign=int((y[k["train_idx"]] == 0).sum()),
                           train_attack=int((y[k["train_idx"]] == 1).sum()),
                           test_benign=int((y[k["test_idx"]] == 0).sum()),
                           test_attack=int((y[k["test_idx"]] == 1).sum())) for k in tasks])
    t["test_attack_share"] = (t.test_attack / (t.test_attack + t.test_benign)).round(3)
    return t
