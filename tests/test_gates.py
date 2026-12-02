"""Invariants of the two Gate 2 forms."""

import numpy as np
import pytest

from robust_citadel.gates import reset_gate2_stats, share_capped_pick, share_quota_pick


def _dist(seed, n_rows=400, k=5):
    rng = np.random.default_rng(seed)
    sizes = rng.dirichlet(np.ones(k) * 0.5) * n_rows
    lab = np.repeat(np.arange(k), np.maximum(1, sizes.astype(int)))[:n_rows]
    dist = rng.uniform(1.0, 3.0, (len(lab), k))
    dist[np.arange(len(lab)), lab] = rng.uniform(0.0, 1.0, len(lab))   # each row nearest its own centroid
    return dist, lab


@pytest.mark.parametrize("seed", range(20))
def test_quota_gives_each_cluster_its_share(seed):
    dist, lab = _dist(seed)
    n = 150
    keep = share_quota_pick(dist, n)
    counts = np.bincount(lab, minlength=dist.shape[1])
    got = np.bincount(lab[keep], minlength=dist.shape[1])
    assert len(keep) == n == len(set(keep))
    assert np.all(np.abs(got - n * counts / counts.sum()) < 1)


@pytest.mark.parametrize("seed", range(20))
def test_cap_keeps_n_rows_within_twice_the_share(seed):
    reset_gate2_stats()
    dist, lab = _dist(seed)
    n = 150
    keep = share_capped_pick(dist, n, mult=2.0)
    counts = np.bincount(lab, minlength=dist.shape[1])
    got = np.bincount(lab[keep], minlength=dist.shape[1])
    assert len(keep) == n == len(set(keep))
    assert np.all(got <= np.ceil(2.0 * n * counts / counts.sum() - 1e-9))


@pytest.mark.parametrize("seed", range(20))
def test_cap_leaves_the_summariser_alone_when_no_cluster_is_over_cap(seed):
    dist, lab = _dist(seed)
    n = 150
    plain = np.argsort(dist.min(1))[:n]
    counts = np.bincount(lab, minlength=dist.shape[1])
    s = np.bincount(lab[plain], minlength=dist.shape[1])
    if np.all(s <= np.ceil(1e6 * n * counts / counts.sum())):
        assert set(share_capped_pick(dist, n, mult=1e6)) == set(plain)
