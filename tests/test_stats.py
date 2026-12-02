"""The statistics helpers on fixed inputs."""

import numpy as np
import pandas as pd
import pytest

from robust_citadel.stats import holm, paired, recovery


def test_holm_matches_hand_computation():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(holm(p), [0.04, 0.09, 0.09, 0.20])


def _runs(values):
    return pd.DataFrame([dict(dataset="d", condition=c, seed=s, roc_LL=v)
                         for c, vs in values.items() for s, v in enumerate(vs)])


def test_paired_reports_direction_and_mean_difference():
    runs = _runs({"A": [0.80, 0.82, 0.79, 0.81], "B": [0.70, 0.73, 0.69, 0.72]})
    row = paired(runs, "d", "A", "B", "roc_LL", -1, "H", "primary")
    assert row["diff"] == pytest.approx(-0.095)
    assert row["in_direction"] == "4/4"
    assert row["p"] < 0.001


def test_recovery_is_share_of_lost_detection_won_back():
    runs = _runs({"G0__P_clean": [0.80, 0.81, 0.79, 0.80, 0.82],
                  "G0__X": [0.70, 0.71, 0.69, 0.70, 0.72],
                  "G12__X": [0.75, 0.76, 0.74, 0.75, 0.77]})
    r = recovery(runs, "d", "X", "roc_LL", "P_clean")
    assert r["applicable"] and r["recovery"] == pytest.approx(0.5)
    assert r["supported"] == "yes"
