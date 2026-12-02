"""The package reproduces, exactly, the run files of the notebooks that produced the paper.

tests/reference/ holds run files made by the four original experiment notebooks (baseline, attack, defence with
the Gate 2 quota, defence with the Gate 2 cap) in their synthetic quick mode on CPU: 8,000 synthetic rows,
2 seeds, a 1,500-row memory and 3 MAE epochs. This test re-runs the same phases with the package and compares
every result field. Timing fields, paths and the stored configuration are not compared.
"""

import glob
import json
import math
import os

import pytest

from robust_citadel import config as C
from robust_citadel import pipeline

REF = os.path.join(os.path.dirname(__file__), "reference")
IGNORE = {"memory_update_s", "train_s", "g1_s", "wall_s", "inference_ms_per_sample", "device", "device_name",
          "config", "data_info"}
# Fields the package records that the first defence notebook (Gate 2 quota) did not yet log. They may appear only
# on the new side; every field the reference has must still match exactly.
ADDED = {"gate2_stats"}
PHASES = ["baseline", "attack", "defence_quota", "defence_cap"]


def _same(a, b, path="", out=None):
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k in IGNORE:
                continue
            if k not in a and k in b and k in ADDED:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                _same(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{path}[{i}]", out)
    elif isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        pass
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


@pytest.fixture(scope="session")
def produced(tmp_path_factory):
    os.environ.setdefault("B0_MAX_ROWS", "8000")
    configs = C.make_configs(quick=True)
    root = tmp_path_factory.mktemp("runs")
    pipeline.run_baseline("synthetic", configs, str(root / "baseline"), protocol="concept", verbose=False)
    pipeline.run_attack_phase("synthetic", configs, str(root / "attack"), verbose=False)
    pipeline.run_defence_phase("synthetic", configs, str(root / "defence_quota"), gate2_mode="quota", verbose=False)
    pipeline.run_defence_phase("synthetic", configs, str(root / "defence_cap"), gate2_mode="cap",
                               gate1_params=C.GATE1_SETTINGS["synthetic"], verbose=False)
    return root


def _reference_files():
    return [(ph, os.path.relpath(f, os.path.join(REF, ph))) for ph in PHASES
            for f in sorted(glob.glob(os.path.join(REF, ph, "**", "*.json"), recursive=True))]


@pytest.mark.parametrize("phase,name", _reference_files())
def test_run_file_matches_reference(produced, phase, name):
    with open(os.path.join(REF, phase, name)) as fh:
        ref = json.load(fh)
    base = os.path.basename(name)
    hits = glob.glob(os.path.join(produced, phase, "**", base), recursive=True)
    assert hits, f"{phase}/{base} was not produced"
    with open(hits[0]) as fh:
        new = json.load(fh)
    if base.startswith("gate_"):            # the stored setting, not its free-text note
        ref, new = ref["params"], new["params"]
    diffs = _same(ref, new)
    assert not diffs, f"{phase}/{base}: {len(diffs)} differences, first: {diffs[:5]}"
