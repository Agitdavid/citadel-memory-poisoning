"""The three experiment phases, as called by notebooks 01-03: baseline (B0), attack, and defence."""

import gc
import os
import pickle
import time

import torch

from . import config as C
from .data import load_dataset, log
from .poison import attacker_feature_view, flow_constraints
from .runner import baseline_tag, gate1_tuning_conditions, run_conditions, run_one, save_json, select_target, tune_gate1
from .tasks import make_tasks, task_table


def prepare(ds, cfg, protocol=None, input_root=C.INPUT_ROOT, verbose=True):
    """Load a dataset and build its task sequence. Returns the dataset bundle used by every run."""
    t0 = time.time()
    X, y, src, feats, info = load_dataset(ds, cfg["TASK_SEED"], cfg, input_root)
    protocol = protocol or C.PROTOCOLS.get(ds, ["concept"])[0]
    tasks = make_tasks(X, y, src, protocol, cfg["TASK_SEED"], cfg)
    if verbose:
        log(f"{ds}: {X.shape[0]:,} rows x {X.shape[1]} features, attack share {y.mean():.3f} ({time.time() - t0:.0f}s)")
        print(f"{ds} / {protocol} tasks:\n" + task_table(y, tasks).to_string(index=False))
    return dict(dataset=ds, protocol=protocol, X=X, y=y, features=feats, tasks=tasks, info=info, src=src)


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_baseline(ds, configs, out_dir, protocol=None, config_names=("default", "tuned"), **kw):
    """B0: clean CITADEL runs for each named configuration and seed (files <ds>_<protocol>_<config>_seed<n>)."""
    os.makedirs(out_dir, exist_ok=True)
    D, done = prepare(ds, configs["default"], protocol, **kw), 0
    for cn in config_names:
        for seed in configs[cn]["SEEDS"]:
            tag = baseline_tag(ds, D["protocol"], cn, seed)
            path = os.path.join(out_dir, tag + ".json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            res, model, pre = run_one(configs[cn], seed, D)
            res.update(config_name=cn, wall_s=round(time.time() - t0, 1),
                       config={k: v for k, v in configs[cn].items() if k not in ("DATASETS", "DATA_DIRS")})
            save_json(res, path)
            torch.save(model.state_dict(), os.path.join(out_dir, tag + "_mae.pt"))
            with open(os.path.join(out_dir, tag + "_pre.pkl"), "wb") as fh:
                pickle.dump(pre.state(), fh)
            done += 1
            log(f"done {tag}: adj LL {res['adj']['LL_PR_AUC']:.4f} | raw LL {res['raw']['LL_PR_AUC']:.4f} "
                f"BWT {res['raw']['BWT']:.4f} FWT {res['raw']['FWT']:.4f} | ROC LL {res['roc']['LL_PR_AUC']:.4f} "
                f"({res['wall_s']}s)")
    _free()
    return done


def _with_target(ds, D, cfg, run_dir, clean, path):
    choice = select_target(ds, D, cfg, run_dir, clean=clean, path=path)
    D["target"] = choice["target"]
    D["cons"] = D.get("cons", flow_constraints(D["X"]))
    D["attacker_sel"] = attacker_feature_view(D, cfg)
    return choice


def run_attack_phase(ds, configs, out_dir, config_name=None, **kw):
    """The 13 attack conditions x seeds: clean runs, then the target rule, the attacker's view, the rest."""
    cn = config_name or C.DATASET_CONFIG.get(ds, "default")
    cfg = configs[cn]
    conds = C.attack_conditions(cfg)
    D = prepare(ds, cfg, **kw)
    D.update(cons=flow_constraints(D["X"]), target=None)
    clean = ["P_clean", "F_clean", "F25_clean"]
    done = run_conditions(ds, cn, configs, D, clean, conds, cfg["SEEDS"], out_dir, save_models=True)
    choice = _with_target(ds, D, cfg, out_dir, ("P_clean", "F_clean"), os.path.join(out_dir, f"target_{ds}.json"))
    log(f"{ds}: target = {choice['target_name']} (room {choice['room']:.3f}); "
        f"attacker's view: {len(D['attacker_sel'])} features")
    rest = [k for k in conds if k not in clean]
    done += run_conditions(ds, cn, configs, D, rest, conds, cfg["SEEDS"], out_dir)
    _free()
    return done


def run_defence_phase(ds, configs, out_dir, gate2_mode="cap", config_name=None, gate1_params=None, **kw):
    """Gated runs. Cells that do not depend on Gate 2 (G0, G1), the target and the Gate 1 setting live in
    out_dir/shared and are reused by both Gate 2 forms; G2 and G12 runs go to out_dir/<gate2_mode>.
    gate1_params: a fixed Gate 1 setting; None runs the tuning rule on held-out clean seeds."""
    cn = config_name or C.DATASET_CONFIG.get(ds, "default")
    configs = {k: dict(v, GATE2_MODE=gate2_mode) for k, v in configs.items()}
    cfg = configs[cn]
    shared, mode_dir = os.path.join(out_dir, "shared"), os.path.join(out_dir, gate2_mode)
    os.makedirs(shared, exist_ok=True)
    conds = C.defence_conditions(cfg)
    D = prepare(ds, cfg, **kw)
    D.update(cons=flow_constraints(D["X"]), target=None)
    clean = ["G0__P_clean", "G0__F_clean"]
    done = run_conditions(ds, cn, configs, D, clean, conds, cfg["SEEDS"], shared, save_models=True)
    choice = _with_target(ds, D, cfg, shared, tuple(clean), os.path.join(shared, f"target_{ds}.json"))
    log(f"{ds}: target = {choice['target_name']} (room {choice['room']:.3f})")
    gate_file = os.path.join(shared, f"gate_{ds}.json")
    if gate1_params is not None:
        gate = dict(dataset=ds, params=gate1_params, note="fixed setting", table=[],
                    fixed=dict(GATE1_W=cfg["GATE1_W"], GATE1_R_CORR=cfg["GATE1_R_CORR"]))
        save_json(gate, gate_file)
    else:
        tune = gate1_tuning_conditions(cfg, C.attack_conditions(cfg), C.gated)
        gate = tune_gate1(ds, cn, configs, D, tune, os.path.join(shared, "tune"), path=gate_file)
    D["gate_params"] = gate["params"]
    log(f"{ds}: Gate 1 setting {gate['params']}")
    rest = [k for k in conds if k not in clean]
    same = [k for k in rest if conds[k]["gate"] in ("G0", "G1")]
    done += run_conditions(ds, cn, configs, D, same, conds, cfg["SEEDS"], shared)
    done += run_conditions(ds, cn, configs, D, [k for k in rest if k not in same], conds, cfg["SEEDS"], mode_dir)
    _free()
    return done
