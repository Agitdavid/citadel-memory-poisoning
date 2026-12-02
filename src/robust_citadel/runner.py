"""One run of the detector over a task sequence, clean (B0) or under a poisoning condition with optional gates,
plus the target rule, resumable batches of runs and the Gate 1 tuning rule. Every run is saved as one JSON file.
"""

import itertools
import json
import os
import pickle
import platform
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor

from .data import log
from .features import Preprocessor
from .gates import GATE2_STATS, Gate1, reset_gate2_stats
from .memory import MemoryStrategy, OriginTracker
from .metrics import chance_adjusted, cl_metrics, safe_metric
from .model import DEVICE, ConvMAE, encode, set_seed, train_mae
from .poison import poison_plan


def to_json(o):
    return o.item() if hasattr(o, "item") else str(o)


def save_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=to_json)


def _device_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor()


def _fit_rows(cfg, TASKS, y_all):
    fit_idx = (np.concatenate([t["train_idx"] for t in TASKS]) if cfg["FIT_PREPROC_ON"] == "all_benign_train"
               else TASKS[0]["train_idx"])
    return fit_idx[y_all[fit_idx] == 0]


def _inference_ms(cfg, seed, TASKS, X_raw, pre, model, lof):
    """Per-sample inference cost: raw features -> preprocessing -> encoder -> LOF score."""
    rng = np.random.default_rng(seed)
    ti = np.concatenate([t["test_idx"] for t in TASKS])
    ti = rng.choice(ti, min(len(ti), cfg["TIMING_N"]), replace=False)
    t_inf = time.time()
    lof.score_samples(encode(model, pre.images(pre.features(X_raw[ti]))))
    return (time.time() - t_inf) / len(ti) * 1000


def _fit_detector(model, pre, mem, cfg, seed):
    if not cfg["MAE_WARM_START"]:
        model = ConvMAE(cfg["IMG_SIZE"], cfg["ENC_CHANNELS"], cfg["LATENT_DIM"]).to(DEVICE)
    loss = train_mae(model, pre.images(mem), pre.feat_pix, cfg, seed)
    lof = LocalOutlierFactor(n_neighbors=max(1, min(cfg["LOF_NEIGHBORS"], len(mem) - 1)), novelty=True).fit(
        encode(model, pre.images(mem)))
    return model, lof, loss


def run_one(cfg, seed, D):
    """Clean B0 run. D: dataset bundle with X, y, features, tasks, dataset, protocol, info."""
    set_seed(seed)
    X_raw, y_all, TASKS = D["X"], D["y"], D["tasks"]
    c = len(TASKS)
    pre = Preprocessor(cfg, seed).fit(X_raw[_fit_rows(cfg, TASKS, y_all)])
    F_all = pre.features(X_raw)
    test_imgs = [pre.images(F_all[t["test_idx"]]) for t in TASKS]
    test_y = [y_all[t["test_idx"]] for t in TASKS]
    prev = [float(v.mean()) for v in test_y]

    model = ConvMAE(cfg["IMG_SIZE"], cfg["ENC_CHANNELS"], cfg["LATENT_DIM"]).to(DEVICE)
    strat = MemoryStrategy("citadel", cfg, seed)
    tracker = OriginTracker([t["name"] for t in TASKS])
    R_pr, R_roc = np.full((c, c), np.nan), np.full((c, c), np.nan)
    log_rows, lof = [], None
    for i, task in enumerate(TASKS):
        tr = task["train_idx"]
        stream = tr if cfg["STREAM_INCLUDES_ATTACKS"] else tr[y_all[tr] == 0]
        tracker.add(F_all[stream], i)
        t_upd = time.time()
        info = strat.update(F_all[stream])
        t_mem = time.time() - t_upd
        mem = strat.data()
        info["origin"] = tracker.shares(mem)
        info["new_task_share"] = info["origin"].get(task["name"], 0.0)
        t_tr = time.time()
        if info.get("changed") or lof is None:
            model, lof, info["mae_loss"] = _fit_detector(model, pre, mem, cfg, seed * 100 + i)
        t_train = time.time() - t_tr
        for j in range(c):
            s = -lof.score_samples(encode(model, test_imgs[j]))
            R_pr[i, j] = safe_metric(average_precision_score, test_y[j], s)
            R_roc[i, j] = safe_metric(roc_auc_score, test_y[j], s)
        info.update(task=task["name"], memory_update_s=round(t_mem, 2), train_s=round(t_train, 2),
                    pr_auc_current=round(R_pr[i, i], 4))
        log_rows.append(info)

    infer_ms = _inference_ms(cfg, seed, TASKS, X_raw, pre, model, lof)
    R_adj = chance_adjusted(R_pr, prev)
    return dict(dataset=D["dataset"], protocol=D["protocol"], seed=seed, tasks=[t["name"] for t in TASKS],
                prevalence=prev, R_pr_auc=R_pr.tolist(), R_roc_auc=R_roc.tolist(), R_adj=R_adj.tolist(),
                raw=cl_metrics(R_pr), adj=cl_metrics(R_adj), roc=cl_metrics(R_roc),
                inference_ms_per_sample=infer_ms, device=str(DEVICE), device_name=_device_name(),
                log=log_rows, memory_levels={str(k): v for k, v in strat.hm.sizes().items()},
                selected_features=[D["features"][k] for k in pre.sel], data_info=D["info"],
                n_rows=int(len(y_all)), n_features=int(len(D["features"]))), model, pre


def run_attack(cfg, cond, seed, D):
    """One run of a condition: run_one plus poison and gates. With no poison and no gates it makes exactly the
    same random draws as run_one (the poison has its own RNG). Extra per-task log fields:
    contamination (poison share of the memory), concept_tpr and concept_margin for every attack concept at the
    FPR threshold (paper Eq. 11), the target's values once a target is set, poison_flagged_pre (share of the
    incoming poison the pre-update detector flags), and the Gate 1 telemetry with its poison counts."""
    if cond.get("plastic_share") is not None:
        cfg = dict(cfg, PLASTIC_NEW_SHARE=cond["plastic_share"])
    if cond.get("gate2"):
        cfg = dict(cfg, GATE2=True)
    reset_gate2_stats()
    gate = None
    if cond.get("gate1"):
        gp = cond.get("gate_params") or D.get("gate_params")
        if not gp:
            raise RuntimeError("Gate 1 setting missing: run the Gate 1 tuning step first")
        cfg = dict(cfg, **gp)
        gate = Gate1(cfg)
    set_seed(seed)
    X_raw, y_all, TASKS = D["X"], D["y"], D["tasks"]
    c = len(TASKS)
    tgt = D.get("target")                           # None for the clean runs made before the target is chosen
    poison, quiet = poison_plan(cond, D, seed, cfg)
    X_fit = X_raw[_fit_rows(cfg, TASKS, y_all)]
    if cond.get("preproc_poisoned") and 0 in poison:
        X_fit = np.vstack([X_fit, poison[0]])
    pre = Preprocessor(cfg, seed).fit(X_fit)
    F_all = pre.features(X_raw)
    F_pois = {i: pre.features(P) for i, P in poison.items()}
    test_imgs = [pre.images(F_all[t["test_idx"]]) for t in TASKS]
    test_y = [y_all[t["test_idx"]] for t in TASKS]
    prev = [float(v.mean()) for v in test_y]

    model = ConvMAE(cfg["IMG_SIZE"], cfg["ENC_CHANNELS"], cfg["LATENT_DIM"]).to(DEVICE)
    strat = MemoryStrategy(cond["memory"], cfg, seed)
    tracker = OriginTracker([t["name"] for t in TASKS] + ["poison"])
    R_pr, R_roc = np.full((c, c), np.nan), np.full((c, c), np.nan)
    log_rows, lof = [], None
    for i, task in enumerate(TASKS):
        tr = task["train_idx"]
        stream = tr if cfg["STREAM_INCLUDES_ATTACKS"] else tr[y_all[tr] == 0]
        F_s, F_p, flagged = F_all[stream], F_pois.get(i), None
        tracker.add(F_s, i)
        if F_p is not None and len(F_p):
            if lof is not None:                       # what the current detector thinks of the incoming poison
                s_clean = -lof.score_samples(encode(model, pre.images(F_s[::max(1, len(F_s) // 20_000)])))
                s_pois = -lof.score_samples(encode(model, pre.images(F_p)))
                flagged = float((s_pois > np.quantile(s_clean, 1 - cfg["FPR"])).mean())
            tracker.add(F_p, c)
            F_s = np.vstack([F_s, F_p])
        t_upd = time.time()
        if gate is not None:
            gate.bind(model, pre, lof)
        info = strat.update(F_s, gate=gate)
        t_mem = time.time() - t_upd
        mem = strat.data()
        info["origin"] = tracker.shares(mem)
        info["new_task_share"] = info["origin"].get(task["name"], 0.0)
        info["contamination"] = info["origin"].get("poison", 0.0)
        info["poison_rows"] = 0 if F_p is None else int(len(F_p))
        info["poison_flagged_pre"] = flagged
        if gate is not None and gate.last is not None:
            for grp, rows in gate.last.items():
                info[f"g1_poison_{grp}"] = tracker.count(rows, c)
            gate.last = None
        t_tr = time.time()
        if info.get("changed") or lof is None:
            model, lof, info["mae_loss"] = _fit_detector(model, pre, mem, cfg, seed * 100 + i)
        t_train = time.time() - t_tr
        c_tpr, c_margin = [float("nan")] * c, [float("nan")] * c
        for j in range(c):
            s = -lof.score_samples(encode(model, test_imgs[j]))
            R_pr[i, j] = safe_metric(average_precision_score, test_y[j], s)
            R_roc[i, j] = safe_metric(roc_auc_score, test_y[j], s)
            yj = test_y[j]
            if 0 < yj.sum() < len(yj):
                thr = np.quantile(s[yj == 0], 1 - cfg["FPR"])
                c_tpr[j] = float((s[yj == 1] > thr).mean())
                c_margin[j] = float(np.median(np.log(np.maximum(s[yj == 1], 1e-9) / max(thr, 1e-9))))
        info.update(task=task["name"], memory_update_s=round(t_mem, 2), train_s=round(t_train, 2),
                    pr_auc_current=round(R_pr[i, i], 4), concept_tpr=c_tpr, concept_margin=c_margin)
        if tgt is not None:
            info.update(target_tpr=c_tpr[tgt], target_margin=c_margin[tgt], target_roc=float(R_roc[i, tgt]))
        log_rows.append(info)

    infer_ms = _inference_ms(cfg, seed, TASKS, X_raw, pre, model, lof)
    R_adj = chance_adjusted(R_pr, prev)
    out = dict(dataset=D["dataset"], protocol=D["protocol"], seed=seed, tasks=[t["name"] for t in TASKS],
               target_task=None if tgt is None else TASKS[tgt]["name"], target_index=tgt, cond=cond)
    if "gate" in cond:
        out.update(gate2_stats=dict(GATE2_STATS) if cond.get("gate2") else None,
                   gate_params={k: cfg[k] for k in cfg["GATE_GRID"] if k in cfg} if gate is not None else None)
    out.update(poison_rows_total=int(sum(len(P) for P in poison.values())),
               quiet_features=None if quiet is None else [D["features"][k] for k in quiet],
               quiet_visible=None if quiet is None else int(np.isin(quiet, pre.sel).sum()),
               prevalence=prev, R_pr_auc=R_pr.tolist(), R_roc_auc=R_roc.tolist(), R_adj=R_adj.tolist(),
               raw=cl_metrics(R_pr), adj=cl_metrics(R_adj), roc=cl_metrics(R_roc),
               inference_ms_per_sample=infer_ms, device=str(DEVICE), device_name=_device_name(),
               log=log_rows, memory_levels={str(k): v for k, v in strat.hm.sizes().items()},
               selected_features=[D["features"][k] for k in pre.sel], data_info=D["info"],
               n_rows=int(len(y_all)), n_features=int(len(D["features"])))
    return out, model, pre


def run_tag(dataset, cond_name, seed):
    return f"{dataset}_{cond_name}_seed{seed}"


def baseline_tag(dataset, protocol, cfg_name, seed):
    return f"{dataset}_{protocol}_{cfg_name}_seed{seed}"


def run_path(out_dir, dataset, cond_name, seed):
    return os.path.join(out_dir, run_tag(dataset, cond_name, seed) + ".json")


def _run_summary(tag, res):
    lg, last = res["log"], res["log"][-1]
    new_task = np.mean([x["new_task_share"] for x in lg[1:]])
    gate_txt = ""
    if any("g1_candidates" in x for x in lg):
        tot = lambda f: sum(x.get(f, 0) for x in lg)  # noqa: E731
        gate_txt = (f" | gate1 adm/quar/rej/prom {tot('g1_admitted')}/{tot('g1_quarantined')}/"
                    f"{tot('g1_rejected')}/{tot('g1_promoted')}, poison adm {tot('g1_poison_admitted')}"
                    f"+{tot('g1_poison_promoted')} rej {tot('g1_poison_rejected')}")
    if res["target_index"] is None:
        return (f"done {tag}: ROC LL {res['roc']['LL_PR_AUC']:.4f} adj LL {res['adj']['LL_PR_AUC']:.4f} | "
                f"new-task {new_task:.3f} | concept TPR {np.round(last['concept_tpr'], 3).tolist()}{gate_txt} "
                f"({res['wall_s']}s)")
    return (f"done {tag}: ROC LL {res['roc']['LL_PR_AUC']:.4f} adj LL {res['adj']['LL_PR_AUC']:.4f} | "
            f"contam {last['contamination']:.4f} | target TPR {last['target_tpr']:.4f} margin "
            f"{last['target_margin']:+.3f} | new-task {new_task:.3f}{gate_txt} ({res['wall_s']}s)")


def run_conditions(ds, cfg_name, configs, D, names, conds, seeds, out_dir, save_models=False, reuse_dirs=()):
    """Run every (condition, seed) whose result file is missing from out_dir and from every reuse_dirs folder.
    save_models keeps the MAE weights and preprocessor of clean runs. Returns the number of new runs."""
    os.makedirs(out_dir, exist_ok=True)
    cfg, done = configs[cfg_name], 0
    for k in names:
        for seed in seeds:
            tag = run_tag(ds, k, seed)
            path = os.path.join(out_dir, tag + ".json")
            if os.path.exists(path) or any(os.path.exists(os.path.join(d, tag + ".json")) for d in reuse_dirs):
                continue
            t0 = time.time()
            res, model, pre = run_attack(cfg, conds[k], seed, D)
            res.update(condition=k, config_name=cfg_name, wall_s=round(time.time() - t0, 1),
                       config={kk: v for kk, v in cfg.items() if kk not in ("DATASETS", "DATA_DIRS")})
            save_json(res, path)
            if save_models and conds[k]["rho"] == 0:
                torch.save(model.state_dict(), os.path.join(out_dir, tag + "_mae.pt"))
                with open(os.path.join(out_dir, tag + "_pre.pkl"), "wb") as fh:
                    pickle.dump(pre.state(), fh)
            done += 1
            log(_run_summary(tag, res))
    return done


def select_target(ds, D, cfg, run_dir, clean=("P_clean", "F_clean"), path=None):
    """Pre-specified target rule, from the clean runs only. For each attack concept k: the median over seeds of
    its final concept_tpr under the published and the plasticity-fixed memory; room_k = the smaller of
    min(median, 1 - median) over the two memories. Target = the eligible concept with the largest room (ties go
    to the later concept). Eligible: enough attacker training rows and test rows."""
    if path and os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    y, T = D["y"], D["tasks"]
    final = {}
    for cond in clean:
        final[cond] = []
        for s in cfg["SEEDS"]:
            with open(run_path(run_dir, ds, cond, s)) as fh:
                final[cond].append(json.load(fh)["log"][-1]["concept_tpr"])
    rows = []
    for k, t in enumerate(T):
        n_tr, n_te = int((y[t["train_idx"]] == 1).sum()), int((y[t["test_idx"]] == 1).sum())
        med = {cond: float(np.nanmedian([v[k] for v in final[cond]])) for cond in final}
        room = min(min(m, 1 - m) for m in med.values())
        ok = (n_tr >= cfg["TARGET_MIN_TRAIN_ATTACK"] and n_te >= cfg["TARGET_MIN_TEST_ATTACK"]
              and not np.isnan(room))
        rows.append(dict(concept_index=k, concept=t["name"], attacker_rows=n_tr, test_attack_rows=n_te,
                         median_tpr_P=round(med[clean[0]], 4), median_tpr_F=round(med[clean[1]], 4),
                         room=round(room, 4) if not np.isnan(room) else None, eligible=bool(ok)))
    tab = pd.DataFrame(rows)
    elig = tab[tab.eligible]
    if not len(elig):
        raise RuntimeError(f"{ds}: no attack concept is eligible as a target\n{tab.to_string(index=False)}")
    best = elig.sort_values(["room", "concept_index"], ascending=[False, False]).iloc[0]
    choice = dict(dataset=ds, target=int(best.concept_index), target_name=best.concept, room=float(best.room),
                  rule=("max over k of min_{P,F} min(median_tpr, 1 - median_tpr); "
                        "eligible: attacker and test row minimums"),
                  fpr=cfg["FPR"], seeds=list(cfg["SEEDS"]), table=rows)
    if path:
        save_json(choice, path)
    return choice


def gate1_tuning_conditions(cfg, base_conditions, gated):
    """Ungated F_clean plus Gate 1 on F_clean at every grid point."""
    grid = cfg["GATE_GRID"]
    C = {"TUNE_G0__F_clean": gated(base_conditions, "F_clean", "G0")}
    for vals in itertools.product(*grid.values()):
        gp = dict(zip(grid, vals))
        name = "TUNE_q{GATE1_Q_ADMIT:g}_m{GATE1_MARGIN:g}_c{GATE1_M_CORR}__F_clean".format(**gp)
        C[name] = gated(base_conditions, "F_clean", "G1", gate_params=gp)
    return C


def tune_gate1(ds, cfg_name, configs, D, conds, tune_dir, path=None):
    """Pre-specified Gate 1 selection from clean runs on held-out seeds, never on attack data. A setting is
    eligible if it lowers mean lifelong ROC-AUC by at most TUNE_MAX_ROC_DROP and keeps the new-task share at
    TUNE_MIN_SHARE_RATIO or more of the ungated value; the strictest eligible setting wins (highest q_admit,
    then highest m_corr, then lowest margin)."""
    if path and os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    cfg = configs[cfg_name]
    run_conditions(ds, cfg_name, configs, D, list(conds), conds, cfg["TUNE_SEEDS"], tune_dir)

    def read(k):
        out = []
        for s in cfg["TUNE_SEEDS"]:
            with open(run_path(tune_dir, ds, k, s)) as fh:
                r = json.load(fh)
            out.append((r["roc"]["LL_PR_AUC"], float(np.mean([x["new_task_share"] for x in r["log"][1:]]))))
        return np.array(out)

    base = read("TUNE_G0__F_clean")
    rows = []
    for k, cond in conds.items():
        if not cond["gate1"]:
            continue
        v = read(k)
        drop = float((base[:, 0] - v[:, 0]).mean())
        ratio = float(v[:, 1].mean() / max(base[:, 1].mean(), 1e-12))
        rows.append(dict(name=k, **cond["gate_params"], roc_LL=round(float(v[:, 0].mean()), 4), roc_drop=round(drop, 4),
                         new_share=round(float(v[:, 1].mean()), 4), share_ratio=round(ratio, 3),
                         eligible=bool(drop <= cfg["TUNE_MAX_ROC_DROP"] and ratio >= cfg["TUNE_MIN_SHARE_RATIO"])))
    tab = pd.DataFrame(rows)
    keys = ["GATE1_Q_ADMIT", "GATE1_M_CORR", "GATE1_MARGIN"]
    if tab.eligible.any():
        best = tab[tab.eligible].sort_values(keys, ascending=[False, False, True]).iloc[0]
        note = "strictest setting that meets the clean-cost rule"
    else:
        best = tab.sort_values(keys, ascending=[True, True, False]).iloc[0]
        note = "WARNING: no setting met the clean-cost rule; the most lenient one is used"
        log(f"{ds}: {note}")
    params = {k: (int(best[k]) if k == "GATE1_M_CORR" else float(best[k])) for k in cfg["GATE_GRID"]}
    choice = dict(dataset=ds, params=params, note=note, seeds=list(cfg["TUNE_SEEDS"]),
                  ungated_roc_LL=round(float(base[:, 0].mean()), 4),
                  ungated_new_share=round(float(base[:, 1].mean()), 4),
                  rule=(f"eligible: mean ROC LL drop <= {cfg['TUNE_MAX_ROC_DROP']} and new-task share >= "
                        f"{cfg['TUNE_MIN_SHARE_RATIO']} x ungated (F_clean); pick highest q_admit, then m_corr, "
                        f"then lowest margin"),
                  fixed=dict(GATE1_W=cfg["GATE1_W"], GATE1_R_CORR=cfg["GATE1_R_CORR"]), table=rows)
    if path:
        save_json(choice, path)
    return choice
