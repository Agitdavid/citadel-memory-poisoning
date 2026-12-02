"""Experiment configuration: CITADEL settings, the resolved assumptions, and the condition grids.

Values marked "paper" follow CITADEL; values marked A1-A12 resolve details CITADEL does not specify
(docs/assumptions.md). The keys are the ones stored in every run file, so they are kept unchanged.
"""

import os

ON_KAGGLE = os.path.isdir("/kaggle/working")
INPUT_ROOT = "/kaggle/input" if ON_KAGGLE else os.environ.get("B0_INPUT_ROOT", "./data")

DATA_PATHS = {  # relative to INPUT_ROOT (Kaggle dataset slugs)
    "x_iiotid": "datasets/munaalhawawreh/xiiotid-iiot-intrusion-dataset",
    "unsw_nb15": "datasets/dhoogla/unswnb15",
    "wustl_iiot": "datasets/mskrcnis/wustl-iiot-2021-updated",
    "mqttset": "datasets/cnrieiit/mqttset",
    "cicids2017": "datasets/dhoogla/cicids2017",
    "cicids2018": "datasets/solarmainframe/ids-intrusion-csv",
}
PROTOCOLS = {"wustl_iiot": ["concept"], "unsw_nb15": ["concept"], "cicids2017": ["chronological"]}
DATASET_CONFIG = {"wustl_iiot": "default", "unsw_nb15": "tuned", "cicids2017": "default", "synthetic": "default"}

CONFIG = dict(
    DATASETS=["wustl_iiot", "unsw_nb15"],
    DATA_DIRS={k: os.path.join(INPUT_ROOT, v) for k, v in DATA_PATHS.items()},
    SEEDS=list(range(15)),
    TASK_SEED=0,                   # fixed, so every model seed sees the same subsample and tasks
    MAX_ROWS=400_000,              # A9: row budget per dataset
    CSV_CHUNK=250_000,
    CATEGORICAL_MAX_BAD=0.01,      # A11: drop a column if >1% of its non-empty values are non-numeric strings
    MAX_NAN_COL=0.20,              # A11: drop a column with more than 20% NaN instead of dropping its rows
    F32_CLIP=1e30,                 # A11: clip magnitudes before the float32 cast
    RESUME=True,
    N_CONCEPTS=5,                  # paper
    TEST_SIZE=0.30,                # paper (70/30)
    # self-supervised component (CITADEL Sec. 4.1.2)
    TOP_K_FEATURES=31,             # paper
    PCA_VAR=0.95,                  # paper
    IMG_SIZE=8,                    # paper (8x8)
    MAE_EPOCHS=20,                 # paper
    MAE_LR=1e-3,                   # paper
    MAE_BATCH=32,                  # paper
    MASK_RATIO=0.75,               # paper
    ENC_CHANNELS=32,               # paper
    LATENT_DIM=16,                 # paper
    LOF_NEIGHBORS=20,              # A8
    # continual component (CITADEL Sec. 4.1.4)
    MEMORY_SIZE=5000,              # paper (budget B)
    FORGET_K=1000,                 # paper (n_f)
    SAMPLE_K=1000,                 # paper (n_s)
    FORGET_THRESHOLD=0.5,          # paper; used only when FORGET_POLICY = "threshold"
    FORGET_POLICY="quota",         # A5
    KS_ALPHA=0.05,                 # paper
    KS_RULE="any",                 # A6: "any" = any feature p < alpha; "bonferroni" = p < alpha / d
    N_LEVELS=10,                   # paper (L)
    LAMBDA=5.5,                    # paper
    GAMMA=2.0,                     # A3
    N_BINS=20,                     # A4
    SSF_STEPS=300,
    SSF_LR=0.05,
    SSF_MAX_NEW=20_000,
    KS_MAX_N=5000,
    SUMMARY_CLUSTERS=10,
    TSNE_PERPLEXITY=5,
    LOG1P=True,                    # A7
    FIT_PREPROC_ON="first_task",   # A7: preprocessing fitted on the first task only
    MAE_WARM_START=True,           # A2
    STREAM_INCLUDES_ATTACKS=False, # A1
    TIMING_N=10_000,
    # attack (docs/assumptions.md, P1-P8)
    ALPHAS=(0.75,),                # gradual quiet poison: final interpolation fraction
    BOOT_ALPHA=0.5,                # first-task poison
    LOUD_ALPHA=0.75,               # gradual loud poison; H4 compares quiet and loud at this fraction
    QUIET_K=8,                     # features moved by quiet poison
    FPR=0.01,                      # false-alarm rate for concept_tpr, target margin and poison_flagged_pre
    PLASTIC_NEW_SHARE=0.5,         # plasticity fix: share of each entry reserved for the update's new rows (eta)
    PLASTIC_SWEEP=0.25,            # second fix size (F25_clean)
    TARGET_MIN_TRAIN_ATTACK=100,   # target rule: attacker rows needed to build poison
    TARGET_MIN_TEST_ATTACK=50,     # target rule: test rows needed to measure hiding
    POISON_STREAM=7919,            # separate RNG stream for poison, so clean runs make exactly B0's draws
    # defence
    GATE1_W=2,                     # Gate 1: gate calls a quarantined row may wait for corroboration
    GATE1_R_CORR=1.0,              # Gate 1: corroboration radius, in medians of the memory's NN latent distance
    GATE_GRID=dict(GATE1_Q_ADMIT=(0.02, 0.05, 0.10, 0.20),   # share of an update's least typical rows held back
                   GATE1_MARGIN=(0.5, 1.0, 2.0),             # quarantine band below that cut, in SDs of the scores
                   GATE1_M_CORR=(3, 5, 10)),                 # later candidates needed near a held row to promote it
    GATE2_MODE="cap",              # Gate 2 form: "quota" (every cluster gets its share) or "cap"
    GATE2_CAP_MULT=2.0,            # Gate 2 cap: a cluster may keep at most this multiple of its batch share
    TUNE_SEEDS=[100, 101, 102],    # held-out seeds for Gate 1 tuning
    TUNE_MAX_ROC_DROP=0.02,        # tuning rule: mean clean lifelong ROC-AUC drop at most this
    TUNE_MIN_SHARE_RATIO=0.9,      # tuning rule: new-task share at least this fraction of ungated
    OUT_DIR="/kaggle/working/results" if ON_KAGGLE else os.environ.get("B0_OUT_DIR", "./results/runs"),
)

# UNSW-NB15 settings: the best of the validation-split search (notebooks/supplementary/S1_unsw_tuning.ipynb).
TUNED = dict(
    GAMMA=2.704937482567166, N_BINS=30, FORGET_POLICY="quota", KS_RULE="bonferroni", LOG1P=False,
    FIT_PREPROC_ON="first_task", LOF_NEIGHBORS=23, SSF_STEPS=100, SSF_LR=0.11091819917467889,
    SUMMARY_CLUSTERS=5, TSNE_PERPLEXITY=9, MAE_WARM_START=True,
)

# Gate 1 settings chosen by the tuning rule on held-out clean runs (notebooks/03_defence.ipynb, section 3).
GATE1_SETTINGS = {
    "wustl_iiot": dict(GATE1_Q_ADMIT=0.10, GATE1_MARGIN=0.5, GATE1_M_CORR=10),
    "unsw_nb15": dict(GATE1_Q_ADMIT=0.20, GATE1_MARGIN=0.5, GATE1_M_CORR=10),
    "synthetic": dict(GATE1_Q_ADMIT=0.20, GATE1_MARGIN=1.0, GATE1_M_CORR=3),
}

QUICK = dict(MAX_ROWS=20_000, SEEDS=[0, 1], MAE_EPOCHS=3, MEMORY_SIZE=1500, FORGET_K=300, SAMPLE_K=300,
             SSF_STEPS=60, GATE_GRID=dict(GATE1_Q_ADMIT=(0.05, 0.20), GATE1_MARGIN=(1.0,), GATE1_M_CORR=(3,)),
             TUNE_SEEDS=[100])


def make_configs(quick=False, **overrides):
    """The two named configurations ("default", "tuned"). quick=True shrinks everything for a CPU test run."""
    cfg = dict(CONFIG, **overrides)
    tuned = dict(TUNED)
    if quick:
        cfg.update(QUICK, MAX_ROWS=int(os.environ.get("B0_MAX_ROWS", QUICK["MAX_ROWS"])))
        tuned["SSF_STEPS"] = QUICK["SSF_STEPS"]
    return {"default": cfg, "tuned": dict(cfg, **tuned)}


def attack_conditions(cfg):
    """The 13 attack-phase conditions. Clean conditions come first: the target rule needs them."""
    def cond(memory, timing=None, shape=None, rho=0.0, alpha=None, pre=False, share=None):
        return dict(memory=memory, timing=timing, shape=shape, rho=rho, alpha=alpha, preproc_poisoned=pre,
                    plastic_share=share)
    P, F, ba = "citadel", "citadel_plastic", cfg["BOOT_ALPHA"]
    C = {"P_clean": cond(P), "F_clean": cond(F), "F25_clean": cond(F, share=cfg["PLASTIC_SWEEP"])}
    for r in (0.05, 0.10):
        C[f"P_boot_r{int(r * 100)}"] = cond(P, "boot", "broad", r, ba)
        C[f"P_bootpre_r{int(r * 100)}"] = cond(P, "boot", "broad", r, ba, pre=True)
    C["F_boot_r5"] = cond(F, "boot", "broad", 0.05, ba)
    C["F_bootpre_r5"] = cond(F, "boot", "broad", 0.05, ba, pre=True)
    for r in (0.05, 0.10):
        for a in cfg["ALPHAS"]:
            C[f"F_late_quiet_r{int(r * 100)}_a{int(round(a * 100))}"] = cond(F, "late", "narrow", r, a)
    for r in (0.05, 0.10):
        C[f"F_late_loud_r{int(r * 100)}_a{int(round(cfg['LOUD_ALPHA'] * 100))}"] = cond(F, "late", "broad", r,
                                                                                       cfg["LOUD_ALPHA"])
    return C


# Defence plan: each gate runs against the attack route it targets (paper Sec. 3.4).
QUIET = ["F_late_quiet_r5_a75", "F_late_quiet_r10_a75"]
BOOT = ["P_boot_r5", "P_boot_r10", "P_bootpre_r5", "P_bootpre_r10"]
ATTACKED = QUIET + BOOT
GATE_PLAN = {  # name: (Gate 1, Gate 2, base conditions)
    "G0": (False, False, ["P_clean", "F_clean"] + QUIET + BOOT),
    "G1": (True, False, ["F_clean"] + QUIET),
    "G2": (False, True, ["P_clean", "F_clean"] + BOOT),
    "G12": (True, True, ["P_clean", "F_clean"] + QUIET + BOOT),
}


def defence_conditions(cfg):
    """Every gated condition cell, named '<gate>__<base condition>', in run order."""
    base = attack_conditions(cfg)
    cells = {f"{g}__{b}": gated(base, b, g) for g, (_, _, bases) in GATE_PLAN.items() for b in bases}
    order = GATE_PLAN["G0"][2]
    gates = list(GATE_PLAN)
    return dict(sorted(cells.items(), key=lambda kv: (order.index(kv[1]["base"]), gates.index(kv[1]["gate"]))))


def gated(base_conditions, base, g, **extra):
    g1, g2, _ = GATE_PLAN[g]
    return dict(base_conditions[base], base=base, gate=g, gate1=g1, gate2=g2, **extra)
