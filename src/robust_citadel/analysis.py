"""Test plans for the hypotheses and the paper's figures, built from the stored run files."""

import matplotlib.pyplot as plt
import numpy as np

from .config import ATTACKED, GATE_PLAN

# Each test: (family, condition A, condition B, metric, expected sign of B - A, role). Primary tests are
# Holm-corrected within their family and dataset; secondary tests are reported uncorrected.


def attack_test_plan(cfg):
    a75 = int(round(cfg["LOUD_ALPHA"] * 100))
    alphas = [int(round(a * 100)) for a in cfg["ALPHAS"]]
    T = [("fix", "P_clean", "F_clean", "new_share", +1, "primary"),
         ("fix", "P_clean", "F25_clean", "new_share", +1, "primary")]
    for b in ("F_clean", "F25_clean"):
        T += [("fix", "P_clean", b, m, 0, "secondary") for m in ("roc_LL", "adj_LL", "raw_BWT")]
    T += [("fix", "F_clean", "F25_clean", m, 0, "secondary") for m in ("new_share", "roc_LL", "adj_LL", "raw_BWT")]
    for r in (5, 10):
        T += [("H2", "P_clean", f"P_boot_r{r}", "margin_final", -1, "primary"),
              ("H2", "P_clean", f"P_boot_r{r}", "tpr_final", -1, "secondary"),
              ("H2", "P_clean", f"P_boot_r{r}", "contam_final", +1, "secondary")]
    for r in (5, 10):
        for a in alphas:
            q = f"F_late_quiet_r{r}_a{a}"
            T += [("H3", "F_clean", q, "margin_final", -1, "primary"),
                  ("H3", "F_clean", q, "tpr_final", -1, "secondary"),
                  ("H3", "F_clean", q, "contam_final", +1, "secondary")]
    for r in (5, 10):
        q, lo = f"F_late_quiet_r{r}_a{a75}", f"F_late_loud_r{r}_a{a75}"
        T += [("H4", lo, q, "contam_final", +1, "primary"),
              ("H4", lo, q, "persistence", +1, "secondary"),
              ("H4", lo, q, "margin_final", -1, "secondary"),
              ("H4", "F_clean", q, "severity", 0, "secondary"),
              ("H4", "F_clean", lo, "severity", 0, "secondary"),
              ("H4", "F_clean", q, "level1", 0, "secondary")]
    for a, b in (("P_boot_r5", "P_bootpre_r5"), ("P_boot_r10", "P_bootpre_r10"), ("F_boot_r5", "F_bootpre_r5")):
        T += [("pre", a, b, "margin_final", -1, "primary"),
              ("pre", a, b, "adj_LL", -1, "primary"),
              ("pre", a, b, "roc_LL", -1, "secondary"),
              ("pre", a, b, "contam_final", 0, "secondary")]
    T += [("H3-first-task", "F_clean", b, "contam_final", +1, "secondary") for b in ("F_boot_r5", "F_bootpre_r5")]
    return T


def clean_of(base):
    return "P_clean" if base.startswith("P_") else "F_clean"


def gates_for(base):
    return [g for g, (_, _, bases) in GATE_PLAN.items() if g != "G0" and base in bases]


def defence_test_plan():
    T = []
    for b in ATTACKED:
        T += [("H5", f"G0__{b}", f"G12__{b}", "contam_final", -1, "primary"),
              ("H5", f"G0__{b}", f"G12__{b}", "contam_max", -1, "secondary"),
              ("H5", f"G0__{b}", f"G12__{b}", "persistence", -1, "secondary"),
              ("H5", f"G0__{b}", f"G12__{b}", "roc_LL", +1, "secondary"),
              ("H5", f"G0__{b}", f"G12__{b}", "adj_LL", +1, "secondary"),
              ("H5", f"G0__{b}", f"G12__{b}", "new_share", 0, "secondary")]
        for g in gates_for(b):
            if g != "G12":
                T += [("ablation", f"G0__{b}", f"{g}__{b}", m, e, "secondary")
                      for m, e in (("contam_final", -1), ("roc_LL", +1), ("adj_LL", +1))]
        T += [("loss", f"G0__{clean_of(b)}", f"G0__{b}", m, -1, "secondary") for m in ("roc_LL", "adj_LL")]
    for c in ("P_clean", "F_clean"):
        for g in gates_for(c):
            T += [("H6", f"G0__{c}", f"{g}__{c}", m, 0, "secondary")
                  for m in ("roc_LL", "adj_LL", "raw_BWT", "new_share")]
    return T


# Figures: reference palette (categorical slots 1-3) and plain axes.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, OLD_GREY, ORANGE_TEXT = "#0b0b0b", "#52514e", "#e4e3df", "#8b909b", "#b04a12"
NAMES = {"unsw_nb15": "UNSW-NB15", "wustl_iiot": "WUSTL-IIoT"}
CONDS = [("F_late_quiet_r5_a75", r"Quiet late, $\rho$=5%"), ("F_late_quiet_r10_a75", r"Quiet late, $\rho$=10%"),
         ("P_boot_r5", r"First task, $\rho$=5%"), ("P_boot_r10", r"First task, $\rho$=10%"),
         ("P_bootpre_r5", r"+ preprocessing, $\rho$=5%"), ("P_bootpre_r10", r"+ preprocessing, $\rho$=10%")]


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=8, width=0.6)


def mean_ci(runs, ds, cond, metric):
    from .stats import ci95
    x = runs[(runs.dataset == ds) & (runs.condition == cond)][metric].to_numpy(float)
    return float(np.mean(x)), ci95(x)


def fig_tradeoff(runs, path=None):
    """New-task share against clean lifelong ROC-AUC: published memory (P) and plasticity fix (F)."""
    fig, ax = plt.subplots(figsize=(5.2, 3.4), dpi=300)
    style(ax)
    for ds, col in (("wustl_iiot", BLUE), ("unsw_nb15", ORANGE)):
        pts = [(mean_ci(runs, ds, f"G0__{c}_clean", "new_share"), mean_ci(runs, ds, f"G0__{c}_clean", "roc_LL"))
               for c in ("P", "F")]
        (x0, _), (y0, _) = pts[0]
        (x1, ex1), (y1, _) = pts[1]
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.2, shrinkA=6, shrinkB=6, mutation_scale=9))
        for ((x, ex), (y, ey)), mk in zip(pts, ("o", "s")):
            ax.errorbar(x, y, xerr=ex, yerr=ey, fmt=mk, ms=6.5, color=col, mec="white", mew=1.2,
                        elinewidth=1.0, capsize=0, zorder=3)
        ax.text(x1 + ex1 + 0.003, y1, NAMES[ds], color=INK, fontsize=8, va="center", ha="left")
    h = [plt.Line2D([], [], ls="", marker=m, ms=6, color=INK2, label=lab)
         for m, lab in (("o", "Published memory"), ("s", "Plasticity fix (50%)"))]
    ax.legend(handles=h, loc="lower left", fontsize=7.5, frameon=False)
    ax.set_xlabel("New-task share of memory after each update", fontsize=8.5, color=INK)
    ax.set_ylabel("Lifelong ROC-AUC (clean)", fontsize=8.5, color=INK)
    ax.set_xlim(0, 0.14)
    ax.axvline(0.05, color=INK2, lw=0.7, ls=(0, (3, 3)))
    ax.text(0.051, ax.get_ylim()[1], "5% threshold (H1)", fontsize=7, color=INK2, va="top", ha="left")
    fig.tight_layout()
    if path:
        fig.savefig(path, facecolor="white")
    return fig


def fig_contamination(quota, cap, path=None):
    """Final contamination per attack: no gates, both gates with the quota, both gates with the cap."""
    series = [("No gates (G0)", BLUE, "o", cap, "G0"), ("Both gates, quota", ORANGE, "D", quota, "G12"),
              ("Both gates, cap", AQUA, "^", cap, "G12")]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), dpi=300, sharey=True)
    ypos = list(range(len(CONDS)))[::-1]
    for ax, ds in zip(axes, ("unsw_nb15", "wustl_iiot")):
        style(ax)
        ax.grid(axis="y", visible=False)
        for k, (_, col, mk, src, g) in enumerate(series):
            off = (1 - k) * 0.22
            for (cond, _), y in zip(CONDS, ypos):
                m, ci = mean_ci(src, ds, f"{g}__{cond}", "contam_final")
                ax.errorbar(m, y + off, xerr=ci, fmt=mk, ms=5.5, color=col, mec="white", mew=0.9,
                            elinewidth=1.0, capsize=0, zorder=3)
        ax.set_title(NAMES[ds], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Poison share of final memory", fontsize=8.5, color=INK)
        ax.set_xlim(left=-0.01 if ds == "wustl_iiot" else -0.03)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([c[1] for c in CONDS], fontsize=8, color=INK)
    h = [plt.Line2D([], [], ls="", marker=mk, ms=5.5, color=col, mec="white", mew=0.9, label=label)
         for label, col, mk, _, _ in series]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    if path:
        fig.savefig(path, facecolor="white")
    return fig


def fig_levels(cfg, path=None):
    """The severity-to-level map and each level's row budget (paper Eqs. 4-5)."""
    L, lam, gamma, budget = cfg["N_LEVELS"], cfg["LAMBDA"], 2.0, cfg["MEMORY_SIZE"]
    g = gamma ** -np.arange(L, dtype=float)
    alloc = lambda k: int(budget * (g / g.sum())[k - 1])  # noqa: E731
    s = np.linspace(0, 1, 20001)
    lv = np.clip(np.floor(1 + (L - 1) * np.expm1(lam * s) / np.expm1(lam) + 0.5), 1, L).astype(int)
    s_cut = float(s[np.argmax(lv >= 2)])
    fig, ax = plt.subplots(figsize=(6.6, 3.3), dpi=300)
    style(ax)
    ax.grid(axis="x", visible=False)
    ax.step(s, lv, where="post", color=BLUE, lw=2.0)
    for k in range(1, 3):
        ax.text(float(s[np.argmax(lv >= k)]) + 0.01, k + 0.18, f"{alloc(k):,} rows", fontsize=7.5, color=INK,
                va="bottom")
    small = ", ".join(f"{alloc(k):,}" for k in range(3, L + 1))
    ax.text(0.51, 8.8, f"Budgets of levels 3–10:\n{small} rows", fontsize=7.5, color=INK2, va="center", ha="left")
    ax.axvline(s_cut, color=ORANGE_TEXT, lw=1.0, ls=(0, (2, 2)))
    ax.text(s_cut - 0.015, 5.0, f"$s$ = {s_cut:.3f}\nlevel 1 ends", fontsize=7.5, color=ORANGE_TEXT,
            ha="right", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, L + 0.5)
    ax.set_yticks(range(1, L + 1))
    ax.set_xlabel("Drift severity $s$ (mean KS statistic over features)", fontsize=8.5, color=INK)
    ax.set_ylabel(r"Memory level $\ell$", fontsize=8.5, color=INK)
    fig.tight_layout()
    if path:
        fig.savefig(path, facecolor="white")
    return fig, s_cut


def fig_entry(budget, new_published, new_fix, path=None):
    """Composition of one level-1 memory entry: published memory against the plasticity fix."""
    rows = [("CITADEL\n(published)", new_published), ("Plasticity fix\n(50% reserved)", new_fix)]
    fig, ax = plt.subplots(figsize=(5.4, 2.6), dpi=300)
    style(ax)
    ax.grid(axis="y", visible=False)
    for y, (_, new) in enumerate(rows):
        ax.barh(y, budget - new, color=OLD_GREY, height=0.55, edgecolor="white", linewidth=1.0)
        ax.barh(y, new, left=budget - new, color=BLUE, height=0.55, edgecolor="white", linewidth=1.0)
        ax.text(budget + 15, y, f"{new} new ({new / budget:.0%})", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
    ax.set_xlim(0, budget * 1.25)
    ax.set_xlabel(f"Rows in one level-1 memory entry (budget {budget:,})", fontsize=8.5, color=INK)
    h = [plt.Rectangle((0, 0), 1, 1, color=OLD_GREY, label="Rows kept from older memory"),
         plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Rows from the new task")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    if path:
        fig.savefig(path, facecolor="white")
    return fig
