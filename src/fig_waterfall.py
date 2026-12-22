"""Summary figure: ablations of SE-BioPath (full model -> successive removals).
Numbers are the mean C over the 12 cohorts (nested CV, OS, outer-fold seed 2024) and the paired
differences with 95% hierarchical-bootstrap intervals (review2_primary.csv, review_*.csv).
Output: ../results/report/fig_waterfall.pdf / .png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("../results/report")
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
GAIN, BASE, FINAL, REF = "#2a6fdb", "#9db8e8", "#16408f", "#8c8c8c"

import pandas as pd
M = pd.read_csv("../results/report/results_master.csv")
g = lambda k, c="": M[(M["key"] == k) & (M["cohort"].fillna("") == c)].iloc[0]
C = lambda m: g(f"C.os.{m}", "Mean")["value"]
ci = lambda k: f"[{g(k)['lo95']:.3f}; {g(k)['hi95']:.3f}]".replace("-", "\u2212")
steps = [  # label, value or delta, kind, interval text (ablations of the full model), all from results_master.csv
    ("Reference network\n(32 studies, 33 types,\n4 modalities)", C("final"), "final", ""),
    ("w/o pathology\nreport", -g("D.H2")["value"], "loss", "report: 95% CI " + ci("D.H2")),
    ("trained on the\n12 cohorts only", -g("D.H5")["value"], "loss", "20 aux. studies: " + ci("D.H5")),
    ("one model\nper cohort", -g("D.H3")["value"], "loss", "joint training: " + ci("D.H3")),
    ("per cohort,\nno report", C("percohort"), "base", ""),
]
LOSS = "#9db8e8"
fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.set_title("Training data and report: successive removals", fontsize=8.5, color=INK, loc="left")
level = 0.0
for i, (lab, v, kind, txt) in enumerate(steps):
    if kind == "final":
        lo, hi, col = 0.62, v, FINAL; level = v
    elif kind == "base":
        lo, hi, col = 0.62, v, REF
    else:
        lo, hi, col = level + v, level, LOSS; level += v
    ax.bar(i, hi - lo, bottom=lo, width=0.62, color=col, edgecolor="white", linewidth=1.5, zorder=3)
    if kind in ("base", "final"):
        ax.text(i, hi + 0.0015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color=INK, fontweight="bold")
    else:
        ax.text(i, lo - 0.0010, f"+{-v:.3f}", ha="center", va="top", fontsize=8.5, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=6)
        ax.text(i, lo - 0.0068, txt, ha="center", va="top", fontsize=6.3, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
    if i < len(steps) - 1:
        ax.plot([i + 0.31, i + 0.69], [level, level], color=MUTED, lw=0.8, ls=":", zorder=2)
# reference lines: per-cohort elastic-net Cox and pooled ridge Cox with the inputs of the final model
for y, lab in [(C("coxnet"), f"per-cohort CoxNet {C('coxnet'):.3f}"), (C("ridge"), f"pooled ridge Cox, four modalities {C('ridge'):.3f}")]:
    ax.plot([0.55, 4.33], [y, y], color=REF, lw=1.0, ls="--", zorder=1)
    ax.text(3.45 if y < C("ridge") - 0.005 else 2.2, y + 0.0006, lab, fontsize=6.6, color=MUTED, va="bottom", ha="left", linespacing=0.95)
ax.annotate("", xy=(4.42, C("final")), xytext=(4.42, C("ridge")), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
ax.plot([0.31, 4.42], [C("final"), C("final")], color=FINAL, lw=0.6, ls=":", zorder=1)
ax.text(4.48, C("ridge") - 0.0045, f"published network $-$ ridge,\nsame inputs:\n{g('D.H4')['value']:+.3f} " + ci("D.H4"), fontsize=6.3,
        color=INK, va="center", ha="left")
ax.text(4.48, C("final") + 0.0055, f"published network $-$ ridge,\ninner-selected inputs:\n{g('S.2024.Final vs pooled ridge without alterations')['value']:+.3f} " + ci("S.2024.Final vs pooled ridge without alterations"), fontsize=6.3, color=INK, va="center", ha="left")
ax.set_xlim(-0.5, 5.25)
ax.set_xticks(range(len(steps))); ax.set_xticklabels([s[0] for s in steps], fontsize=7.5, color=INK)
ax.set_ylim(0.62, 0.71); ax.set_ylabel("mean C-index, 12 cohorts (OS)", fontsize=8, color=INK)
ax.tick_params(axis="y", labelsize=7, colors=MUTED); ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
fig.tight_layout()
fig.savefig(OUT / "fig_waterfall.pdf"); fig.savefig(OUT / "fig_waterfall.png", dpi=220)
