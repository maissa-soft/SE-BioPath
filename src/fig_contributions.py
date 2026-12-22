"""Central figure: contributions of training data, modalities and architecture (overall survival, 12 cohorts).
Reads ONLY ../results/report/results_master.csv (built by results_registry.py).
Each row: Delta C = configuration with the element - configuration without it (architecture rows:
SE-BioPath - pooled comparator with the same inputs and patients), outer-fold seed 2024, 95% bootstrap interval.
Hollow markers: the same difference on the other outer splits (fold seeds 7, 99 and 31, tissue-source-site folds) when run.
Shaded band: equivalence margin +/-0.01 C.
Output: ../results/report/fig_contributions.pdf/.png  (copied to the article as figs/fig_contributions.pdf)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

M = pd.read_csv("../results/report/results_master.csv")
OUT = Path("../results/report")
INK, MUTED, GRID, BAND = "#1f2328", "#6b7280", "#e5e7eb", "#eef2f7"
MAIN, OTHER = "#2a6fdb", "#6b7280"


def get(k):
    neg = k.startswith("-"); k = k.lstrip("-")
    q = M[M["key"] == k]
    if q.empty:
        return None
    q = q.iloc[0].copy()
    if neg:
        q["value"], q["lo95"], q["hi95"] = -q["value"], -q["hi95"], -q["lo95"]
    return q


GROUPS = [
    ("Training data", [
        ("Pooled training, SE-BioPath (12 cohorts vs per cohort)", "D.H3", None, None),
        ("Pooled training, ridge Cox (33 types vs per cohort)", "B.os.Pooling for the ridge (pooled - per cohort, same inputs)", None, None),
        ("20 auxiliary studies (33 types vs 12 cohorts)", "D.H5", None, None)]),
    ("Modalities", [
        ("Clinical variables (SE-BioPath)", "D.abl.noclin", None, None),
        ("Gene expression (SE-BioPath)", "D.mod.deep_expr", None, None),
        ("Pathology report (SE-BioPath)", "D.H2", "Final vs no report", "RCV.Report in SE-BioPath (with - without)"),
        ("Pathology report (pooled ridge)", "D.abl.ridge_report", "Pooled ridge vs ridge, no report", "RCV.Report in the pooled ridge (with - without)"),
        ("Genomic alterations (SE-BioPath)", "D.mod.deep_vs_deepnoalt", None, None),
        ("Genomic alterations, gene level (pooled ridge)", "-S.2024.Ridge without vs with alterations", None, "RCV.Alterations in the pooled ridge (with - without)"),
        ("Genomic alterations, by pathway (pooled ridge)", "B.os.Alterations by pathway in the ridge (with - without)", None, None)]),
    ("Architecture (SE-BioPath minus pooled model, same inputs)", [
        ("vs pooled ridge Cox, all inputs", "D.H4", "Final vs pooled ridge", "RCV.SE-BioPath vs pooled ridge"),
        ("vs pooled ridge Cox without alterations", "S.2024.Final vs pooled ridge without alterations",
         "Final vs pooled ridge without alterations", "RCV.SE-BioPath vs pooled ridge without alterations"),
        ("vs block-penalised ridge Cox", "B.os.SE-BioPath vs block_ridge", None, None),
        ("vs ridge Cox, alterations by pathway", "B.os.SE-BioPath vs ridge_altpw", None, None),
        ("vs ridge Cox on pathway scores", "B.os.SE-BioPath vs ridge_pw", None, None),
        ("vs pooled MLP (DeepSurv)", "D.abl.pmlp", None, None),
        ("vs gradient-boosted Cox trees", "S.2024.Final vs pooled GBM", None, None),
        ("SE gate (vs concatenation)", "D.abl.noSE", None, None),
        ("Transformer (vs per-token MLP)", "D.abl.mlp", None, None)]),
]

rows, y, ticks, labels, heads = [], 0, [], [], []
for g, items in GROUPS:
    heads.append((y, g)); ticks.append(y); labels.append(g); y += 1
    for lab, k, sk, rk in items:
        q = get(k)
        if q is None:
            print("missing", k); continue
        rows.append((y, q, sk, rk)); ticks.append(y); labels.append(lab); y += 1
    y += 0.4
fig, ax = plt.subplots(figsize=(7.2, 0.30 * y + 0.7))
ax.set_title("(b) Contributions by question ($\\Delta$C, 95% CI)", fontsize=8.5, color=INK, loc="left")
ax.axvspan(-0.01, 0.01, color=BAND, zorder=0, lw=0)
ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
seen = set()
for yy, q, sk, rk in rows:
    ax.plot([q["lo95"], q["hi95"]], [yy, yy], color=MAIN, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(q["value"], yy, "o", ms=6, color=MAIN, mec="white", mew=1.2, zorder=4,
            label="outer-fold seed 2024, 95% CI" if yy == rows[0][0] else None)
    ax.text(0.071, yy, f"{q['value']:+.3f} [{q['lo95']:.3f}; {q['hi95']:.3f}]".replace("-", "−"),
            va="center", ha="left", fontsize=7, color=INK)
    if rk and get(rk) is not None:
        o = get(rk)
        ax.plot(o["value"], yy, "P", ms=6, color=INK, mec="white", mew=0.6, zorder=6,
                label="mean of 4 repetitions" if "rep" not in seen else None)
        seen.add("rep")
    if sk:
        for sp, mk, nm in []:  # per-split markers removed (values in Table splits)
            o = get(f"S.{sp}.{sk}")
            if o is not None:
                ax.plot(o["value"], yy, mk, ms=4.5, mfc="white", mec=OTHER, mew=1.0, zorder=5,
                        label=nm if nm not in seen else None)
                seen.add(nm)
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7.5, color=INK)
hy = [h[0] for h in heads]
for t, yy in zip(ax.get_yticklabels(), ticks):
    if yy in hy:
        t.set_fontweight("bold"); t.set_fontsize(8)
ax.set_ylim(y - 0.2, -0.8)
ax.set_xlim(-0.03, 0.07)
ax.set_xlabel("$\\Delta$C (with element $-$ without; mean over 12 cohorts, overall survival)", fontsize=8, color=INK)
ax.tick_params(axis="x", labelsize=7, colors=MUTED); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(MUTED)
from matplotlib.patches import Patch
h, l = ax.get_legend_handles_labels()
h.append(Patch(facecolor=BAND, edgecolor="none")); l.append("equivalence margin \u00b10.01 C")
ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3, fontsize=6.8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig_contributions.pdf", bbox_inches="tight"); fig.savefig(OUT / "fig_contributions.png", dpi=220, bbox_inches="tight")
print("saved")
