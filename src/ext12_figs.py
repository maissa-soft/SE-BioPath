"""18 - Figures of the pan-cancer extension: per-cohort C (12 cohorts) and METABRIC C with 95% CI."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = ["#8c8c8c", "#eb6834", "#7fb2ea", "#2a78d6", "#1baf7a"]
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
for ax, ep in zip(axes[:1], ["os"]):
    if ep == "os":
        tab = pd.read_csv("../results/report/ext12_table_T3_os.csv", index_col=0).map(lambda s: float(s.split(" ")[0]))
        # baselines of the final feature set (TXT33/baselines), as in Table 2 of the article
        from lifelines.utils import concordance_index

        def fold_mean(c, fname):
            sp = json.load(open(f"../results/{c}/_split.json")); t, e = np.array(sp["time"]), np.array(sp["event"])
            r = np.array(json.load(open(f"../results/TXT33/baselines/{c}/{fname}.json"))["oof_risk"], float)
            return np.mean([concordance_index(t[f], -r[f], e[f]) for f in map(np.array, sp["folds"])])
        for col, fn in [("CoxPH clinical", "CoxPH_clinical"), ("CoxNet multimodal", "CoxNet_multimodal")]:
            tab[col] = [fold_mean(c, fn) for c in tab.index]
        base = tab[["CoxPH age+stage(+grade)", "CoxPH clinical", "CoxNet multimodal"]]
        series = {"Best baseline (per cohort)": base.max(1), "CoxNet multimodal": tab["CoxNet multimodal"],
                  "SE-BioPath without report": tab["SE-BioPath reference"], "SE-BioPath (final)": tab["SE-BioPath T3"],
                  "Final + CoxNet (rank ensemble)": tab["Ensemble T3 + CoxNet"]}
    else:
        tab = pd.read_csv("../results/report/ext12_table_P2_dss.csv", index_col=0).map(lambda s: float(s.split(" ")[0]))
        base = tab[["CoxPH age+stage(+grade)", "CoxPH clinical", "CoxNet multimodal"]]
        series = {"Best baseline (per cohort)": base.max(1), "CoxNet multimodal": tab["CoxNet multimodal"],
                  "SE-BioPath without report": tab["SE-BioPath V2 (12 cohorts)"], "SE-BioPath, 4 modalities": tab["SE-BioPath P2"],
                  "SE-BioPath + CoxNet": tab["Ensemble P2 + CoxNet"]}
    y = np.arange(len(C))
    for i, (k, v) in enumerate(series.items()):
        ax.scatter(v.loc[C], y + (i - 2) * 0.15, s=26 if i >= 3 else 18, color=PAL[i], label=k, zorder=3,
                   marker="o" if i >= 3 else ("D" if i == 2 else "s"), edgecolor="white", linewidth=0.6)
    ax.set_yticks(y); ax.set_yticklabels(C); ax.invert_yaxis()
    ax.grid(axis="x", color="#eeeeee"); ax.set_xlabel("Harrell's C (nested CV, mean of 5 outer folds)")
    ax.set_title("TCGA, 12 cohorts, OS" if ep == "os" else "TCGA, 12 cohorts, DSS (without report)", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.3, 0.0), columnspacing=1.0, handletextpad=0.3)
ax = axes[1]
from pathlib import Path
names = ["CoxPH clinical (core)", "CoxNet multimodal", "SE-BioPath 12-cohort V2", "SE-BioPath 33-type P2"]
lab = ["Cox clinical (TCGA-BRCA)", "CoxNet (TCGA-BRCA)", "SE-BioPath w/o report, 12 types", "SE-BioPath w/o report, 33 types"]
POOLED = {"Pooled ridge Cox, 33 types (no report)": "Pooled ridge Cox, 33 types", "Pooled MLP, 33 types (no report)": "Pooled MLP, 33 types"}
if Path("../results/EXTERNAL/metabric_pooled_os.json").exists():      # revision 2 (M3): like-for-like pooled comparators
    names[2:2] = list(POOLED); lab[2:2] = list(POOLED.values())
for j, ep in enumerate(["os", "dss"]):
    r = json.load(open(f"../results/EXTERNAL/metabric_ext12_V2_{ep}.json"))["models"]
    r["SE-BioPath 33-type P2"] = json.load(open(f"../results/EXTERNAL/metabric_pre33_{ep}.json"))["models"]["SE-BioPath 33-type P2"]
    pp = Path(f"../results/EXTERNAL/metabric_pooled_{ep}.json")
    if pp.exists():
        r.update({k: v for k, v in json.load(open(pp))["models"].items() if k in POOLED})
    for i, n in enumerate(names):
        m = r[n]; yy = i + (j - 0.5) * 0.3
        ax.errorbar(m["C"], yy, xerr=[[m["C"] - m["ci"][0]], [m["ci"][1] - m["C"]]], fmt="o" if ep == "os" else "D",
                    color=PAL[3] if j == 0 else PAL[4], ms=4.5, capsize=2, lw=1.2, label=ep.upper() if i == 0 else None)
ax.set_yticks(range(len(names))); ax.set_yticklabels(lab); ax.invert_yaxis(); ax.grid(axis="x", color="#eeeeee")
ax.set_xlabel("Harrell's C on METABRIC (95% bootstrap CI)"); ax.set_title("External test, METABRIC (n=1,865)", fontsize=9)
ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.13), ncol=2)
plt.tight_layout(rect=(0, 0.12, 1, 1)); plt.savefig("../results/report/fig_ext12.png", dpi=200); plt.savefig("../results/report/fig_ext12.pdf")
