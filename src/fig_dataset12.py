"""29 - Patient alignment per cohort for the 12 evaluated cohorts (counts after each requirement) -> fig12_dataset.pdf/png."""
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
LAB = {"clinical_patients": "Clinical record", "with_valid_OS": "Valid OS label", "+expression": "+ RNA-seq",
       "+mutation(sequenced)": "+ mutation (WES)", "+CNA": "+ CNA", "+primary_sample": "+ primary sample = final"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(3, 4, figsize=(13, 7.2))
for ax, c in zip(axs.flat, C):
    d = pickle.load(open(f"../data/processed/{c}.pkl", "rb")); st = d["steps"]
    keys = [k for k in LAB if k in st]; v = [st[k] for k in keys]
    cols = ["#c9ddf5"] * (len(v) - 1) + ["#2a78d6"]
    ax.barh(range(len(v))[::-1], v, color=cols, height=0.65)
    for i, x in enumerate(v):
        ax.text(x, len(v) - 1 - i, f" {x}", va="center", fontsize=7)
    ax.set_yticks(range(len(v))[::-1]); ax.set_yticklabels([LAB[k] for k in keys], fontsize=7)
    n_e = int(d["labels"]["os_event"].sum())
    ax.set_title(f"{c}: n={v[-1]}, {n_e} deaths ({100 * n_e / v[-1]:.0f}%)", fontsize=8.5)
    ax.set_xlim(0, max(v) * 1.2); ax.grid(axis="x", color="#eeeeee")
fig.tight_layout(); fig.savefig("../results/report/fig12_dataset.png", dpi=200); fig.savefig("../results/report/fig12_dataset.pdf")
