"""
08 - Single source of truth: every number and figure of the paper is generated here from results/*.json.

Outputs (results/report/):
  summary.csv / summary.md / table_main.tex   C-index mean ± sd per cohort and model
  stats.csv                                   paired comparisons: Nadeau-Bengio corrected t-test + bootstrap CI
  fig_cindex.png, fig_ablation.png, fig_km.png, fig_gates.png, fig_gate_stage.png, fig_pathways.png
"""
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats

R = Path("../results"); OUT = R / "report"; OUT.mkdir(parents=True, exist_ok=True)
COHORTS = ["BRCA", "UCEC", "CESC", "OV"]
# validated categorical palette (dataviz reference instance, light mode), fixed order
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9a9a", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight"})

BASELINES = ["CoxPH age+stage+grade", "CoxPH clinical", "CoxNet multimodal", "RSF multimodal",
             "DeepSurv (early concat)", "PathwaySparseNet (P-NET-like)", "Unweighted MM-Transformer"]
PROPOSED = ["SE-BioPath", "SE-BioPath + clinical skip", "SE-BioPath (joint pan-gyn)",
            "SE-BioPath (joint pan-gyn) + clinical skip", "SE-BioPath (joint pan-gyn) [linear clinical]",
            "Ensemble: joint SE-BioPath + CoxNet", "Ensemble: joint [linear clinical] + CoxNet"]
ENSEMBLES = [("SE-BioPath (joint pan-gyn)", "CoxNet multimodal", "Ensemble: joint SE-BioPath + CoxNet"),
             ("SE-BioPath (joint pan-gyn) [linear clinical]", "CoxNet multimodal", "Ensemble: joint [linear clinical] + CoxNet")]


def load():
    rows, res = [], {}
    for c in COHORTS:
        for p in sorted((R / c).glob("*.json")) + [q / f"{c}.json" for q in sorted(R.glob("JOINT*")) if "PFS" not in q.name]:
            if p.name.startswith("_") or not p.exists():
                continue
            r = json.load(open(p))
            res[(c, r["model"])] = r
            rows.append(dict(cohort=c, model=r["model"], mean=r["mean"], std=r["std"],
                             folds=[round(f["cindex"], 4) for f in r["folds"]]))
        # pre-specified late-fusion ensemble (equal weights): mean of within-fold risk ranks of two models
        for a, b, name in ENSEMBLES:
            if (c, a) in res and (c, b) in res:
                s = split(c); t = np.array(s["time"]); e = np.array(s["event"])
                ra, rb = np.array(res[(c, a)]["oof_risk"]), np.array(res[(c, b)]["oof_risk"])
                risk = np.zeros(len(t)); folds = []
                for f, te in enumerate(s["folds"]):
                    te = np.array(te)
                    risk[te] = (stats.rankdata(ra[te]) + stats.rankdata(rb[te])) / (2 * len(te))
                    folds.append(dict(fold=f, cindex=float(concordance_index(t[te], -risk[te], e[te]))))
                grp = [None] * len(t)
                for te in s["folds"]:
                    med = np.median(risk[te])           # label-free threshold (ranks have no training scale)
                    for i in te: grp[i] = int(risk[i] > med)
                cis = [f["cindex"] for f in folds]
                res[(c, name)] = dict(model=name, folds=folds, oof_risk=risk.tolist(), oof_group=grp,
                                      mean=float(np.mean(cis)), std=float(np.std(cis, ddof=1)))
                rows.append(dict(cohort=c, model=name, mean=np.mean(cis), std=np.std(cis, ddof=1), folds=[round(x, 4) for x in cis]))
    return pd.DataFrame(rows), res


def split(c):
    return json.load(open(R / c / "_split.json"))


def nadeau_bengio(diff, n_tr, n_te):
    """Corrected resampled t-test (Nadeau & Bengio 2003) for k-fold CV differences."""
    k = len(diff); m = np.mean(diff); v = np.var(diff, ddof=1)
    se = np.sqrt((1 / k + n_te / n_tr) * v)
    if se == 0:
        return m, 1.0
    t = m / se
    return m, float(2 * stats.t.sf(abs(t), k - 1))


def boot_diff(c, ra, rb, B=1000, seed=0):
    """95% CI of the difference of fold-averaged C-indices, resampling patients within each test fold."""
    s = split(c); t = np.array(s["time"]); e = np.array(s["event"])
    ra, rb = np.array(ra, float), np.array(rb, float)
    rng = np.random.default_rng(seed); out = []
    for _ in range(B):
        da, db = [], []
        for te in s["folds"]:
            te = np.array(te); i = rng.choice(te, len(te), replace=True)
            if e[i].sum() < 2:
                continue
            da.append(concordance_index(t[i], -ra[i], e[i])); db.append(concordance_index(t[i], -rb[i], e[i]))
        out.append(np.mean(da) - np.mean(db))
    return np.percentile(out, [2.5, 97.5])


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


def main():
    df, res = load()
    df.to_csv(OUT / "summary.csv", index=False)
    piv = df.assign(txt=df["mean"].map("{:.3f}".format) + " ± " + df["std"].map("{:.3f}".format)) \
            .pivot(index="model", columns="cohort", values="txt").reindex(columns=COHORTS)
    order = [m for m in BASELINES + PROPOSED if m in piv.index] + sorted(m for m in piv.index if m not in BASELINES + PROPOSED)
    piv = piv.loc[order]
    piv.to_markdown(OUT / "summary.md")
    piv.to_latex(OUT / "table_main.tex", escape=True)
    print(piv.to_string())

    # ---------------- statistics: each proposed model vs every baseline (Holm within cohort x proposed model)
    srows = []
    for c in COHORTS:
        s = split(c); n = len(s["time"]); n_te = n / 5; n_tr = n - n_te
        for pm in PROPOSED:
            if (c, pm) not in res:
                continue
            A = res[(c, pm)]; block = []
            for bm in BASELINES + ["SE-BioPath"]:
                if bm == pm or (c, bm) not in res:
                    continue
                B_ = res[(c, bm)]
                diff = np.array([a["cindex"] for a in A["folds"]]) - np.array([b["cindex"] for b in B_["folds"]])
                m, p = nadeau_bengio(diff, n_tr, n_te)
                lo, hi = boot_diff(c, A["oof_risk"], B_["oof_risk"], B=500)
                block.append(dict(cohort=c, proposed=pm, baseline=bm, delta=m, p_nb=p, ci_lo=lo, ci_hi=hi))
            if block:
                adj = holm([b["p_nb"] for b in block])
                for b, a in zip(block, adj):
                    b["p_holm"] = a
                srows += block
    st = pd.DataFrame(srows); st.to_csv(OUT / "stats.csv", index=False, float_format="%.4f")

    # ---------------- Fig: C-index comparison
    show = [m for m in ["CoxPH age+stage+grade", "CoxNet multimodal", "RSF multimodal", "DeepSurv (early concat)",
                        "Unweighted MM-Transformer", "SE-BioPath", "SE-BioPath (joint pan-gyn)",
                        "SE-BioPath (joint pan-gyn) [linear clinical]", "Ensemble: joint [linear clinical] + CoxNet"]
            if any((c, m) in res for c in COHORTS)]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    w = 0.8 / len(show)
    for j, m in enumerate(show):
        xs = np.arange(len(COHORTS)) + (j - (len(show) - 1) / 2) * w
        mu = [res[(c, m)]["mean"] if (c, m) in res else np.nan for c in COHORTS]
        sd = [res[(c, m)]["std"] if (c, m) in res else 0 for c in COHORTS]
        ax.bar(xs, np.array(mu) - 0.5, w * 0.92, bottom=0.5, color=PAL[j % 8], label=m, yerr=sd,
               error_kw=dict(lw=0.8, ecolor="#555555", capsize=1.5))
    ax.axhline(0.5, color=GREY, lw=0.8)
    ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels([f"{c}\n(n={len(split(c)['time'])})" for c in COHORTS])
    ax.set_ylabel("C-index (5-fold nested CV)"); ax.set_ylim(0.4, 0.9)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.savefig(OUT / "fig_cindex.png"); plt.close(fig)

    # ---------------- Fig: ablations (delta vs full SE-BioPath)
    abl = sorted({m for (_, m) in res if m.startswith(("Abl", "Uni", "Bi")) or m == "SE-BioPath + clinical skip"})
    if abl:
        M = np.full((len(abl), len(COHORTS)), np.nan)
        for i, m in enumerate(abl):
            for j, c in enumerate(COHORTS):
                if (c, m) in res and (c, "SE-BioPath") in res:
                    M[i, j] = res[(c, m)]["mean"] - res[(c, "SE-BioPath")]["mean"]
        fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(abl) + 1))
        lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 0.1
        im = ax.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(len(abl)):
            for j in range(len(COHORTS)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7, color=("white" if abs(M[i, j]) > 0.6 * lim else "#222222"))
        ax.set_xticks(range(len(COHORTS))); ax.set_xticklabels(COHORTS)
        ax.set_yticks(range(len(abl))); ax.set_yticklabels(abl); ax.grid(False)
        plt.colorbar(im, ax=ax, label="Δ C-index vs full SE-BioPath", shrink=0.8)
        fig.savefig(OUT / "fig_ablation.png"); plt.close(fig)

    # ---------------- Fig: KM (groups from train-fold medians) for the best proposed model per cohort
    fig, axs = plt.subplots(1, 4, figsize=(12, 3))
    km_rows = []
    for ax, c in zip(axs, COHORTS):
        m = "SE-BioPath (joint pan-gyn) [linear clinical]"     # threshold = median risk of the TRAINING part of each fold
        if (c, m) not in res:
            continue
        s = split(c); t = np.array(s["time"]); e = np.array(s["event"]); g = np.array(res[(c, m)]["oof_group"])
        for gv, lab, col in [(0, "low risk", PAL[0]), (1, "high risk", PAL[1])]:
            KaplanMeierFitter().fit(t[g == gv], e[g == gv], label=f"{lab} (n={int((g == gv).sum())})").plot_survival_function(ax=ax, ci_show=True, color=col, lw=1.5)
        p = logrank_test(t[g == 0], t[g == 1], e[g == 0], e[g == 1]).p_value
        km_rows.append(dict(cohort=c, model=m, logrank_p=p, n_low=int((g == 0).sum()), n_high=int((g == 1).sum())))
        ax.set_title(f"{c}   log-rank p = {p:.1e}", fontsize=9); ax.set_xlabel("months"); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel("overall survival")
    fig.suptitle("SE-BioPath (joint, linear clinical encoder): held-out patients split at the training-fold median risk", fontsize=9, y=1.03)
    fig.savefig(OUT / "fig_km.png"); plt.close(fig)
    pd.DataFrame(km_rows).to_csv(OUT / "km_logrank.csv", index=False)

    # ---------------- Fig: per-patient modality gates (SE-BioPath, held-out patients) + by stage
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.8), sharey=True)
    fig2, axs2 = plt.subplots(1, 4, figsize=(12, 2.8), sharey=True)
    gate_rows = []
    for ax, ax2, c in zip(axs, axs2, COHORTS):
        if (c, "SE-BioPath") not in res:
            continue
        ex = res[(c, "SE-BioPath")]["extras"]
        if not ex:
            continue
        mods = ["expr", "alt", "clin"]
        G = np.array([[ex[k]["energy_pct"][m] for m in mods] for k in sorted(ex, key=int)])
        ax.violinplot([G[:, i] for i in range(3)], showmedians=True)
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["expression", "alterations", "clinical"]); ax.set_title(c)
        d = pickle.load(open(f"../data/processed/{c}.pkl", "rb"))
        stage = d["clin"]["stage"].values[[int(k) for k in sorted(ex, key=int)]]
        for i, m in enumerate(mods):
            gate_rows.append(dict(cohort=c, modality=m, mean_energy_pct=G[:, i].mean(), sd=G[:, i].std(),
                                  mean_gate_pct=np.mean([ex[k]["gate_pct"][m] for k in ex])))
        ok = np.isfinite(stage)
        rho, p = stats.spearmanr(stage[ok], G[ok, 2]) if ok.sum() > 10 else (np.nan, np.nan)
        gate_rows.append(dict(cohort=c, modality="clin_vs_stage_spearman", mean_energy_pct=rho, sd=p))
        groups = [G[ok & (stage == s_), 2] for s_ in [1, 2, 3, 4]]
        ax2.boxplot([g_ if len(g_) else [np.nan] for g_ in groups], tick_labels=["I", "II", "III", "IV"])
        ax2.set_title(f"{c}  (Spearman ρ={rho:.2f}, p={p:.2g})", fontsize=8); ax2.set_xlabel("stage")
    axs[0].set_ylabel("modality share of gated signal (%)"); axs2[0].set_ylabel("clinical share (%)")
    fig.savefig(OUT / "fig_gates.png"); fig2.savefig(OUT / "fig_gate_stage.png"); plt.close(fig); plt.close(fig2)
    pd.DataFrame(gate_rows).to_csv(OUT / "gates.csv", index=False)

    # ---------------- Fig: cohort-level expression pathway attention (pooling attention), top 12
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, c in zip(axs, COHORTS):
        if (c, "SE-BioPath") not in res:
            continue
        ex = res[(c, "SE-BioPath")]["extras"]
        att = pd.DataFrame([ex[k]["pool_attention"]["expr"] for k in ex if "pool_attention" in ex[k]])
        if att.empty:
            continue
        mu = att.mean().sort_values(ascending=True).tail(12)
        ax.barh(range(len(mu)), mu.values, color=PAL[0], height=0.7)
        ax.set_yticks(range(len(mu))); ax.set_yticklabels([s[:28] for s in mu.index], fontsize=6.5)
        ax.axvline(1 / att.shape[1], color=GREY, lw=0.8, ls="--")
        ax.set_title(c); ax.set_xlabel("mean attention (dashed = uniform)")
    fig.savefig(OUT / "fig_pathways.png"); plt.close(fig)
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
