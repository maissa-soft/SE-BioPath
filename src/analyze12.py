"""
28 - Results and ablation tables/figures over the 12 evaluated cohorts (per-cohort models from results/<C>,
joint models from results/EXT12/V2, PRE33/P1 and the final four-modality model TXT33/T3).

Outputs (results/report/): table12_main.tex, table12_ablation.tex, summary12.csv,
fig12_cindex.png, fig12_ablation.png, fig12_km.png, fig12_gates.png, fig12_pathways.png, km12_logrank.csv, gates12.csv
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

R = Path("../results"); OUT = R / "report"
C12 = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9a9a9a",
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
MAIN = [("Clinical baselines", "CoxPH age+stage+grade", "Cox age + stage (+ grade)"),
        ("Clinical baselines", "CoxPH clinical", "Ridge Cox, all clinical variables"),
        ("Multimodal baselines", "CoxNet multimodal", "CoxNet (elastic net)"),
        ("Multimodal baselines", "RSF multimodal", "Random Survival Forest"),
        ("Multimodal baselines", "DeepSurv (early concat)", "DeepSurv (early concatenation)"),
        ("Multimodal baselines", "PathwaySparseNet (P-NET-like)", "PathwaySparseNet (constrained topology)"),
        ("Multimodal baselines", "Unweighted MM-Transformer", "Unweighted multimodal Transformer"),
        ("SE-BioPath", "SE-BioPath", "Per cohort, 3 modalities"),
        ("SE-BioPath", "J12", "Joint, 12 cancer types, 3 modalities"),
        ("SE-BioPath", "J33", "Joint, 33 cancer types, 3 modalities"),
        ("SE-BioPath", "FINAL", "\\textbf{Joint, 33 types, 4 modalities (final)}"),
        ("SE-BioPath", "FINAL+CoxNet", "Final + CoxNet, rank ensemble")]
ABL = [("SE-BioPath", "Full per-cohort model"), ("Abl: w/o rank loss", "w/o rank loss"),
       ("Abl: w/o SE (concat)", "w/o SE gate (concatenation)"), ("Abl: random pathways", "Random pathways"),
       ("Abl: single flat token", "Single token per modality"), ("Abl: Transformer->MLP", "Transformer $\\to$ per-token MLP"),
       ("SE-BioPath + clinical skip", "+ clinical skip"), None,
       ("Uni: clinical", "Clinical only"), ("Uni: expression", "Expression only"), ("Uni: alterations", "Alterations only"),
       ("Bi: expr + clin", "Expression + clinical"), ("Bi: alt + clin", "Alterations + clinical"), ("Bi: expr + alt", "Expression + alterations")]


def split(c):
    return json.load(open(R / c / "_split.json"))


def fold_cs(c, risk):
    s = split(c); t, e = np.array(s["time"]), np.array(s["event"]); risk = np.array(risk, float)
    return [concordance_index(t[np.array(te)], -risk[np.array(te)], e[np.array(te)]) for te in s["folds"]]


def load():
    res = {}
    for c in C12:
        for p in sorted((R / c).glob("*.json")):
            if p.name.startswith("_"):
                continue
            r = json.load(open(p)); res[(c, r["model"])] = r
        for key, path in [("J12", R / "EXT12" / "V2" / f"{c}.json"), ("J33", R / "PRE33" / "P1" / f"{c}.json"),
                          ("FINAL", R / "TXT33" / "T3" / "P1" / f"{c}.json")]:
            if path.exists():
                r = json.load(open(path)); cs = fold_cs(c, r["oof_risk"])
                res[(c, key)] = dict(model=key, oof_risk=r["oof_risk"], mean=float(np.mean(cs)), std=float(np.std(cs, ddof=1)))
        if (c, "FINAL") in res and (c, "CoxNet multimodal") in res:
            s = split(c); a, b = np.array(res[(c, "FINAL")]["oof_risk"], float), np.array(res[(c, "CoxNet multimodal")]["oof_risk"], float)
            r = np.zeros(len(a))
            for te in s["folds"]:
                te = np.array(te); r[te] = (stats.rankdata(a[te]) + stats.rankdata(b[te])) / (2 * len(te))
            cs = fold_cs(c, r); res[(c, "FINAL+CoxNet")] = dict(model="FINAL+CoxNet", oof_risk=r.tolist(), mean=float(np.mean(cs)))
    return res


def fmt_table(rows, res, caption, label, wide_first="Model"):
    out = ["\\begin{table*}[t]", "\\centering", f"\\caption{{\\rev{{{caption}}}}}", f"\\label{{{label}}}",
           "\\footnotesize\\color{revorange}", "\\setlength{\\tabcolsep}{3pt}",
           "\\resizebox{\\textwidth}{!}{\\begin{tabular}{l" + "c" * 12 + "|c}", "\\toprule",
           f"{wide_first} & " + " & ".join(C12) + " & Mean\\\\", "\\midrule"]
    vals = {}
    for r in rows:
        if r is None:
            continue
        key = r[1] if len(r) == 3 else r[0]
        vals[key] = [res[(c, key)]["mean"] if (c, key) in res else np.nan for c in C12]
    best = np.nanmax(np.array([v for v in vals.values()]), 0)
    prev = None
    for r in rows:
        if r is None:
            out.append("\\midrule"); continue
        grp, key, lab = (r if len(r) == 3 else (None, r[0], r[1]))
        if grp is not None and prev is not None and grp != prev:
            out.append("\\midrule")
        prev = grp
        v = vals[key]
        cells = [("--" if np.isnan(x) else (f"\\textbf{{{x:.3f}}}" if abs(x - b) < 5e-4 else f"{x:.3f}")) for x, b in zip(v, best)]
        m = np.nanmean(v) if np.isfinite(v).sum() == 12 else np.nan
        out.append(f"{lab} & " + " & ".join(cells) + f" & {'--' if np.isnan(m) else f'{m:.3f}'}\\\\")
    out += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}"]
    return "\n".join(out), vals


def main():
    res = load()
    missing = [(c, k) for c in C12 for _, k, _ in MAIN if (c, k) not in res]
    print("missing:", missing)
    tex, vals = fmt_table(MAIN, res, "Nested 5-fold cross-validation on the 12 evaluated cohorts (overall survival, Harrell's C, mean over outer folds; same folds for all models). Per-cohort models are trained on one cohort; joint models on several cancer types. Bold: best per cohort.", "tab:main")
    (OUT / "table12_main.tex").write_text(tex)
    tex2, vals2 = fmt_table(ABL, res, "Ablations of the per-cohort SE-BioPath on the 12 cohorts (Harrell's C, mean over folds). Upper block: architecture components; lower block: modality subsets.", "tab:ablation", "Variant")
    (OUT / "table12_ablation.tex").write_text(tex2)
    pd.DataFrame({k: v for k, v in vals.items()}, index=C12).T.assign(mean=lambda x: x.mean(1)).round(4).to_csv(OUT / "summary12_main.csv")
    pd.DataFrame({k: v for k, v in vals2.items()}, index=C12).T.assign(mean=lambda x: x.mean(1)).round(4).to_csv(OUT / "summary12_ablation.csv")
    print(pd.read_csv(OUT / "summary12_main.csv", index_col=0).to_string()); print(pd.read_csv(OUT / "summary12_ablation.csv", index_col=0).to_string())

    # ---- Fig: C-index heatmap (models x cohorts)
    keys = [k for _, k, _ in MAIN]; labs = [l.replace("\\textbf{", "").replace("}", "") for _, _, l in MAIN]
    M = np.array([vals[k] for k in keys])
    fig, ax = plt.subplots(figsize=(11, 4.6))
    im = ax.imshow(M, cmap="Blues", vmin=0.5, vmax=0.8, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > 0.7 else "#222222")
    ax.set_xticks(range(12)); ax.set_xticklabels([f"{c}\n(n={len(split(c)['time'])})" for c in C12], fontsize=7)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=7.5); ax.grid(False)
    for y in [1.5, 6.5]:
        ax.axhline(y, color="white", lw=2)
    plt.colorbar(im, ax=ax, label="C-index", shrink=0.8)
    fig.savefig(OUT / "fig12_cindex.png"); plt.close(fig)

    # ---- Fig: ablation heatmap (delta vs full per-cohort model)
    ab = [r for r in ABL if r is not None and r[0] != "SE-BioPath"]
    D = np.array([[vals2[k][j] - vals2["SE-BioPath"][j] for j in range(12)] for k, _ in ab])
    D = np.c_[D, np.nanmean(D, 1)]
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(ab) + 1.2))
    lim = np.nanmax(np.abs(D))
    im = ax.imshow(D, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            if np.isfinite(D[i, j]):
                ax.text(j, i, f"{D[i, j]:+.3f}", ha="center", va="center", fontsize=6.5, color="white" if abs(D[i, j]) > 0.6 * lim else "#222222")
    ax.set_xticks(range(13)); ax.set_xticklabels(C12 + ["Mean"], fontsize=7)
    ax.set_yticks(range(len(ab))); ax.set_yticklabels([l.replace("$\\to$", "→") for _, l in ab], fontsize=7.5); ax.grid(False)
    ax.axvline(11.5, color="white", lw=2)
    plt.colorbar(im, ax=ax, label="Δ C-index vs full per-cohort model", shrink=0.8)
    fig.savefig(OUT / "fig12_ablation.png"); plt.close(fig)

    # ---- Fig: Kaplan-Meier of the final model (threshold = training-fold median of each outer fold)
    fig, axs = plt.subplots(3, 4, figsize=(13, 8.4)); km = []
    folds = [json.load(open(R / "TXT33" / "T3" / f"fold{f}.json")) for f in range(5)]
    for ax, c in zip(axs.flat, C12):
        s = split(c); t, e = np.array(s["time"]), np.array(s["event"]); g = np.full(len(t), -1)
        for fo in folds:
            x = fo["variants"]["P1"][c]
            for i, r in zip(x["test_idx"], x["risk"]):
                g[i] = int(r > x["threshold"])
        for gv, lab, col in [(0, "low risk", PAL[0]), (1, "high risk", PAL[1])]:
            KaplanMeierFitter().fit(t[g == gv], e[g == gv], label=f"{lab} (n={int((g == gv).sum())})").plot_survival_function(ax=ax, ci_show=True, color=col, lw=1.4)
        p = logrank_test(t[g == 0], t[g == 1], e[g == 0], e[g == 1]).p_value
        km.append(dict(cohort=c, logrank_p=p, n_low=int((g == 0).sum()), n_high=int((g == 1).sum())))
        ax.set_title(f"{c}   log-rank p = {p:.1e}", fontsize=9); ax.set_xlabel("months"); ax.set_ylim(0, 1.02); ax.legend(fontsize=6.5, frameon=False)
    for a_ in axs[:, 0]:
        a_.set_ylabel("overall survival")
    fig.tight_layout(); fig.savefig(OUT / "fig12_km.png"); plt.close(fig)
    pd.DataFrame(km).to_csv(OUT / "km12_logrank.csv", index=False); print(pd.DataFrame(km).to_string())

    # ---- Fig: modality share of gated signal (per-cohort SE-BioPath) and pathway attention
    fig, axs = plt.subplots(3, 4, figsize=(12, 7.4), sharey=True); gr = []
    fig2, axs2 = plt.subplots(3, 4, figsize=(14, 9.6))
    for ax, ax2, c in zip(axs.flat, axs2.flat, C12):
        ex = res.get((c, "SE-BioPath"), {}).get("extras")
        if not ex:
            continue
        mods = ["expr", "alt", "clin"]
        G = np.array([[ex[k]["energy_pct"][m] for m in mods] for k in sorted(ex, key=int)])
        ax.violinplot([G[:, i] for i in range(3)], showmedians=True)
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["expression", "alterations", "clinical"], fontsize=7.5); ax.set_title(c)
        for i, m in enumerate(mods):
            gr.append(dict(cohort=c, modality=m, mean_energy_pct=G[:, i].mean()))
        att = pd.DataFrame([ex[k]["pool_attention"]["expr"] for k in ex if "pool_attention" in ex[k]])
        if not att.empty:
            mu = (att.mean() * att.shape[1] - 1).mul(100).sort_values(ascending=True).tail(10)
            ax2.barh(range(len(mu)), mu.values, color=PAL[0], height=0.7)
            ax2.set_yticks(range(len(mu))); ax2.set_yticklabels([s[:26] for s in mu.index], fontsize=6)
            ax2.axvline(0, color=GREY, lw=0.8); ax2.set_title(c, fontsize=9)
            ax2.tick_params(axis="x", labelsize=6.5)
    for a_ in axs[:, 0]:
        a_.set_ylabel("share of gated signal (%)")
    for a_ in axs2[-1]:
        a_.set_xlabel("mean attention above uniform (%)", fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig12_gates.png"); plt.close(fig)
    fig2.tight_layout(); fig2.savefig(OUT / "fig12_pathways.png"); plt.close(fig2)
    g = pd.DataFrame(gr); g.to_csv(OUT / "gates12.csv", index=False)
    if not g.empty:
        print(g.pivot(index="cohort", columns="modality", values="mean_energy_pct").round(1).to_string())


if __name__ == "__main__":
    main()
