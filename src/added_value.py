"""
12 - Added value of the omics model beyond the clinical model (beyond Harrell's C).

On METABRIC (external, per train/eval endpoint) and on TCGA (out-of-fold predictions, per cohort):
  * Uno's C (IPCW, truncated at tau) and time-dependent AUC (cumulative/dynamic) at 5 and 10 years (3 / 5 y TCGA);
  * likelihood-ratio test: Cox(clinical score) vs Cox(clinical score + SE-BioPath score), 1 df,
    + adjusted hazard ratio of the SE-BioPath score (per SD) -> does the omics score add independent information?
  * decision curve at 5 years: net benefit of 5-year risks from the clinical vs clinical+omics Cox models,
    risks obtained by 10-fold cross-fitting on the evaluation cohort (no optimism), KM-based net benefit (Vickers 2008).

Usage: python added_value.py      -> results/report/added_value.csv, fig_dca_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy import stats
from sklearn.model_selection import KFold
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc

R = Path("../results"); OUT = R / "report"
PAL = ["#2a78d6", "#eb6834", "#1baf7a"]


def sy(t, e):
    return np.array(list(zip(e.astype(bool), t.astype(float))), dtype=[("e", bool), ("t", float)])


def uno_auc(t, e, r, times, tau):
    y = sy(t, e)
    uno = concordance_index_ipcw(y, y, r, tau=tau)[0]
    times = [x for x in times if x < t.max() * 0.95 and (t[e > 0] <= x).sum() > 5]
    auc = cumulative_dynamic_auc(y, y, r, times)[0] if times else []
    return uno, dict(zip(times, np.round(auc, 4)))


def lrt(t, e, clin, omic, strata=None):
    df = pd.DataFrame(dict(t=t, e=e, clin=stats.zscore(clin), omic=stats.zscore(omic)))
    kw = {}
    if strata is not None:
        df["s"] = strata; kw = dict(strata=["s"])
    a = CoxPHFitter().fit(df[["t", "e", "clin"] + (["s"] if strata is not None else [])], "t", "e", **kw)
    b = CoxPHFitter().fit(df, "t", "e", **kw)
    stat = 2 * (b.log_likelihood_ - a.log_likelihood_)
    hr = float(np.exp(b.params_["omic"])); ci = np.exp(b.confidence_intervals_.loc["omic"].values)
    return float(stat), float(stats.chi2.sf(stat, 1)), hr, ci.tolist()


def crossfit_risk(t, e, X, horizon, k=10, seed=0):
    """5-year event probability from a Cox model on X, out-of-fold (k-fold cross-fitting)."""
    p = np.zeros(len(t))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        df = pd.DataFrame(X[tr], columns=[f"x{i}" for i in range(X.shape[1])]).assign(t=t[tr], e=e[tr])
        m = CoxPHFitter(penalizer=1e-4).fit(df, "t", "e")
        dte = pd.DataFrame(X[te], columns=[f"x{i}" for i in range(X.shape[1])])
        p[te] = 1 - m.predict_survival_function(dte, times=[horizon]).values[0]
    return p


def net_benefit(t, e, risk, horizon, thresholds):
    n = len(t); out = []
    for pt in thresholds:
        hi = risk >= pt
        if hi.sum() == 0:
            out.append(0.0); continue
        s = KaplanMeierFitter().fit(t[hi], e[hi]).predict(horizon)
        tp = (1 - s) * hi.sum() / n; fp = s * hi.sum() / n
        out.append(tp - fp * pt / (1 - pt))
    return np.array(out)


def dca(t, e, clin, omic, horizon, title, path):
    zc, zo = stats.zscore(clin), stats.zscore(omic)
    p_c = crossfit_risk(t, e, zc[:, None], horizon)
    p_co = crossfit_risk(t, e, np.c_[zc, zo], horizon)
    s_all = KaplanMeierFitter().fit(t, e).predict(horizon)
    th = np.linspace(0.02, min(0.6, np.quantile(p_co, 0.97)), 40)
    nb_c, nb_co = net_benefit(t, e, p_c, horizon, th), net_benefit(t, e, p_co, horizon, th)
    nb_all = (1 - s_all) - s_all * th / (1 - th)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(th, nb_co, color=PAL[0], lw=2, label="clinical + SE-BioPath")
    ax.plot(th, nb_c, color="#8c8c8c", lw=2, label="clinical only")
    ax.plot(th, nb_all, color="#bdbdbd", lw=1, ls="--", label="treat all")
    ax.axhline(0, color="#555555", lw=0.8)
    ax.set_ylim(min(-0.02, np.nanmin(nb_c) - 0.01), max(nb_co.max(), nb_c.max()) * 1.15)
    ax.set_xlabel(f"threshold probability ({horizon / 12:.0f}-year death)"); ax.set_ylabel("net benefit")
    ax.set_title(title, fontsize=9); ax.legend(frameon=False, fontsize=7)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e6e6e6", lw=0.6)
    fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
    m = (th >= 0.05) & (th <= 0.4)
    return float(np.mean(nb_co[m] - nb_c[m])), float(np.max(nb_co[m] - nb_c[m]))


def main():
    rows = []
    # ---------------- external (METABRIC)
    for f in sorted((R / "EXTERNAL").glob("risks_*.npz")):
        z = np.load(f); tag = f.stem.replace("risks_", "")
        t, e = z["time"], z["event"]
        clin = z["CoxPH clinical (core)"]
        for name in ["SE-BioPath joint, linear clinical", "SE-BioPath joint, FT clinical", "CoxNet multimodal",
                     "Ensemble: joint (linear clin) + CoxNet", "CoxPH clinical (core)"]:
            if name not in z:
                continue
            r = z[name]
            uno, auc = uno_auc(t, e, r, [60, 120], 120.0)
            row = dict(setting=f"METABRIC {tag}", model=name, harrell=float(1 - 0) and None, uno_C_10y=uno,
                       AUC_5y=auc.get(60), AUC_10y=auc.get(120))
            from lifelines.utils import concordance_index
            row["harrell"] = concordance_index(t, -r, e)
            if name != "CoxPH clinical (core)":
                stat, p, hr, ci = lrt(t, e, clin, r)
                row.update(LR_stat=stat, LR_p=p, HR_per_SD_adjusted=hr, HR_ci=ci)
            if name == "SE-BioPath joint, linear clinical":
                m_, mx = dca(t, e, clin, r, 60.0, f"METABRIC ({tag}): 5-year decision curve",
                             OUT / f"fig_dca_metabric_{tag}.png")
                row.update(DCA_mean_gain_5_40pct=m_, DCA_max_gain=mx)
            rows.append(row)
    # ---------------- internal (TCGA, out-of-fold, OS) : clinical Cox vs + joint linear-clinical model
    for c in ["BRCA", "UCEC", "CESC", "OV"]:
        s = json.load(open(R / c / "_split.json")); t, e = np.array(s["time"]), np.array(s["event"])
        fold = np.zeros(len(t), int)
        for k, te in enumerate(s["folds"]):
            fold[te] = k
        clin = np.array(json.load(open(R / c / "CoxPH_age+stage+grade.json"))["oof_risk"])
        for name, p in [("SE-BioPath (joint) linear clinical", R / "JOINT_linclin" / f"{c}.json"),
                        ("SE-BioPath (joint) FT clinical", R / "JOINT" / f"{c}.json")]:
            r = np.array(json.load(open(p))["oof_risk"])
            stat, pv, hr, ci = lrt(t, e, clin, r, strata=fold)
            uno, auc = uno_auc(t, e, r, [36, 60], 60.0)
            rows.append(dict(setting=f"TCGA-{c} OOF (OS)", model=name, uno_C_5y=uno, AUC_3y=auc.get(36),
                             AUC_5y=auc.get(60), LR_stat=stat, LR_p=pv, HR_per_SD_adjusted=hr, HR_ci=ci))
        uno, auc = uno_auc(t, e, clin, [36, 60], 60.0)
        rows.append(dict(setting=f"TCGA-{c} OOF (OS)", model="CoxPH age+stage+grade", uno_C_5y=uno,
                         AUC_3y=auc.get(36), AUC_5y=auc.get(60)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "added_value.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=[c for c in ["harrell"] if c not in df]).round(4).to_string())


if __name__ == "__main__":
    main()
