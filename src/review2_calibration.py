"""Revision 2 (M6): calibration, Brier score and continuous / tertile risk stratification.

Uses only the saved out-of-fold (OOF) linear predictors and the survival labels stored in
results/<COHORT>/_split.json, so it runs without the processed data.

Absolute risks. SE-BioPath outputs a relative risk (linear predictor). Absolute risks are
obtained by *cross-fitted Breslow recalibration*: for the held-out patients of outer fold k,
a Cox model  h(t|x) = h0(t) exp(b * lp)  is fitted on the OOF predictions of the other four
folds of the same cohort (b and the Breslow baseline h0), and applied to fold k. No patient
contributes to its own recalibration, and the risk model itself is untouched.

Outputs (results/report/):
  review2_calibration_tcga.csv    per model x cohort: IBS(0-60 mo), scaled Brier (IPA), Brier 36/60,
                                  calibration slope, O/E at 60 months, ICI(60) by deciles
  review2_calibration_summary.csv mean over cohorts + patient-bootstrap CI of differences vs final
  review2_strat_tcga.csv          HR per SD (fold-stratified Cox) and tertile HR / log-rank trend
  review2_metabric.csv            METABRIC: transported (TCGA-BRCA baseline) and cross-fitted calibration
  fig_calibration.png, fig_dca_metabric_final.png
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = R / "report"
OUT.mkdir(parents=True, exist_ok=True)
COH = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
GRID = np.arange(1, 61, 1.0)          # months, for the IBS
H = 60.0                              # horizon for calibration
RNG = np.random.default_rng(2024)

MODELS = {   # name -> loader(cohort) returning OOF risk aligned with _split order
    "SE-BioPath (final)": ("fold", R / "TXT33" / "T3", "P1"),
    "SE-BioPath, no report": ("fold", R / "PRE33", "P1"),
    "Pooled ridge Cox, 33 types": ("fold", R / "POOLED" / "ridge_33", "P1"),
    "Pooled ridge Cox without alterations": ("p1", R / "REV2_POOLED_MOD" / "ridge_clin_rep_expr" / "P1"),
    "CoxNet + R1 + R2 (per cohort)": ("base", "CoxNet_multimodal_+_R1_+_R2"),
    "Ridge clinical Cox (per cohort)": ("base", "CoxPH_clinical"),
}


def load_split(c):
    s = json.load(open(R / c / "_split.json"))
    fold = np.zeros(len(s["time"]), int)
    for k, te in enumerate(s["folds"]):
        fold[np.array(te)] = k
    return np.array(s["time"], float), np.array(s["event"], int), fold


def load_risk(spec, c, n):
    r = np.full(n, np.nan)
    if spec[0] == "fold":
        for k in range(5):
            v = json.load(open(spec[1] / f"fold{k}.json"))["variants"][spec[2]][c]
            r[np.array(v["test_idx"])] = v["risk"]
    elif spec[0] == "p1":
        r[:] = json.load(open(spec[1] / f"{c}.json"))["oof_risk"]
    else:
        d = json.load(open(R / "TXT33" / "baselines_wide" / c / f"{spec[1]}.json"))   # refitted per-cohort baselines
        r[:] = d["oof_risk"]
        # rev29: the network's risks are standardised per fold; per-cohort models are refitted in each fold with
        # their own penalty, so their scores change scale between folds, which the cross-fitted recalibration would
        # penalise. Each fold's risks are therefore standardised before recalibration: by the training risks when
        # saved, otherwise by the fold's own held-out risks (mean and SD, no outcome used).
        fo = load_split(c)[2]
        if "train_mean" in d:
            mu, sd = np.array(d["train_mean"])[fo], np.array(d["train_sd"])[fo]
        else:
            mu = np.array([r[fo == k].mean() for k in range(5)])[fo]; sd = np.array([r[fo == k].std() for k in range(5)])[fo]
        r[:] = (r - mu) / np.where(sd > 0, sd, 1.0)
    return r


def cox_fit(lp, t, e):
    df = pd.DataFrame(dict(lp=lp, t=t, e=e))
    return CoxPHFitter(penalizer=1e-6).fit(df, "t", "e")


def crossfit_surv(lp, t, e, fold, times):
    """S(times | x) for every patient from a recalibration fitted on the other folds."""
    S = np.zeros((len(t), len(times)))
    slope = np.zeros(len(t))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        m = cox_fit(lp[tr], t[tr], e[tr])
        S[te] = m.predict_survival_function(pd.DataFrame(dict(lp=lp[te])), times=times).values.T
        slope[te] = m.params_["lp"]
    return S


def censor_km(t, e):
    km = KaplanMeierFitter().fit(t, 1 - e)
    return lambda x: np.clip(km.survival_function_at_times(np.asarray(x)).values, 1e-3, 1)


def brier_curve(S, t, e, times, G):
    """IPCW Brier score (Graf 1999) at each time of `times`."""
    Gt = G(np.maximum(t - 1e-8, 0))[:, None]
    Gs = G(times)[None, :]
    died = (t[:, None] <= times[None, :]) & (e[:, None] == 1)
    alive = t[:, None] > times[None, :]
    w1 = np.where(died, 1 / Gt, 0.0)
    w2 = np.where(alive, 1 / Gs, 0.0)
    return np.mean(w1 * S ** 2 + w2 * (1 - S) ** 2, axis=0)


def ibs(S, t, e, times, G):
    b = brier_curve(S, t, e, times, G)
    return np.trapezoid(b, times) / (times[-1] - times[0]), b


def km_at(t, e, h):
    return float(KaplanMeierFitter().fit(t, e).survival_function_at_times(h).values[0])


def calib_deciles(p, t, e, h, q=10):
    """predicted vs KM-observed h-risk in risk deciles; returns (pred, obs, n) per group."""
    g = pd.qcut(p, q, labels=False, duplicates="drop")
    rows = []
    for k in np.unique(g):
        m = g == k
        rows.append((p[m].mean(), 1 - km_at(t[m], e[m], h), m.sum()))
    return np.array(rows)


def cohort_metrics(lp, t, e, fold):
    G = censor_km(t, e)
    S = crossfit_surv(lp, t, e, fold, GRID)
    S_null = np.zeros_like(S)
    for k in np.unique(fold):                     # KM of the other folds = null model
        tr, te = fold != k, fold == k
        S_null[te] = KaplanMeierFitter().fit(t[tr], e[tr]).survival_function_at_times(GRID).values
    I, b = ibs(S, t, e, GRID, G)
    I0, _ = ibs(S_null, t, e, GRID, G)
    p60 = 1 - S[:, -1]
    # calibration slope of the cross-fitted linear predictor (ideal 1)
    lp_cf = np.log(-np.log(np.clip(S[:, -1], 1e-9, 1 - 1e-9)))
    slope = cox_fit(lp_cf, t, e).params_["lp"]
    obs60 = 1 - km_at(t, e, H)
    dec = calib_deciles(p60, t, e, H)
    ici = float(np.sum(np.abs(dec[:, 0] - dec[:, 1]) * dec[:, 2]) / dec[:, 2].sum())
    return dict(IBS=I, IPA=1 - I / I0, Brier36=b[35], Brier60=b[59], slope=slope,
                OE60=obs60 / p60.mean(), ICI60=ici), S, p60


def boot_diff(store, a, b, key="IBS", nb=300):
    """patient bootstrap within cohorts of the mean (over cohorts) difference a - b in IBS / IPA."""
    diffs = []
    for _ in range(nb):
        d = []
        for c in COH:
            t, e, fold, Sa, Sb, G0 = store[c][a]["t"], store[c][a]["e"], store[c][a]["fold"], \
                store[c][a]["S"], store[c][b]["S"], store[c]["Snull"]
            i = RNG.integers(0, len(t), len(t))
            G = censor_km(t[i], e[i])
            Ia, _ = ibs(Sa[i], t[i], e[i], GRID, G)
            Ib, _ = ibs(Sb[i], t[i], e[i], GRID, G)
            if key == "IBS":
                d.append(Ia - Ib)
            else:
                I0, _ = ibs(G0[i], t[i], e[i], GRID, G)
                d.append((1 - Ia / I0) - (1 - Ib / I0))
        diffs.append(np.mean(d))
    diffs = np.array(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), \
        float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))


def stratification(lp, t, e, fold):
    """HR per SD (Cox stratified by fold) and tertiles with cross-fitted cut-points."""
    z = np.zeros_like(lp)
    grp = np.zeros(len(lp), int)
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        mu, sd = lp[tr].mean(), lp[tr].std()
        z[te] = (lp[te] - mu) / sd
        q1, q2 = np.quantile(lp[tr], [1 / 3, 2 / 3])          # cut-points from the other folds
        grp[te] = np.digitize(lp[te], [q1, q2])
    df = pd.DataFrame(dict(z=z, t=t, e=e, f=fold))
    m = CoxPHFitter().fit(df, "t", "e", strata=["f"])
    hr, (lo, hi) = float(np.exp(m.params_["z"])), np.exp(m.confidence_intervals_.loc["z"].values)
    dg = pd.DataFrame(dict(hi=(grp == 2).astype(int), mid=(grp == 1).astype(int), t=t, e=e, f=fold))
    m2 = CoxPHFitter().fit(dg, "t", "e", strata=["f"])
    trend = multivariate_logrank_test(t, grp, e)
    return dict(HR_per_SD=hr, HR_lo=lo, HR_hi=hi, HR_high_vs_low=float(np.exp(m2.params_["hi"])),
                HR_mid_vs_low=float(np.exp(m2.params_["mid"])), logrank_p=float(trend.p_value),
                n_low=int((grp == 0).sum()), n_mid=int((grp == 1).sum()), n_high=int((grp == 2).sum())), grp


def main():
    rows, strat, store = [], [], {}
    cal_pts = {m: [] for m in MODELS}
    km_groups = {}
    for c in COH:
        t, e, fold = load_split(c)
        store[c] = {}
        Snull = np.zeros((len(t), len(GRID)))
        for k in np.unique(fold):
            tr, te = fold != k, fold == k
            Snull[te] = KaplanMeierFitter().fit(t[tr], e[tr]).survival_function_at_times(GRID).values
        store[c]["Snull"] = Snull
        for name, spec in MODELS.items():
            lp = load_risk(spec, c, len(t))
            met, S, p60 = cohort_metrics(lp, t, e, fold)
            met.update(model=name, cohort=c, harrell=concordance_index(t, -lp, e))
            rows.append(met)
            store[c][name] = dict(S=S, t=t, e=e, fold=fold)
            dec = calib_deciles(p60, t, e, H)
            cal_pts[name].append(np.c_[dec, np.full(len(dec), COH.index(c))])
            if name == "SE-BioPath (final)":
                s, grp = stratification(lp, t, e, fold)
                s.update(cohort=c)
                strat.append(s)
                km_groups[c] = (t, e, grp)
        print(c, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "review2_calibration_tcga.csv", index=False)
    pd.DataFrame(strat).to_csv(OUT / "review2_strat_tcga.csv", index=False)

    NB = int(__import__("os").environ.get("REV2_NB", "300"))     # REV2_NB=0: figures only, keep the summary CSV
    summ = df.groupby("model")[["harrell", "IBS", "IPA", "Brier36", "Brier60", "slope", "OE60", "ICI60"]].mean()
    ref = "SE-BioPath (final)"
    for m in (MODELS if NB > 0 else []):
        if m == ref:
            continue
        lo, hi, p = boot_diff(store, ref, m, "IBS", nb=NB)
        summ.loc[m, "dIBS_final_minus_model"] = float(
            df[df.model == ref].IBS.mean() - df[df.model == m].IBS.mean())
        summ.loc[m, "dIBS_lo"], summ.loc[m, "dIBS_hi"], summ.loc[m, "dIBS_p"] = lo, hi, p
        better = (df[df.model == ref].set_index("cohort").IBS < df[df.model == m].set_index("cohort").IBS).sum()
        summ.loc[m, "cohorts_final_better"] = int(better)
    if NB > 0:
        summ.to_csv(OUT / "review2_calibration_summary.csv")
    print(summ.round(4).to_string())

    # ---------------- figure: 5-year calibration (deciles within cohorts), final vs pooled ridge
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    DISP = {ref: "Reference network", "Pooled ridge Cox, 33 types": "Pooled ridge Cox, four modalities"}
    for ax, m, col in zip(axes[:2], [ref, "Pooled ridge Cox without alterations"], ["#1f5fa8", "#8c8c8c"]):
        P = np.vstack(cal_pts[m])
        ax.scatter(P[:, 0], P[:, 1], s=np.sqrt(P[:, 2]) * 2, color=col, alpha=0.55, lw=0)
        ax.plot([0, 1], [0, 1], color="#444444", lw=0.8, ls="--")
        lim = max(P[:, 0].max(), P[:, 1].max()) * 1.05
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ici = df[df.model == m].ICI60.mean()
        ax.set_title(f"{DISP.get(m, m)}\nmean ICI(5 y) = {ici:.3f}", fontsize=8.5)
        ax.set_xlabel("predicted 5-year risk (cross-fitted)", fontsize=8)
        ax.set_ylabel("observed 5-year risk (Kaplan-Meier)", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#eeeeee", lw=0.6)
    ax = axes[2]
    piv = df.pivot(index="cohort", columns="model", values="IPA").loc[COH]
    x = np.arange(len(COH))
    for j, (m, col) in enumerate([(ref, "#1f5fa8"), ("Pooled ridge Cox without alterations", "#8c8c8c"),
                                  ("CoxNet + R1 + R2 (per cohort)", "#e08214")]):
        ax.bar(x + (j - 1) * 0.27, piv[m], 0.27, color=col, label=DISP.get(m, m).replace(" (per cohort)", ""))
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(COH, rotation=60, fontsize=7)
    ax.set_ylabel("scaled Brier score (IPA, 0-60 mo)", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    lo = min(0.0, piv[[ref, "Pooled ridge Cox without alterations", "CoxNet + R1 + R2 (per cohort)"]].values.min()) * 1.08  # rev28: show negative IPA
    ax.set_ylim(lo, piv.values.max() * 1.08); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_calibration.png", dpi=220); plt.close(fig)

    # ---------------- figure: tertile KM for the final model
    fig, axes = plt.subplots(2, 6, figsize=(14, 5), sharey=True)
    sdf = pd.DataFrame(strat).set_index("cohort")
    for ax, c in zip(axes.ravel(), COH):
        t, e, grp = km_groups[c]
        for g, col, lab in [(0, "#4dac26", "low"), (1, "#f1a340", "intermediate"), (2, "#d01c8b", "high")]:
            KaplanMeierFitter().fit(t[grp == g], e[grp == g], label=lab).plot_survival_function(
                ax=ax, ci_show=False, color=col, lw=1.4)
        ax.set_title(f"{c}  HR/SD {sdf.loc[c, 'HR_per_SD']:.2f}\nlog-rank p={sdf.loc[c, 'logrank_p']:.1e}", fontsize=8)
        ax.set_xlabel("months", fontsize=7); ax.legend().set_visible(c == "BRCA")
        ax.set_xlim(0, 120); ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig_km_tertiles.png", dpi=200); plt.close(fig)

    # ---------------- METABRIC (no reports): 33-type model without report, frozen
    ext = []
    figd, axd = plt.subplots(1, 2, figsize=(9, 3.4))
    for j, ep in enumerate(["os", "dss"]):
        z = np.load(R / "EXTERNAL" / f"risks_train-{ep}_eval-{ep}.npz")
        t, e = z["time"].astype(float), z["event"].astype(int)
        lp = np.load(R / "EXTERNAL" / f"risk_pre33_P2_{ep}.npy")
        clin = z["CoxPH clinical (core)"]
        G = censor_km(t, e)
        grid = np.arange(1, 121, 1.0)
        # (a) cross-fitted recalibration on METABRIC (10 folds): slope + baseline only
        fold = np.arange(len(t)) % 10
        RNG.shuffle(fold)
        S = crossfit_surv(lp, t, e, fold, grid)
        Snull = np.zeros_like(S)
        for k in range(10):
            Snull[fold == k] = KaplanMeierFitter().fit(t[fold != k], e[fold != k]).survival_function_at_times(grid).values
        I, b = ibs(S, t, e, grid, G); I0, _ = ibs(Snull, t, e, grid, G)
        p60 = 1 - S[:, 59]
        dec = calib_deciles(p60, t, e, 60.0)
        ici = float(np.sum(np.abs(dec[:, 0] - dec[:, 1]) * dec[:, 2]) / dec[:, 2].sum())
        row = dict(endpoint=ep, setting="cross-fitted recalibration on METABRIC (10 folds)",
                   harrell=concordance_index(t, -lp, e), IBS_0_120=I, IPA=1 - I / I0,
                   ICI60=ici, OE60=(1 - km_at(t, e, 60.0)) / p60.mean(),
                   slope_raw=float(cox_fit((lp - lp.mean()) / lp.std(), t, e).params_["lp"]))
        ext.append(row)
        # (b) transported calibration (OS only): baseline hazard and slope from TCGA-BRCA OOF predictions
        if ep == "os":
            tb, eb, fb = load_split("BRCA")
            lpb = load_risk(MODELS["SE-BioPath, no report"], "BRCA", len(tb))
            mb = cox_fit(lpb, tb, eb)
            St = mb.predict_survival_function(pd.DataFrame(dict(lp=lp)), times=grid).values.T
            It, _ = ibs(St, t, e, grid, G)
            pt = 1 - St[:, 59]
            dect = calib_deciles(pt, t, e, 60.0)
            ext.append(dict(endpoint=ep, setting="transported from TCGA-BRCA (no METABRIC fitting)",
                            harrell=concordance_index(t, -lp, e), IBS_0_120=It, IPA=1 - It / I0,
                            ICI60=float(np.sum(np.abs(dect[:, 0] - dect[:, 1]) * dect[:, 2]) / dect[:, 2].sum()),
                            OE60=(1 - km_at(t, e, 60.0)) / pt.mean(), slope_raw=np.nan))
        # (c) decision curve at 5 years, clinical vs clinical + frozen SE-BioPath score (cross-fitted)
        from scipy import stats
        zc, zo = stats.zscore(clin), stats.zscore(lp)

        def cf(X):
            p = np.zeros(len(t))
            for k in range(10):
                tr, te = fold != k, fold == k
                d = pd.DataFrame(X[tr], columns=[f"x{i}" for i in range(X.shape[1])]).assign(t=t[tr], e=e[tr])
                m = CoxPHFitter(penalizer=1e-4).fit(d, "t", "e")
                p[te] = 1 - m.predict_survival_function(
                    pd.DataFrame(X[te], columns=[f"x{i}" for i in range(X.shape[1])]), times=[60.0]).values[0]
            return p
        pc, pco = cf(zc[:, None]), cf(np.c_[zc, zo])
        th = np.linspace(0.02, 0.5, 40)

        def nb(p):
            o = []
            for q in th:
                hi = p >= q
                if hi.sum() == 0:
                    o.append(0.0); continue
                s = km_at(t[hi], e[hi], 60.0)
                o.append((1 - s) * hi.mean() - s * hi.mean() * q / (1 - q))
            return np.array(o)
        s_all = km_at(t, e, 60.0)
        nbc, nbco = nb(pc), nb(pco)
        ax = axd[j]
        ax.plot(th, nbco, color="#1f5fa8", lw=2, label="clinical + network (33 types, no report)")
        ax.plot(th, nbc, color="#8c8c8c", lw=2, label="clinical only")
        ax.plot(th, (1 - s_all) - s_all * th / (1 - th), color="#bdbdbd", ls="--", lw=1, label="treat all")
        ax.axhline(0, color="#555555", lw=0.8)
        ax.set_ylim(-0.02, max(nbco.max(), nbc.max()) * 1.15)
        ax.set_title(f"METABRIC, {'overall' if ep == 'os' else 'breast-cancer-specific'} survival", fontsize=9)
        ax.set_xlabel("threshold probability (5-year death)", fontsize=8); ax.set_ylabel("net benefit", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.legend(frameon=False, fontsize=6.5)
        msk = (th >= 0.05) & (th <= 0.4)
        ext[-1 if ep == "dss" else -2].update(DCA_mean_gain_5_40=float(np.mean(nbco[msk] - nbc[msk])))
    figd.tight_layout(); figd.savefig(OUT / "fig_dca_metabric_final.png", dpi=220); plt.close(figd)
    pd.DataFrame(ext).to_csv(OUT / "review2_metabric.csv", index=False)
    print(pd.DataFrame(ext).round(4).to_string())


if __name__ == "__main__":
    main()
