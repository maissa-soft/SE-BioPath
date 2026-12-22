"""
Review analyses on out-of-fold predictions (no retraining):
  * paired difference A - B over the 12 cohorts, hierarchical bootstrap (cohorts fixed, folds fixed, patients resampled
    within test folds) -> 95% CI (superiority) and 90% CI (TOST equivalence with an a-priori margin of +/-0.01 C)
  * metrics: Harrell's C (fold mean), Uno's C truncated at tau = 60 months, cumulative/dynamic AUC at 36 and 60 months
    (IPCW estimated on the training part of each fold)
Verdict: "superior"/"inferior" if the 95% CI excludes 0; "equivalent" if the 90% CI lies in (-delta, delta);
otherwise "inconclusive".
Usage: python review_stats.py --set main|ablations|pooled  -> ../results/report/review_<set>.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_ipcw, cumulative_dynamic_auc
from sksurv.util import Surv

R = Path("../results")
COHORTS = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
DELTA, B, TAU, TIMES = 0.01, 1000, 60.0, (36.0, 60.0)

SRC = {   # name -> function(cohort) -> path of a JSON with "oof_risk"
    "T3 (final)": lambda c: R / "TXT33/T3/P1" / f"{c}.json",
    "T0 no report": lambda c: R / "PRE33/P1" / f"{c}.json",
    "T1 R1": lambda c: R / "TXT33/T1/P1" / f"{c}.json",
    "T2 R2": lambda c: R / "TXT33/T2/P1" / f"{c}.json",
    "T4 R1+LM": lambda c: R / "TXT33/T4/P1" / f"{c}.json",
    "T5 R1+R2+LM": lambda c: R / "TXT33/T5/P1" / f"{c}.json",
    "T6 R1+R1x+R2": lambda c: R / "TXT33/T6/P1" / f"{c}.json",
    "T3N no clinical": lambda c: R / "TXT33/T3N/P1" / f"{c}.json",
    "Joint 12 types (V2)": lambda c: R / "EXT12/V2" / f"{c}.json",
    "Joint 12, no conditioning (V0)": lambda c: R / "EXT12/V0" / f"{c}.json",
    "Joint 12, cohort embedding (V1)": lambda c: R / "EXT12/V1" / f"{c}.json",
    "Joint 12, V3": lambda c: R / "EXT12/V3" / f"{c}.json",
    "Joint 12, random pathways": lambda c: R / "EXT12/V2rand" / f"{c}.json",
    "Joint 33, fine-tuned (P2)": lambda c: R / "PRE33/P2" / f"{c}.json",
    "CoxNet multimodal": lambda c: R / "TXT33/baselines" / c / "CoxNet_multimodal.json",
    "CoxPH clinical": lambda c: R / "TXT33/baselines" / c / "CoxPH_clinical.json",
    "CoxPH clinical + R1": lambda c: R / "TXT33/baselines" / c / "CoxPH_clinical_+_R1.json",
    "CoxNet multimodal + R1 + R2": lambda c: R / "TXT33/baselines" / c / "CoxNet_multimodal_+_R1_+_R2.json",
    "MCAT": lambda c: R / "SOTA/mcat" / f"{c}.json",
    "SurvPath": lambda c: R / "SOTA/survpath" / f"{c}.json",
    "Per-cohort SE-BioPath": lambda c: R / c / "SE-BioPath.json",
    "Per-cohort w/o SE gate": lambda c: R / c / "Abl:_w-o_SE_(concat).json",
    "Per-cohort w/o rank loss": lambda c: R / c / "Abl:_w-o_rank_loss.json",
    "Per-cohort random pathways": lambda c: R / c / "Abl:_random_pathways.json",
    "Per-cohort single token": lambda c: R / c / "Abl:_single_flat_token.json",
    "Per-cohort MLP instead of Transformer": lambda c: R / c / "Abl:_Transformer-MLP.json",
    "Per-cohort + clinical skip": lambda c: R / c / "SE-BioPath_+_clinical_skip.json",
}
for m in ["ridge", "mlp"]:
    for ty in ["12", "33"]:
        for rep in ["", "_norep"]:
            n = f"{m}_{ty}{rep}"
            SRC[f"Pooled {m} {ty}{' no report' if rep else ''}"] = (lambda n: lambda c: R / "POOLED" / n / "P1" / f"{c}.json")(n)

for sfx in ["r1", "r2", "r1_nonoverlap", "r1_nonoverlap_r2", "strict"]:
    SRC[f"Pooled ridge 33 {sfx}"] = (lambda n: lambda c: R / "POOLED" / n / "P1" / f"{c}.json")(f"ridge_33_{sfx}")
SRC["T3 strict filter"] = lambda c: R / "TXT33_STRICT/T3/P1" / f"{c}.json"

SETS = {
    "main": [("T3 (final)", "T0 no report"), ("T3 (final)", "CoxNet multimodal"), ("T3 (final)", "CoxPH clinical + R1"),
             ("T3 (final)", "CoxNet multimodal + R1 + R2"), ("T0 no report", "Joint 12 types (V2)"),
             ("T3 (final)", "MCAT"), ("T3 (final)", "SurvPath")],
    "ablations": [("T1 R1", "T0 no report"), ("T2 R2", "T0 no report"), ("T3 (final)", "T1 R1"), ("T3 (final)", "T2 R2"),
                  ("T4 R1+LM", "T1 R1"), ("T5 R1+R2+LM", "T3 (final)"), ("T6 R1+R1x+R2", "T3 (final)"),
                  ("Joint 12 types (V2)", "Joint 12, no conditioning (V0)"), ("Joint 12 types (V2)", "Joint 12, cohort embedding (V1)"),
                  ("Joint 12, V3", "Joint 12 types (V2)"), ("Joint 12, random pathways", "Joint 12 types (V2)"),
                  ("Joint 33, fine-tuned (P2)", "T0 no report"),
                  ("Per-cohort w/o SE gate", "Per-cohort SE-BioPath"), ("Per-cohort w/o rank loss", "Per-cohort SE-BioPath"),
                  ("Per-cohort random pathways", "Per-cohort SE-BioPath"), ("Per-cohort single token", "Per-cohort SE-BioPath"),
                  ("Per-cohort MLP instead of Transformer", "Per-cohort SE-BioPath"), ("Per-cohort + clinical skip", "Per-cohort SE-BioPath")],
    "pooled": [("T3 (final)", f"Pooled {m} {ty}") for m in ["ridge", "mlp"] for ty in ["12", "33"]]
              + [(f"Pooled {m} {ty}", f"Pooled {m} {ty} no report") for m in ["ridge", "mlp"] for ty in ["12", "33"]]
              + [(f"Pooled {m} 33", f"Pooled {m} 12") for m in ["ridge", "mlp"]]
              + [("Pooled ridge 12 no report", "CoxNet multimodal"), ("Pooled ridge 12", "CoxNet multimodal + R1 + R2"),
                 ("T0 no report", "Pooled ridge 33 no report"), ("Pooled mlp 33", "Pooled ridge 33")],
    "subsets": [("Pooled ridge 33 r1", "Pooled ridge 33 no report"), ("Pooled ridge 33 r2", "Pooled ridge 33 no report"),
                ("Pooled ridge 33 r1_nonoverlap", "Pooled ridge 33 no report"), ("Pooled ridge 33 r1_nonoverlap_r2", "Pooled ridge 33 no report"),
                ("Pooled ridge 33", "Pooled ridge 33 r1_nonoverlap_r2"), ("Pooled ridge 33 strict", "Pooled ridge 33"),
                ("Pooled ridge 33 strict", "Pooled ridge 33 no report"), ("T3 strict filter", "T3 (final)"), ("T3 strict filter", "T0 no report")],
    "fix": [("T3 (final)", "CoxNet multimodal"), ("Pooled ridge 12 no report", "CoxNet multimodal")],
    "samefold": [("T3N no clinical", "MCAT"), ("T3N no clinical", "SurvPath")],
}


def load(c):
    s = json.load(open(R / c / "_split.json"))
    return np.array(s["time"], float), np.array(s["event"], bool), [np.array(f) for f in s["folds"]]


def metrics(t, e, r, tr, te):
    """Harrell C, Uno C (tau) and AUC(t) on one test fold; IPCW from the training part."""
    out = [concordance_index(t[te], -r[te], e[te])]
    ytr, yte = Surv.from_arrays(e[tr], t[tr]), Surv.from_arrays(e[te], t[te])
    tau = min(TAU, t[tr].max() - 1e-6, t[te].max() - 1e-6)
    try:
        out.append(concordance_index_ipcw(ytr, yte, r[te], tau=tau)[0])
    except Exception:
        out.append(np.nan)
    for h in TIMES:
        ok = (t[te].min() < h) and (h < min(t[tr].max(), t[te].max())) and (e[te] & (t[te] <= h)).sum() >= 2
        try:
            out.append(cumulative_dynamic_auc(ytr, yte, r[te], [h])[0][0] if ok else np.nan)
        except Exception:
            out.append(np.nan)
    return np.array(out)


def cohort_metric(t, e, r, folds, idx_per_fold=None):
    allidx = np.arange(len(t)); vals = []
    for k, te in enumerate(folds):
        tt = te if idx_per_fold is None else te[idx_per_fold[k]]
        tr = np.setdiff1d(allidx, te)
        vals.append(metrics(t, e, r, tr, tt))
    return np.nanmean(np.array(vals), 0)


def compare(a, b, data, rng):
    diffs, boots, per = [], [], {}
    for c in COHORTS:
        t, e, folds = data[c]
        ra = np.array(json.load(open(SRC[a](c)))["oof_risk"], float); rb = np.array(json.load(open(SRC[b](c)))["oof_risk"], float)
        d = cohort_metric(t, e, ra, folds) - cohort_metric(t, e, rb, folds)
        per[c] = d; diffs.append(d)
    obs = np.nanmean(np.array(diffs), 0)
    # hierarchical bootstrap (patients within test folds); Harrell C only for speed for the full B, Uno/AUC with B/10
    for bi in range(B):
        full = bi < B // 10
        ds = []
        for c in COHORTS:
            t, e, folds = data[c]
            ra = np.array(json.load(open(SRC[a](c)))["oof_risk"], float) if False else CACHE[(a, c)]
            rb = CACHE[(b, c)]
            ipf = [rng.integers(0, len(te), len(te)) for te in folds]
            if full:
                ds.append(cohort_metric(t, e, ra, folds, ipf) - cohort_metric(t, e, rb, folds, ipf))
            else:
                h = [concordance_index(t[te[i]], -ra[te[i]], e[te[i]]) - concordance_index(t[te[i]], -rb[te[i]], e[te[i]]) for te, i in zip(folds, ipf)]
                ds.append(np.r_[np.mean(h), [np.nan] * 3])
        boots.append(np.nanmean(np.array(ds), 0))
    return obs, np.array(boots), per


CACHE = {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", default="main"); ap.add_argument("--B", type=int, default=1000)
    a = ap.parse_args(); global B; B = a.B
    data = {c: load(c) for c in COHORTS}; rng = np.random.default_rng(0); rows = []
    for x, y in SETS[a.set]:
        if not all(SRC[n](c).exists() for n in (x, y) for c in COHORTS):
            print("missing", x, y); continue
        for n in (x, y):
            for c in COHORTS:
                CACHE[(n, c)] = np.array(json.load(open(SRC[n](c)))["oof_risk"], float)
        obs, bt, per = compare(x, y, data, rng)
        for j, met in enumerate(["Harrell C", "Uno C (60 mo)", "AUC 36 mo", "AUC 60 mo"]):
            bj = bt[:, j][~np.isnan(bt[:, j])]
            lo95, hi95 = np.percentile(bj, [2.5, 97.5]); lo90, hi90 = np.percentile(bj, [5, 95])
            verdict = "superior" if lo95 > 0 else "inferior" if hi95 < 0 else "equivalent" if (lo90 > -DELTA and hi90 < DELTA) else "inconclusive"
            wins = int(sum(per[c][j] >= 0 for c in COHORTS))
            rows.append(dict(A=x, B=y, metric=met, diff=obs[j], lo95=lo95, hi95=hi95, lo90=lo90, hi90=hi90,
                             p_two_sided=float(min(1, 2 * min((bj <= 0).mean(), (bj >= 0).mean()))),
                             p_tost=float(max((bj <= -DELTA).mean(), (bj >= DELTA).mean())), verdict=verdict, cohorts_A_ge_B=wins, n_boot=len(bj)))
        r = rows[-4]; print(f"{x} vs {y}: dC={r['diff']:+.4f} [{r['lo95']:+.4f};{r['hi95']:+.4f}] 90%[{r['lo90']:+.4f};{r['hi90']:+.4f}] {r['verdict']} | "
                            + " ".join(f"{rr['metric']} {rr['diff']:+.4f} {rr['verdict']}" for rr in rows[-3:]), flush=True)
    pd.DataFrame(rows).to_csv(R / "report" / f"review_{a.set}.csv", index=False)


if __name__ == "__main__":
    main()
