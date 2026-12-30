"""Paired comparisons for the benchmark (revision 3): outer-fold seed 2024, same procedure as splits_stats.py
(Harrell's C per test fold, mean over folds then cohorts; patients resampled within each test fold, 1000 replicates,
seed 0; 95% CI; 90% CI for TOST +/-0.01). Runs are read from their fold files; per-cohort baselines from the
baselines fold files written by txt33.py. "best" = per cohort, the per-cohort baseline with the highest mean test C
(favours the baselines, as H1).
Output: ../results/report/bench_stats.csv (key, endpoint, A, B, diff, lo95, hi95, lo90, hi90, p, ge, verdict)
        ../results/report/bench_meanc.csv (endpoint, run, cohort, C)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fastc import cindex

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
BASE = ["CoxPH clinical", "CoxPH clinical + R1", "CoxNet multimodal", "CoxNet multimodal + R1 + R2"]
RUNS = {
    "os": {"T3": "TXT33/T3", "ridge_full_ref": "POOLED/ridge_33", "ridge_noalt_ref": "REV2_CLINX/ridge_clin_rep_expr",
           **{m: f"BENCH/{m}" for m in ["ridge_altpw", "ridge_pw", "ridge_pw_altpw", "block_ridge", "coxboost", "percohort_ridge"]},
           **{f"BASE:{b}": "TXT33/baselines_wide" for b in BASE}},
    "pfs": {"T3": "TXT33_PFS/T3", **{m: f"BENCH_PFS/{m}" for m in ["ridge_full", "ridge_noalt", "ridge_norep"]},
            **{f"BASE:{b}": "TXT33_PFS/baselines_wide" for b in BASE}},
}
PAIRS = {
    "os": [("T3", m, f"SE-BioPath vs {m}") for m in ["ridge_altpw", "ridge_pw", "ridge_pw_altpw", "block_ridge", "coxboost", "percohort_ridge"]]
    + [("ridge_altpw", "ridge_noalt_ref", "Alterations by pathway in the ridge (with - without)"),
       ("ridge_pw_altpw", "ridge_pw", "Alterations by pathway in the pathway-score ridge (with - without)"),
       ("ridge_noalt_ref", "percohort_ridge", "Pooling for the ridge (pooled - per cohort, same inputs)"),
       ("ridge_noalt_ref", "ridge_pw", "Expression PCA tokens vs pathway scores (ridge)"),
       ("ridge_noalt_ref", "BASE:CoxNet multimodal + R1 + R2", "Pooled ridge without alterations vs per-cohort CoxNet + R1 + R2")],
    "pfs": [("T3", "ridge_full", "SE-BioPath vs pooled ridge"), ("T3", "ridge_noalt", "SE-BioPath vs pooled ridge without alterations"),
            ("T3", "best", "SE-BioPath vs best per-cohort baseline"), ("T3", "BASE:CoxNet multimodal", "SE-BioPath vs CoxNet"),
            ("ridge_full", "ridge_norep", "Report in the pooled ridge (with - without)"),
            ("ridge_full", "ridge_noalt", "Alterations in the pooled ridge (with - without)")],
}


def labels(ep):
    base = R if ep == "os" else Path(f"../results_{ep.upper()}")
    out = {}
    for c in C:
        s = json.load(open(base / c / "_split.json"))
        out[c] = (np.array(s["time"], float), np.array(s["event"], bool), [np.sort(np.array(f)) for f in s["folds"]])
    return out


def load(ep, key):
    d = R / RUNS[ep][key]
    if not (d / "fold4.json").exists():
        return None
    out = {c: [] for c in C}
    for f in range(5):
        J = json.load(open(d / f"fold{f}.json"))
        for c in C:
            if key.startswith("BASE:"):
                ix, r = np.array(J[c]["test_idx"]), np.array(J[c]["risks"][key[5:]], float)
            else:
                v = J["variants"]["P1"][c]; ix, r = np.array(v["test_idx"]), np.array(v["risk"], float)
            o = np.argsort(ix); out[c].append((ix[o], r[o]))
    return out


def main():
    rows, mc = [], []
    for ep in RUNS:
        L = labels(ep)
        runs = {k: load(ep, k) for k in RUNS[ep]}
        runs = {k: v for k, v in runs.items() if v is not None}
        for k, v in runs.items():
            for c in C:
                t, e, folds = L[c]
                assert all(np.array_equal(ix, folds[f]) for f, (ix, _) in enumerate(v[c])), (ep, k, c)
                mc.append(dict(endpoint=ep, run=k, cohort=c, C=np.mean([cindex(t[ix], r, e[ix]) for ix, r in v[c]])))
        M = pd.DataFrame(mc); M = M[M.endpoint == ep]
        bases = [k for k in runs if k.startswith("BASE:")]
        if bases:
            best = {c: max(bases, key=lambda b: float(M[(M.run == b) & (M.cohort == c)].C.iloc[0])) for c in C}
            runs["best"] = {c: runs[best[c]][c] for c in C}
            for c in C:
                mc.append(dict(endpoint=ep, run="best", cohort=c, C=float(M[(M.run == best[c]) & (M.cohort == c)].C.iloc[0])))
        for a, b, lab in PAIRS[ep]:
            if a not in runs or b not in runs:
                print("missing", ep, a, b); continue
            A, B = runs[a], runs[b]; rng = np.random.default_rng(0)

            def diff(boot):
                ds = []
                for c in C:
                    t, e, _ = L[c]; per = []
                    for (ix, ra), (_, rb) in zip(A[c], B[c]):
                        k = rng.integers(0, len(ix), len(ix)) if boot else np.arange(len(ix))
                        try:
                            per.append(cindex(t[ix[k]], ra[k], e[ix[k]]) - cindex(t[ix[k]], rb[k], e[ix[k]]))
                        except ZeroDivisionError:
                            per.append(np.nan)
                    ds.append(np.nanmean(per))
                return np.array(ds)
            obs = diff(False); bt = np.array([np.nanmean(diff(True)) for _ in range(1000)])
            lo, hi = np.percentile(bt, [2.5, 97.5]); l9, h9 = np.percentile(bt, [5, 95])
            p = float(min(1, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))
            verdict = "superior" if lo > 0 else "inferior" if hi < 0 else "equivalent" if (l9 > -0.01 and h9 < 0.01) else "inconclusive"
            rows.append(dict(key=lab, endpoint=ep, A=a, B=b, diff=obs.mean(), lo95=lo, hi95=hi, lo90=l9, hi90=h9, p=p,
                             ge=int((obs >= 0).sum()), verdict=verdict))
            print(ep, lab, f"{obs.mean():+.4f} [{lo:+.4f};{hi:+.4f}] p={p:.3f} {verdict}", flush=True)
    pd.DataFrame(rows).to_csv(R / "report" / "bench_stats.csv", index=False)
    pd.DataFrame(mc).to_csv(R / "report" / "bench_meanc.csv", index=False)


if __name__ == "__main__":
    main()
