"""Disease-specific survival: paired comparisons of SE-BioPath (DSS training) with its comparators, on the DSS outer
folds, from the out-of-fold risks. Same procedure as splits_stats.py (patients resampled within each test fold,
1000 replicates, seed 0). "best baseline": per cohort, the best of Cox age + stage (+ grade), ridge clinical Cox and
CoxNet by mean test C (as for H1; this choice favours the baselines).
Output: ../results/report/dss_stats.csv
"""
import json

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

import results_registry as RR

R = RR.R
C = RR.COH
PER = RR.PERC["dss"]


def risk(m, c, n):
    r = np.array([np.nan if x is None else x for x in json.load(open(R / PER[m].format(c=c)))["oof_risk"]], float)
    return r[:n]


def main():
    LAB = RR.labels("dss")
    risks = {m: {c: risk(m, c, len(LAB[c][0])) for c in C} for m in ["final", "norep", "ridge", "agestage", "clin", "coxnet", "clin_r1", "coxnet_r1r2", "clin_orig", "coxnet_orig", "clin_r1_orig", "coxnet_r1r2_orig"]}
    meanc = {m: {c: np.mean([concordance_index(LAB[c][0][i], -risks[m][c][i], LAB[c][1][i]) for i in LAB[c][2]]) for c in C}
             for m in ["agestage", "clin", "coxnet", "clin_r1", "coxnet_r1r2", "clin_orig", "coxnet_orig", "clin_r1_orig", "coxnet_r1r2_orig"]}
    best = {c: max(["agestage", "clin", "coxnet", "clin_r1", "coxnet_r1r2"], key=lambda m: meanc[m][c]) for c in C}
    risks["best"] = {c: risks[best[c]][c] for c in C}
    best9 = {c: max(list(meanc), key=lambda m: meanc[m][c]) for c in C}
    risks["best9"] = {c: risks[best9[c]][c] for c in C}
    rows = []
    for b, lab in [("norep", "Final vs no report"), ("ridge", "Final vs pooled ridge"), ("coxnet", "Final vs CoxNet"),
                   ("best", "Final vs best per-cohort baseline"), ("best9", "Final vs best of nine per-cohort models")]:
        rng = np.random.default_rng(0)

        def diff(boot):
            ds = []
            for c in C:
                t, e, folds = LAB[c]; per = []
                for f in folds:
                    i = f[rng.integers(0, len(f), len(f))] if boot else f
                    try:
                        per.append(concordance_index(t[i], -risks["final"][c][i], e[i]) - concordance_index(t[i], -risks[b][c][i], e[i]))
                    except ZeroDivisionError:
                        per.append(np.nan)
                ds.append(np.nanmean(per))
            return np.array(ds)
        obs = diff(False); bt = np.array([np.nanmean(diff(True)) for _ in range(1000)])
        lo, hi = np.percentile(bt, [2.5, 97.5]); l9, h9 = np.percentile(bt, [5, 95])
        p = float(min(1, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))
        rows.append(dict(comparison=lab, diff=obs.mean(), lo95=lo, hi95=hi, lo90=l9, hi90=h9, p=p, ge=int((obs >= 0).sum())))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(R / "report" / "dss_stats.csv", index=False)


if __name__ == "__main__":
    main()
