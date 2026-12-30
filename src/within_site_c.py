"""Report gain within tissue source sites (seed-2024 outer folds): Harrell's C restricted to the patient pairs
that share a tissue source site (TCGA barcode characters 5-7), for the final model (T3) and the model without
report (T0). Per test fold: concordant / comparable pairs pooled over sites; mean over folds, then cohorts.
Paired bootstrap of patients within test folds (1000 replicates, seed 0).
Output: ../results/report/within_site.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("../results")
C = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]


def counts(t, e, r, g):
    num = den = 0.0
    for s in np.unique(g):
        k = g == s
        if k.sum() < 2:
            continue
        tt, ee, rr = t[k], e[k], r[k]
        A = (tt[:, None] < tt[None, :]) & ee[:, None]           # i fails before j
        D = rr[:, None] - rr[None, :]
        num += (A & (D > 0)).sum() + 0.5 * (A & (D == 0)).sum(); den += A.sum()
    return num, den


def main():
    out, rng = [], np.random.default_rng(0)
    runs = {"T3": "TXT33/T3/P1/{c}.json", "T0": "PRE33/P1/{c}.json"}
    data = {}
    for c in C:
        s = json.load(open(R / c / "_split.json"))
        t, e = np.array(s["time"], float), np.array(s["event"], bool)
        g = np.array([p[5:7] for p in s["patients"]])
        folds = [np.array(f) for f in s["folds"]]
        rk = {m: np.array(json.load(open(R / v.format(c=c)))["oof_risk"], float) for m, v in runs.items()}
        data[c] = (t, e, g, folds, rk)

    def stat(boot):
        res = {m: [] for m in runs}
        for c in C:
            t, e, g, folds, rk = data[c]
            per = {m: [] for m in runs}
            for f in folds:
                i = f[rng.integers(0, len(f), len(f))] if boot else f
                for m in runs:
                    n, d = counts(t[i], e[i], rk[m][i], g[i])
                    per[m].append(n / d if d > 0 else np.nan)
            for m in runs:
                res[m].append(np.nanmean(per[m]))
        return {m: np.array(v) for m, v in res.items()}
    obs = stat(False)
    bt = np.array([(lambda s: (s["T3"] - s["T0"]).mean())(stat(True)) for _ in range(1000)])
    lo, hi = np.percentile(bt, [2.5, 97.5]); p = float(min(1, 2 * min((bt <= 0).mean(), (bt >= 0).mean())))
    out = [dict(key="WS.C.T3", value=obs["T3"].mean()), dict(key="WS.C.T0", value=obs["T0"].mean()),
           dict(key="WS.D.report", value=(obs["T3"] - obs["T0"]).mean(), lo95=lo, hi95=hi, p=p,
                ge=int(((obs["T3"] - obs["T0"]) >= 0).sum()))]
    pd.DataFrame(out).to_csv(R / "report" / "within_site.csv", index=False)
    print(pd.DataFrame(out).round(4).to_string())


if __name__ == "__main__":
    main()
