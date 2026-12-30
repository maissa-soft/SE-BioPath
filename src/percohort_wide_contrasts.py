"""OS contrasts of SE-BioPath against the per-cohort baselines refitted with widened penalty grids (main versions),
against the best of them per cohort (H5), and against the best of all nine fitted per-cohort models (sensitivity:
original and widened grids). Hierarchical patient bootstrap of review_stats.py (Harrell C, 1000 replicates, seed 0);
"best" is chosen per cohort on the test C, which favours the baselines.
Output: ../results/report/percohort_wide_contrasts.csv (comparison, diff, lo95, hi95, lo90, hi90, p, ge)."""
import json

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

import review_stats as RS

R = RS.R
W = {"CoxPH clinical (wide)": "CoxPH_clinical", "CoxPH clinical + R1 (wide)": "CoxPH_clinical_+_R1",
     "CoxNet multimodal (wide)": "CoxNet_multimodal", "CoxNet multimodal + R1 + R2 (wide)": "CoxNet_multimodal_+_R1_+_R2"}
for k, f in W.items():
    RS.SRC[k] = (lambda f: lambda c: R / "TXT33/baselines_wide" / c / f"{f}.json")(f)
RS.SRC["Cox age + stage"] = lambda c: R / c / "CoxPH_age+stage+grade.json"
ORIG = ["CoxPH clinical", "CoxPH clinical + R1", "CoxNet multimodal", "CoxNet multimodal + R1 + R2"]
FIVE_WIDE = ["Cox age + stage"] + list(W)
NINE = ["Cox age + stage"] + ORIG + list(W)

data = {c: RS.load(c) for c in RS.COHORTS}


def mc(name, c):
    t, e, folds = data[c]
    r = np.array(json.load(open(RS.SRC[name](c)))["oof_risk"], float)
    return np.mean([concordance_index(t[f], -r[f], e[f]) for f in folds])


for setname, cands in [("best5w", FIVE_WIDE), ("best9", NINE)]:
    best = {c: max(cands, key=lambda m: mc(m, c)) for c in RS.COHORTS}
    RS.SRC[setname] = (lambda best: lambda c: RS.SRC[best[c]](c))(best)
    print(setname, best)

rows = []
for b in list(W) + ["best5w", "best9"]:
    for n in ("T3 (final)", b):
        for c in RS.COHORTS:
            RS.CACHE[(n, c)] = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float)
    rng = np.random.default_rng(0)
    obs, bt, per = RS.compare("T3 (final)", b, data, rng)
    bj = bt[:, 0]
    rows.append(dict(comparison=f"SE-BioPath vs {b}", diff=obs[0], lo95=np.percentile(bj, 2.5), hi95=np.percentile(bj, 97.5),
                     lo90=np.percentile(bj, 5), hi90=np.percentile(bj, 95), p=2 * min((bj <= 0).mean(), (bj >= 0).mean()),
                     ge=int(sum(per[c][0] >= 0 for c in RS.COHORTS)),
                     C_b=float(np.mean([mc(b if b in RS.SRC else b, c) for c in RS.COHORTS]))))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(R / "report" / "percohort_wide_contrasts.csv", index=False)
