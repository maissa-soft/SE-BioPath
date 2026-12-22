"""Pooling under identical conditions for the ridge model WITHOUT alterations (clinical + expression, no report,
12 cohorts pooled vs per cohort; OS, seed 2024). Appends keys R17.* to ../results/report/rev17_contrasts.csv."""
import json
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
import review_stats as RS
from rev17_assemble import assemble
R = RS.R
for d in ["BENCH/pooled12_noalt_norep", "BENCH/percohort_noalt_norep"]:
    assemble(R / d, RS.COHORTS)
RS.SRC["Pool12linNoalt"] = lambda c: R / "BENCH/pooled12_noalt_norep/P1" / f"{c}.json"
RS.SRC["PerCohortLinNoalt"] = lambda c: R / "BENCH/percohort_noalt_norep/P1" / f"{c}.json"
data = {c: RS.load(c) for c in RS.COHORTS}
rows = []
for n in ["Pool12linNoalt", "PerCohortLinNoalt"]:
    cs = []
    for c in RS.COHORTS:
        t, e, folds = data[c]; r = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float); RS.CACHE[(n, c)] = r
        cs.append(np.mean([concordance_index(t[f], -r[f], e[f]) for f in folds]))
    rows.append(dict(key=f"R17.C.{n}", value=float(np.mean(cs))))
obs, bt, per = RS.compare("Pool12linNoalt", "PerCohortLinNoalt", data, np.random.default_rng(0)); bj = bt[:, 0]
rows.append(dict(key="R17.Pool12linNoalt-PerCohortLinNoalt", value=float(obs[0]), lo95=np.percentile(bj, 2.5), hi95=np.percentile(bj, 97.5),
                 lo90=np.percentile(bj, 5), hi90=np.percentile(bj, 95), p=2 * min((bj <= 0).mean(), (bj >= 0).mean()),
                 ge=int(sum(per[c][0] >= 0 for c in RS.COHORTS))))
f = R / "report" / "rev17_contrasts.csv"; old = pd.read_csv(f); new = pd.DataFrame(rows)
pd.concat([old[~old.key.isin(new.key)], new]).to_csv(f, index=False); print(new.round(4).to_string())
