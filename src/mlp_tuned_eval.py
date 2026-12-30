"""Evaluate the tuned pooled MLP (mlp_tuned.py, 20 Optuna trials per outer fold, four modalities, OS, seed 2024)
against SE-BioPath, the pooled ridge model with all inputs, the ridge model without alterations and the
epochs-only MLP, with the hierarchical patient bootstrap of review_stats.compare.
Writes ../results/report/mlptuned_eval.csv (keys MT.*)."""
import json

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

import review_stats as RS

R = RS.R
D = R / "REV2_POOLED_MOD/mlptuned_full"
RS.SRC["MLP tuned"] = lambda c: D / "P1" / f"{c}.json"
RS.SRC["Ridge noalt"] = lambda c: R / "REV2_POOLED_MOD/ridge_clin_rep_expr/P1" / f"{c}.json"
data = {c: RS.load(c) for c in RS.COHORTS}
F = [json.load(open(D / f"fold{f}.json")) for f in range(5)]
rows = [dict(key="MT.inner_best_mean", value=float(np.mean([F[f]["inner_best"] for f in range(5)])))]
for b in ["T3 (final)", "Pooled ridge 33", "Ridge noalt", "Pooled mlp 33"]:
    for n in ("MLP tuned", b):
        for c in RS.COHORTS:
            RS.CACHE[(n, c)] = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float)
    # sign: comparator minus tuned MLP for SE-BioPath (positive = SE-BioPath better), tuned MLP minus comparator otherwise
    a, z = (b, "MLP tuned") if b == "T3 (final)" else ("MLP tuned", b)
    obs, bt, per = RS.compare(a, z, data, np.random.default_rng(0))
    bj = bt[:, 0]
    rows.append(dict(key=f"MT.vs.{b}", value=float(obs[0]), lo95=np.percentile(bj, 2.5), hi95=np.percentile(bj, 97.5),
                     lo90=np.percentile(bj, 5), hi90=np.percentile(bj, 95), p=2 * min((bj <= 0).mean(), (bj >= 0).mean()),
                     ge=int(sum(per[c][0] >= 0 for c in RS.COHORTS))))
mc = []
for c in RS.COHORTS:
    t, e, folds = data[c]; r = RS.CACHE[("MLP tuned", c)]
    mc.append(np.mean([concordance_index(t[f], -r[f], e[f]) for f in folds]))
rows.append(dict(key="MT.C", value=float(np.mean(mc))))
pd.DataFrame(rows).to_csv(R / "report" / "mlptuned_eval.csv", index=False)
print(pd.DataFrame(rows).to_string())
for f in range(5):
    print(f, F[f]["info"])
