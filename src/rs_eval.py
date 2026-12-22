"""Evaluate the tuning-budget sensitivity run (rs_search.py): SE-BioPath with 10 configurations vs the published
2-configuration model T3, and vs the pooled ridge model with all inputs (same folds, OS, seed 2024).
Writes ../results/TXT33_RS/T3/P1/<cohort>.json (oof_risk) and ../results/report/rs_eval.csv."""
import json
from collections import Counter

import numpy as np
import pandas as pd

import review_stats as RS

R = RS.R
D = R / "TXT33_RS/T3"
F = [json.load(open(D / f"fold{f}.json")) for f in range(5)]
(D / "P1").mkdir(exist_ok=True)
for c in RS.COHORTS:
    n = sum(len(F[f]["variants"]["P1"][c]["test_idx"]) for f in range(5))
    r = np.full(n, np.nan)
    for f in range(5):
        v = F[f]["variants"]["P1"][c]; r[v["test_idx"]] = v["risk"]
    json.dump({"oof_risk": r.tolist()}, open(D / "P1" / f"{c}.json", "w"))
RS.SRC["T3 random search"] = lambda c: D / "P1" / f"{c}.json"
data = {c: RS.load(c) for c in RS.COHORTS}
grid = json.load(open(D.parent / "grid.json"))
chosen = [int(np.argmax([s for s, _ in F[f]["inner_scores"]])) for f in range(5)]
inner = np.array([[s for s, _ in F[f]["inner_scores"]] for f in range(5)])
rows = [dict(key="RS.chosen", value=" ".join(map(str, chosen))), dict(key="RS.n_random_chosen", value=sum(k >= 2 for k in chosen)),
        dict(key="RS.inner_best_mean", value=float(np.mean(inner.max(1)))), dict(key="RS.inner_orig_mean", value=float(np.mean(inner[:, :2].max(1))))]
for b in ["T3 (final)", "Pooled ridge 33"]:
    for n in ("T3 random search", b):
        for c in RS.COHORTS:
            RS.CACHE[(n, c)] = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float)
    obs, bt, per = RS.compare("T3 random search", b, data, np.random.default_rng(0))
    bj = bt[:, 0]
    rows.append(dict(key=f"RS.vs.{b}", value=float(obs[0]), lo95=np.percentile(bj, 2.5), hi95=np.percentile(bj, 97.5),
                     lo90=np.percentile(bj, 5), hi90=np.percentile(bj, 95), p=2 * min((bj <= 0).mean(), (bj >= 0).mean()),
                     ge=int(sum(per[c][0] >= 0 for c in RS.COHORTS))))
from lifelines.utils import concordance_index
mc = []
for c in RS.COHORTS:
    t, e, folds = data[c]; r = RS.CACHE[("T3 random search", c)]
    mc.append(np.mean([concordance_index(t[f], -r[f], e[f]) for f in folds]))
rows.append(dict(key="RS.C", value=float(np.mean(mc))))
pd.DataFrame(rows).to_csv(R / "report" / "rs_eval.csv", index=False)
print(pd.DataFrame(rows).to_string())
print("chosen configs:", chosen, [grid[k] for k in chosen])
