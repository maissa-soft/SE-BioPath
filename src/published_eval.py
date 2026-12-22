"""Pooled published architectures (main split) against the network and the ridge models: mean C and hierarchical
patient bootstrap (review_stats.compare). -> ../results/report/published_eval.csv (keys PUB.*)"""
import json
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
import review_stats as RS
R = RS.R
ARCH = {"pasnet": "Cox-PASNet", "snn": "SNN", "multisurv": "MultiSurv"}
for a in ARCH:
    RS.SRC[a] = (lambda a: lambda c: R / "PUBLISHED" / a / "P1" / f"{c}.json")(a)
RS.SRC["RidgeNoalt"] = lambda c: R / "REV2_POOLED_MOD/ridge_clin_rep_expr/P1" / f"{c}.json"
data = {c: RS.load(c) for c in RS.COHORTS}
for n in list(ARCH) + ["T3 (final)", "Pooled ridge 33", "RidgeNoalt"]:
    for c in RS.COHORTS:
        RS.CACHE[(n, c)] = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float)
rows = []
for a in ARCH:
    cs = []
    for c in RS.COHORTS:
        t, e, folds = data[c]; r = RS.CACHE[(a, c)]
        cs.append(np.mean([concordance_index(t[f], -r[f], e[f]) for f in folds]))
    rows.append(dict(key=f"PUB.C.{a}", value=float(np.mean(cs))))
    for b, nm in [("T3 (final)", "net"), ("Pooled ridge 33", "ridge"), ("RidgeNoalt", "noalt")]:
        x, y = ("T3 (final)", a) if nm == "net" else (a, b)    # net: network - arch; others: arch - ridge
        obs, bt, per = RS.compare(x, y, data, np.random.default_rng(0)); bj = bt[:, 0]
        rows.append(dict(key=f"PUB.{a}.{nm}", value=float(obs[0]), lo95=np.percentile(bj, 2.5), hi95=np.percentile(bj, 97.5),
                         p=2 * min((bj <= 0).mean(), (bj >= 0).mean()), ge=int(sum(per[c][0] >= 0 for c in RS.COHORTS))))
df = pd.DataFrame(rows); df.to_csv(R / "report" / "published_eval.csv", index=False); print(df.round(4).to_string())
