"""Statistics for the enriched clinical block (clinx_ridge.py). Hierarchical bootstrap as in the article."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import review_stats as RS
from review2_stats import build_oof
RS.B = 1000
R = Path("../results/REV2_CLINX")
names = ["clin", "clin_x", "clin_rep_expr", "clin_rep_expr_x", "full", "full_x"]
for n in names:
    assert build_oof(R / f"ridge_{n}")
    RS.SRC[n] = (lambda d: lambda c: d / "P1" / f"{c}.json")(R / f"ridge_{n}")
    for c in RS.COHORTS: RS.CACHE[(n, c)] = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float)
    F = [json.load(open(R / f"ridge_{n}" / f"fold{f}.json")) for f in range(5)]
    m = np.mean([np.mean([fo["variants"]["P1"][c]["cindex"] for fo in F]) for c in RS.COHORTS])
    print(f"{n:18s} mean C {m:.4f}  inner {np.mean([fo['inner_best'] for fo in F]):.4f}", flush=True)
for c in RS.COHORTS: RS.CACHE[("T3 (final)", c)] = np.array(json.load(open(RS.SRC["T3 (final)"](c)))["oof_risk"], float)
data = {c: RS.load(c) for c in RS.COHORTS}; rng = np.random.default_rng(0); rows = []; per_rows = []
for a, b in [("clin_x", "clin"), ("clin_rep_expr_x", "clin_rep_expr"), ("full_x", "full"), ("clin_rep_expr_x", "T3 (final)")]:
    obs, bt, per = RS.compare(a, b, data, rng)
    for j, met in enumerate(["Harrell C", "Uno C (60 mo)", "AUC 36 mo", "AUC 60 mo"]):
        x = bt[:, j][~np.isnan(bt[:, j])]; lo, hi = np.percentile(x, [2.5, 97.5]); l9, h9 = np.percentile(x, [5, 95])
        rows.append(dict(A=a, B=b, metric=met, diff=obs[j], lo95=lo, hi95=hi, lo90=l9, hi90=h9,
                         p=float(min(1, 2 * min((x <= 0).mean(), (x >= 0).mean()))), ge=int(sum(per[c][j] >= 0 for c in RS.COHORTS))))
    per_rows.append(dict(pair=f"{a} vs {b}", **{c: round(per[c][0], 3) for c in RS.COHORTS}))
    r = rows[-4]; print(f"{a} vs {b}: {r['diff']:+.4f} [{r['lo95']:+.4f}; {r['hi95']:+.4f}] p={r['p']:.3f} {r['ge']}/12 | Uno {rows[-3]['diff']:+.4f} AUC36 {rows[-2]['diff']:+.4f}", flush=True)
pd.DataFrame(rows).to_csv("../results/report/clinx_stats.csv", index=False)
pd.DataFrame(per_rows).set_index("pair").to_csv("../results/report/clinx_percohort.csv")
