"""Exploratory contrasts added in revision 17 (OS, seed 2024, hierarchical patient bootstrap of review_stats.compare):
 - network without alterations vs ridge without alterations (each family with its inner-CV-selected inputs)
 - pooling under identical conditions for the ridge model (12 cohorts pooled vs per cohort, clinical + expression + alterations, no report)
 - report beyond the clinical fields it completes (ridge without alterations)
-> ../results/report/rev17_contrasts.csv (keys R17.*)"""
import json, sys
import numpy as np, pandas as pd
import review_stats as RS
R = RS.R
def p1(d): return lambda c: R / d / "P1" / f"{c}.json"
RS.SRC.update({"NetNoalt": p1("REV2_ABL33/M_clinrep_expr"), "RidgeNoalt": p1("REV2_POOLED_MOD/ridge_clin_rep_expr"),
               "RidgeClinExpr": p1("REV2_POOLED_MOD/ridge_clin_expr"), "RidgeClinG": p1("REV2_POOLED_MOD/ridge_clin_g_expr"),
               "RidgeClinOv": p1("REV2_POOLED_MOD/ridge_clin_ov_expr"),
               "Pool12lin": p1("BENCH/pooled12_norep"), "PerCohortLin": p1("BENCH/percohort_norep")})
pairs = [("NetNoalt", "RidgeNoalt"), ("T3 (final)", "RidgeNoalt"),
         ("Pool12lin", "PerCohortLin"),
         ("RidgeClinG", "RidgeClinExpr"), ("RidgeClinOv", "RidgeClinExpr"), ("RidgeNoalt", "RidgeClinExpr"),
         ("RidgeNoalt", "RidgeClinG"), ("RidgeNoalt", "RidgeClinOv")]
def assemble(d):   # fold files -> P1/<cohort>.json (out-of-fold risks in cohort order)
    d = R / d
    if (d / "P1").exists() or not (d / "fold4.json").exists():
        return
    (d / "P1").mkdir()
    F = [json.load(open(d / f"fold{f}.json"))["variants"]["P1"] for f in range(5)]
    for c in RS.COHORTS:
        n = sum(len(F[f][c]["test_idx"]) for f in range(5)); r = np.full(n, np.nan)
        for f in range(5):
            r[np.array(F[f][c]["test_idx"])] = F[f][c]["risk"]
        json.dump(dict(cohort=c, oof_risk=r.tolist()), open(d / "P1" / f"{c}.json", "w"))
for d in ["BENCH/pooled12_norep", "BENCH/percohort_norep"]:
    assemble(d)
pairs = [p for p in pairs if all(RS.SRC[n](c).exists() for n in p for c in RS.COHORTS)]
data = {c: RS.load(c) for c in RS.COHORTS}
from lifelines.utils import concordance_index
rows = []
names = sorted(set(n for p in pairs for n in p))
for n in names:
    cs = []
    for c in RS.COHORTS:
        t, e, folds = data[c]; r = np.array(json.load(open(RS.SRC[n](c)))["oof_risk"], float); RS.CACHE[(n, c)] = r
        cs.append(np.mean([concordance_index(t[f], -r[f], e[f]) for f in folds]))
    rows.append(dict(key=f"R17.C.{n}", value=float(np.mean(cs))))
for a, b in pairs:
    obs, bt, per = RS.compare(a, b, data, np.random.default_rng(0)); bj = bt[:, 0]
    rows.append(dict(key=f"R17.{a}-{b}", value=float(obs[0]), lo95=np.percentile(bj, 2.5), hi95=np.percentile(bj, 97.5),
                     lo90=np.percentile(bj, 5), hi90=np.percentile(bj, 95), p=2 * min((bj <= 0).mean(), (bj >= 0).mean()),
                     ge=int(sum(per[c][0] >= 0 for c in RS.COHORTS))))
df = pd.DataFrame(rows); df.to_csv(R / "report" / "rev17_contrasts.csv", index=False); print(df.round(4).to_string())
