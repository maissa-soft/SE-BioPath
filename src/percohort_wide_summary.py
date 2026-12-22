"""Summary of the widened-grid per-cohort baselines -> ../results/report/percohort_wide_summary.csv (key,value)."""
import json
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
import results_registry as RR
L = RR.labels("os"); C = RR.COH; R = "../results/"
P = {"agestage": "{c}/CoxPH_age+stage+grade.json"}
for m, f in [("clin", "CoxPH_clinical"), ("clin_r1", "CoxPH_clinical_+_R1"), ("coxnet", "CoxNet_multimodal"), ("coxnet_r1r2", "CoxNet_multimodal_+_R1_+_R2")]:
    P[m] = "TXT33/baselines/{c}/" + f + ".json"; P[m + "_w"] = "TXT33/baselines_wide/{c}/" + f + ".json"
def mc(p):
    out = []
    for c in C:
        t, e, folds = L[c]; r = np.array(json.load(open(R + p.format(c=c)))["oof_risk"], float)
        out.append(np.mean([concordance_index(t[i], -r[i], e[i]) for i in folds]))
    return np.array(out)
V = {m: mc(p) for m, p in P.items()}
rows = [(f"PCW.C.{m}", float(v.mean())) for m, v in V.items()]
rows.append(("PCW.C.best9", float(np.max(list(V.values()), 0).mean())))
pen = pd.read_csv("../results/report/percohort_penalties.csv")
for m, k in [("CoxPH clinical", "clin"), ("CoxPH clinical + R1", "clin_r1"), ("CoxNet multimodal", "coxnet"), ("CoxNet multimodal + R1 + R2", "coxnet_r1r2")]:
    q = pen[pen.model == m]; rows += [(f"PCW.origbound.{k}", int(q.orig_at_bound.sum())), (f"PCW.widebound.{k}", int(q.wide_at_bound.sum()))]
rows.append(("PCW.n", int(len(pen) / 4)))
ridge = [v for f in range(5) for v in json.load(open(R + f"BENCH/percohort_ridge/fold{f}.json"))["info"].values()]
old = [v for f in range(5) for v in json.load(open(R + f"BENCH/percohort_ridge_grid1to300/fold{f}.json"))["info"].values()]
rows += [("PCW.ridge.oldlow", sum(x == 1 for x in old)), ("PCW.ridge.oldhigh", sum(x == 300 for x in old)),
         ("PCW.ridge.newlow", sum(x == 0.003 for x in ridge)), ("PCW.ridge.newhigh", sum(x == 1000 for x in ridge)),
         ("PCW.ridge.oldC", float(np.mean([np.mean([v["cindex"] for v in json.load(open(R + f"BENCH/percohort_ridge_grid1to300/fold{f}.json"))["variants"]["P1"].values()]) for f in range(5)])))]
pd.DataFrame(rows, columns=["key", "value"]).to_csv("../results/report/percohort_wide_summary.csv", index=False)
print(pd.DataFrame(rows, columns=["key", "value"]).to_string())
