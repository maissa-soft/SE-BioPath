"""Per-cohort significance (12 cohorts, OS and DSS): SE-BioPath vs four comparators, paired bootstrap of
patients within outer test folds (500 replicates), Holm correction over the 12 cohorts of each comparison."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
import review_stats as RS
from review2_stats import build_oof
from brca_stats import boot, risk
import brca_stats; brca_stats.B = 500
R = Path("../results")
def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj
rows = []
import sys
EPS = [a for a in sys.argv[1:] if not a.startswith("--")] or ["OS", "DSS"]
for ep in EPS:
    if ep == "OS":
        lab = {c: RS.load(c) for c in RS.COHORTS}; lab = {c: (v[0], v[1], v[2]) for c, v in lab.items()}
        M = {"SE": "TXT33/T3/P1/{c}.json", "no report": "PRE33/P1/{c}.json", "pooled ridge": "POOLED/ridge_33/P1/{c}.json",
             "clinical Cox": "TXT33/baselines/{c}/CoxPH_clinical.json", "CoxNet+R1+R2": "TXT33/baselines/{c}/CoxNet_multimodal_+_R1_+_R2.json"}
    else:
        from review2_linear import setup
        data, jf, F = setup("dss")
        lab = {c: (data[c]["labels"].os_time.values.astype(float), data[c]["labels"].os_event.values.astype(bool), [F[c][f][1] for f in range(5)]) for c in RS.COHORTS}
        M = {"SE": "TXT33_DSS/T3/P1/{c}.json", "no report": "PRE33_DSS/P1/{c}.json", "pooled ridge": "POOLED_DSS/ridge_33/P1/{c}.json",
             "clinical Cox": "TXT33_DSS/baselines/{c}/CoxPH_clinical.json", "CoxNet+R1+R2": "TXT33_DSS/baselines/{c}/CoxNet_multimodal_+_R1_+_R2.json"}
    for comp in (["pooled ridge"] if ep == "DSS" and "--ridge-only" in sys.argv else ["clinical Cox", "CoxNet+R1+R2", "no report", "pooled ridge"]):
        part = []
        for c in RS.COHORTS:
            t, e, folds = lab[c]
            a, b, d, lo, hi, p = boot(t, e, folds, risk(R / M["SE"].format(c=c)), risk(R / M[comp].format(c=c)))
            part.append(dict(endpoint=ep, comparator=comp, cohort=c, C_SE=a, C_comp=b, diff=d, lo95=lo, hi95=hi, p=p))
        for r, ph in zip(part, holm([r["p"] for r in part])): r["p_holm"] = ph
        rows += part
        print(ep, comp, " ".join(f"{r['cohort']}:{r['diff']:+.3f}{'*' if r['p_holm']<0.05 else ('.' if r['p']<0.05 else '')}" for r in part), flush=True)
pd.DataFrame(rows).round(4).to_csv("../results/report/percohort_stats_" + "_".join(EPS) + ("_ridge" if "--ridge-only" in sys.argv else "") + ".csv", index=False)
