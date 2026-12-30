"""13 - TCGA nested-CV summary for the DSS endpoint (same protocol, same folds logic), incl. the rank ensemble."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy import stats

from analyze import nadeau_bengio

R = Path("../results")
rows = []
for c in ["BRCA", "UCEC", "CESC", "OV"]:
    s = json.load(open(R / "results_DSS" / c / "_split.json")) if False else json.load(open(Path("../results_DSS") / c / "_split.json"))
    t, e = np.array(s["time"]), np.array(s["event"])
    res = {}
    for f in ["CoxPH_age+stage+grade", "CoxPH_clinical", "CoxNet_multimodal"]:
        r = json.load(open(Path("../results_DSS") / c / f"{f}.json")); res[r["model"]] = r
    j = json.load(open(R / "JOINT_DSS_linclin" / f"{c}.json")); res["SE-BioPath joint (linear clinical)"] = j
    ra, rb = np.array(j["oof_risk"]), np.array(res["CoxNet multimodal"]["oof_risk"])
    cis = []
    for te in s["folds"]:
        te = np.array(te); rk = stats.rankdata(ra[te]) + stats.rankdata(rb[te])
        cis.append(concordance_index(t[te], -rk, e[te]))
    res["Ensemble joint + CoxNet"] = dict(folds=[dict(cindex=x) for x in cis])
    n = len(t)
    best_b = max(["CoxPH age+stage+grade", "CoxPH clinical", "CoxNet multimodal"],
                 key=lambda k: np.mean([f["cindex"] for f in res[k]["folds"]]))
    for k, r in res.items():
        fc = np.array([f["cindex"] for f in r["folds"]])
        row = dict(cohort=c, model=k, mean=fc.mean(), sd=fc.std(ddof=1), events=int(e.sum()), n=n)
        if k not in ("CoxPH age+stage+grade", "CoxPH clinical", "CoxNet multimodal"):
            fb = np.array([f["cindex"] for f in res[best_b]["folds"]])
            d, p = nadeau_bengio(fc - fb, n * 0.8, n * 0.2)
            row.update(vs=best_b, delta=d, p_nb=p)
        rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(R / "report" / "dss_tcga_summary.csv", index=False)
print(df.round(3).to_string())
