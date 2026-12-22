"""22 - H1: selection bias of complete-case analyses in TCGA (incomplete vs complete patients, Cox stratified by study)."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from pretrain33 import ALL, TARGETS

rows, per = [], []
for c in ALL:
    d = pickle.load(open(f"../data/processed_full/{c}.pkl", "rb"))
    L, cl, av = d["labels"], d["clin"], d["avail"]
    inc = (av.min(1) == 0).astype(int)
    df = pd.DataFrame(dict(t=L["os_time"].values, e=L["os_event"].values, inc=inc.values, study=c,
                           age=pd.to_numeric(cl["age"], errors="coerce").values,
                           stage=pd.to_numeric(cl["stage"], errors="coerce").values if "stage" in cl else np.nan,
                           no_expr=(1 - av["expr"]).values, no_mut=(1 - av["mut"]).values))
    rows.append(df)
    per.append(dict(study=c, n=len(df), incomplete=int(inc.sum()), deaths_complete=round(df.e[df.inc == 0].mean(), 3),
                    deaths_incomplete=round(df.e[df.inc == 1].mean(), 3) if inc.sum() else np.nan,
                    fu_complete=round(df.t[df.inc == 0].median(), 1), fu_incomplete=round(df.t[df.inc == 1].median(), 1) if inc.sum() else np.nan))
D = pd.concat(rows)
for v in ["age", "stage"]:
    D[v + "_na"] = D[v].isna().astype(int)
    D[v] = D.groupby("study")[v].transform(lambda x: (x - x.mean()) / (x.std() or 1)).fillna(0)
out = {}
for name, sub, cov in [("all 32 studies", D, ["inc", "age", "age_na", "stage", "stage_na"]),
                       ("12 evaluated cohorts", D[D.study.isin(TARGETS)], ["inc", "age", "age_na", "stage", "stage_na"]),
                       ("all 32, by missing modality", D, ["no_expr", "no_mut", "age", "age_na", "stage", "stage_na"])]:
    m = CoxPHFitter(penalizer=1e-4).fit(sub[["t", "e", "study"] + cov], "t", "e", strata=["study"])
    s = m.summary.loc[[c for c in cov if c in ("inc", "no_expr", "no_mut")], ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]]
    print(f"\n{name} (n={len(sub)}, incomplete={int(sub.inc.sum())}):\n{s.round(4).to_string()}")
    out[name] = s.reset_index().to_dict("records")
pd.DataFrame(per).to_csv("../results/report/miss_h1_census.csv", index=False)
print("\n", pd.DataFrame(per).query("incomplete >= 10").to_string(index=False))
import json; json.dump(out, open("../results/report/miss_h1.json", "w"), indent=1, default=float)
