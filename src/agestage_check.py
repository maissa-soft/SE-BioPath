"""Per-cohort clinical Cox re-specified: age + ordinal stage (I-IV), no grade; and stage alone.
Same outer folds as all models (seed 2024); training-fold median imputation; light ridge (alpha 0.01) for stability.
Writes ../results/AGESTAGE2/<model>/P1/<cohort>.json and a summary csv."""
import json, pickle
from pathlib import Path
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
R = Path("../results"); COH = ["BRCA","UCEC","CESC","OV","HNSC","LUSC","SKCM","BLCA","LUAD","STAD","LIHC","COADREAD"]
out = R / "AGESTAGE2"; rows = []
for c in COH:
    d = pickle.load(open(f"../data/processed/{c}.pkl", "rb")); s = json.load(open(R / c / "_split.json"))
    assert list(d["patients"]) == list(s["patients"])
    t, e = np.array(s["time"], float), np.array(s["event"], bool)
    cl = d["clin"]
    for name, cols in [("age_stage", ["age", "stage"]), ("stage", ["stage"])]:
        X = np.column_stack([pd.to_numeric(cl[k], errors="coerce").values if k in cl else np.full(len(t), np.nan) for k in cols]).astype(float)
        r = np.full(len(t), np.nan); cs = []
        for f in s["folds"]:
            te = np.array(f); tr = np.setdiff1d(np.arange(len(t)), te)
            med = np.nanmedian(X[tr], 0); Xi = np.where(np.isnan(X), med, X); mu, sd = Xi[tr].mean(0), Xi[tr].std(0) + 1e-9; Z = (Xi - mu) / sd
            m = CoxPHSurvivalAnalysis(alpha=0.01).fit(Z[tr], Surv.from_arrays(e[tr], t[tr]))
            r[te] = m.predict(Z[te]); cs.append(concordance_index(t[te], -r[te], e[te]))
        (out / name / "P1").mkdir(parents=True, exist_ok=True)
        json.dump(dict(cohort=c, oof_risk=r.tolist()), open(out / name / "P1" / f"{c}.json", "w"))
        rows.append(dict(cohort=c, model=name, C=np.mean(cs), sd=np.std(cs)))
    old = json.load(open(R / c / "CoxPH_age+stage+grade.json"))
    rows.append(dict(cohort=c, model="age_stage_grade (old)", C=old["mean"], sd=old["std"]))
df = pd.DataFrame(rows); p = df.pivot(index="cohort", columns="model", values="C").loc[COH]
p.loc["Mean"] = p.mean(); print(p.round(3).to_string()); df.to_csv(R / "report" / "agestage2.csv", index=False)
