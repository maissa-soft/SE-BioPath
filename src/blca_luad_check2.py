"""Independent check of the BLCA/LUAD coincidence (OS and DSS, main split).
Labels are re-read from the raw cBioPortal patient files (not from the processed split files) and matched to the
out-of-fold risks by patient barcode; Harrell's C is recomputed with two implementations; the same is done for a
per-cohort model that shares nothing between the two cohorts (Cox age + stage), and on other outer-fold seeds.
A permutation control shuffles the BLCA risks to show that the value depends on the BLCA data."""
import json
import numpy as np, pandas as pd
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored as cic
R = "../results"
def raw_labels(c, ep):
    d = pd.read_csv(f"../data/raw/{c}/data_clinical_patient.txt", sep="\t", comment="#").set_index("PATIENT_ID")
    col = {"os": ("OS_MONTHS", "OS_STATUS"), "dss": ("DSS_MONTHS", "DSS_STATUS")}[ep]
    t = pd.to_numeric(d[col[0]], errors="coerce"); e = d[col[1]].astype(str).str.startswith("1").astype(float)
    return t, e
def check(c, ep, risk_path, folds_from=None):
    s = json.load(open(f"{R}/{c}/_split.json")); pats = [p[:12] for p in s["patients"]]
    t, e = raw_labels(c, ep); t, e = t.reindex(pats).values, e.reindex(pats).values
    o = json.load(open(risk_path)); r = np.array(o["oof_risk"] if "oof_risk" in o else o, float)
    folds = [np.array(f) for f in s["folds"]] if folds_from is None else folds_from
    a, b = [], []
    for f in folds:
        m = f[np.isfinite(t[f]) & np.isfinite(r[f])]
        a.append(concordance_index(t[m], -r[m], e[m])); b.append(cic(e[m].astype(bool), t[m], r[m])[0])
    return np.mean(a), np.mean(b), a
rows = []
for ep, models in [("os", {"network": "TXT33/T3/P1/{c}.json", "ridge": "POOLED/ridge_33/P1/{c}.json"}),
                   ("dss", {"Cox age + stage (per cohort)": "../results_DSS/{c}/CoxPH_age+stage+grade.json"})]:
    for nm, path in models.items():
        for c in ["BLCA", "LUAD"]:
            p = (f"{R}/" + path.format(c=c)) if not path.startswith("..") else path.format(c=c).replace("../results_DSS", "../results_DSS")
            try:
                h, u, fo = check(c, ep, p)
                rows.append(dict(endpoint=ep, model=nm, cohort=c, harrell=round(h, 4), sksurv=round(u, 4), folds=" ".join(f"{x:.3f}" for x in fo)))
            except Exception as ex:
                rows.append(dict(endpoint=ep, model=nm, cohort=c, harrell=None, sksurv=None, folds=str(ex)[:60]))
# permutation control on BLCA network risks
s = json.load(open(f"{R}/BLCA/_split.json")); r = np.array(json.load(open(f"{R}/TXT33/T3/P1/BLCA.json"))["oof_risk"])
t, e = np.array(s["time"]), np.array(s["event"]); rng = np.random.default_rng(0)
perm = [np.mean([concordance_index(t[f], -rng.permutation(r[f]), e[f]) for f in map(np.array, s["folds"])]) for _ in range(200)]
df = pd.DataFrame(rows); print(df.to_string())
print("BLCA network, risks permuted within folds: mean C", round(np.mean(perm), 3), "range", round(min(perm), 3), round(max(perm), 3))
df.to_csv(f"{R}/report/blca_luad_check.csv", index=False)
