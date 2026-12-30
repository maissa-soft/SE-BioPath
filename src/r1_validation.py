"""Validation of the R1 rule-based extraction against the fields that the TCGA clinical tables record for the same
patients (legacy clinical tables; pathologic N stage of the PanCanAtlas tables). The tables were abstracted from
the same reports, so agreement measures extraction accuracy with the table as reference, not against a manual
annotation of the OCR text. Binary fields: precision, recall and F1 of 'present/positive', with coverage (share of
reference-labelled patients for whom the rule returns a value). Grade: exact agreement and Spearman correlation.
Patients of the 12 evaluated cohorts with a report. -> ../results/report/r1_validation.csv"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from text_feats import load_reports, structured, R1_NAMES
COH = ["BRCA", "UCEC", "CESC", "OV", "HNSC", "LUSC", "SKCM", "BLCA", "LUAD", "STAD", "LIHC", "COADREAD"]
rep = load_reports()
def legacy(c):
    d = pd.read_csv(f"../data/raw/legacy/{c.lower()}/data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    return d.set_index("PATIENT_ID")
def pancan(c):
    return pd.read_csv(f"../data/raw/{c}/data_clinical_patient.txt", sep="\t", comment="#", low_memory=False).set_index("PATIENT_ID")
YES = {"PRESENT": 1, "ABSENT": 0, "YES": 1, "NO": 0, "Positive": 1, "Negative": 0, "Focal": 1, "Extensive": 1,
       "No Extranodal Extension": 0, "Microscopic Extension": 1, "Gross Extension": 1}
BIN = [("lvi", [("CESC", "LYMPHOVASCULAR_INVOLVEMENT"), ("COADREAD", "LYMPHOVASCULAR_INVASION_INDICATOR"), ("OV", "LYMPHOVASCULAR_INVASION_INDICATOR")]),
       ("pni", [("COADREAD", "PERINEURAL_INVASION"), ("HNSC", "PERINEURAL_INVASION")]),
       ("margin_pos", [("BRCA", "PATH_MARGIN"), ("HNSC", "PATH_MARGIN")]),
       ("extension", [("HNSC", "EXTRACAPSULAR_SPREAD_PATHOLOGIC")])]
cache = {}
def r1(pid):
    if pid not in cache:
        cache[pid] = dict(zip(R1_NAMES, structured(rep[pid]))) if pid in rep.index else None
    return cache[pid]
rows = []
for field, refs in BIN:
    for c, col in refs:
        L = legacy(c); ref = L[col].map(YES).dropna()
        ref = ref[[p in rep.index for p in ref.index]]
        pred = pd.Series({p: r1(p)[field] for p in ref.index}).astype(float)
        cov = pred.notna().mean(); m = pred.notna()
        y, yh = ref[m].values, pred[m].values
        tp, fp, fn = ((yh == 1) & (y == 1)).sum(), ((yh == 1) & (y == 0)).sum(), ((yh == 0) & (y == 1)).sum()
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        rows.append(dict(field=field, cohort=c, reference=col, n_ref=len(ref), coverage=cov, precision=prec, recall=rec,
                         f1=2 * prec * rec / max(prec + rec, 1e-9), accuracy=(yh == y).mean()))
# node positivity vs pathologic N stage (all cohorts with N)
ys, yhs, nref, ncov = [], [], 0, 0
for c in COH:
    P = pancan(c)
    if "PATH_N_STAGE" not in P:
        continue
    n = P["PATH_N_STAGE"].astype(str); lab = n.str.match(r"^N[1-3]").astype(float).where(n.str.match(r"^N[0-3]"))
    lab = lab.dropna(); lab = lab[[p in rep.index for p in lab.index]]
    for p, v in lab.items():
        nref += 1; x = r1(p)["nodes_pos"]
        if np.isfinite(x):
            ncov += 1; ys.append(v); yhs.append(float(x > 0))
y, yh = np.array(ys), np.array(yhs)
tp, fp, fn = ((yh == 1) & (y == 1)).sum(), ((yh == 1) & (y == 0)).sum(), ((yh == 0) & (y == 1)).sum()
prec, rec = tp / (tp + fp), tp / (tp + fn)
rows.append(dict(field="nodes_pos > 0", cohort="all 12", reference="pathologic N (N1-3 vs N0)", n_ref=nref, coverage=ncov / nref,
                 precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec), accuracy=(yh == y).mean()))
# grade
GM = {"G1": 1, "G2": 2, "G3": 3, "G4": 4, "Low Grade": 1, "High Grade": 3}
for c in ["UCEC", "CESC", "OV", "HNSC", "STAD", "LIHC"]:
    L = legacy(c); ref = L["GRADE"].map(GM).dropna(); ref = ref[[p in rep.index for p in ref.index]]
    pred = pd.Series({p: r1(p)["grade"] for p in ref.index}).astype(float); m = pred.notna()
    rows.append(dict(field="grade", cohort=c, reference="GRADE (G1-G4)", n_ref=len(ref), coverage=m.mean(),
                     accuracy=(pred[m].clip(1, 4) == ref[m]).mean(), spearman=spearmanr(pred[m], ref[m])[0]))
df = pd.DataFrame(rows); df.to_csv("../results/report/r1_validation.csv", index=False); print(df.round(3).to_string())
