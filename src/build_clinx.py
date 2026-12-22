"""Enriched clinical variables from the legacy TCGA clinical tables (cBioPortal datahub *_tcga).
Only variables known at diagnosis / surgery are used. Excluded by design (post-diagnostic or outcome):
tumour status, new tumour events, adjuvant treatments, treatment outcome, follow-up fields.
Each variable is cohort-specific (column '<COHORT>:<var>'); numeric values are kept raw
(log for skewed counts/labs), categories are mapped to ordinal scores or binary indicators.
Imputation and standardisation are done later inside each training fold.
Usage: python build_clinx.py  -> ../data/processed/clinx.pkl  (dict cohort -> DataFrame indexed by patient)
"""
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path("../data/raw/legacy"); OUT = Path("../data/processed/clinx.pkl")
NA = {"[Not Available]", "[Not Applicable]", "[Unknown]", "NA", "[Not Evaluated]", "[Discrepancy]", "[Completed]", "nan", ""}

def num(s):
    return pd.to_numeric(s.where(~s.astype(str).isin(NA)), errors="coerce")

def yes(s, pos=("YES",), neg=("NO",)):
    u = s.astype(str).str.upper().str.strip()
    return pd.Series(np.where(u.isin(pos), 1.0, np.where(u.isin(neg), 0.0, np.nan)), index=s.index)

def contains(s, words):
    u = s.astype(str).str.upper()
    out = pd.Series(np.nan, index=s.index)
    ok = ~s.astype(str).isin(NA)
    out[ok] = u[ok].apply(lambda x: float(any(w in x for w in words)))
    return out

def residual(s):
    m = {"R0": 0, "R1": 1, "R2": 2}
    return s.astype(str).str.upper().str.strip().map(m).astype(float)

def smoking(s):  # TCGA codes 1 lifelong non-smoker ... 5 reformed >15y ; map to current/ever
    v = num(s)
    return pd.DataFrame({"ever_smoker": (v > 1).where(v.notna()).astype(float),
                         "current_smoker": (v == 2).where(v.notna()).astype(float)})

def lnr(pos, exam):
    p, e = num(pos), num(exam)
    return pd.DataFrame({"ln_pos_log": np.log1p(p), "ln_exam_log": np.log1p(e),
                         "ln_ratio": (p / e.where(e > 0)).clip(0, 1)})

def margin(s):
    u = s.astype(str).str.upper()
    return pd.Series(np.where(u.str.contains("POSITIVE"), 1.0, np.where(u.str.contains("CLOSE"), 0.5,
                     np.where(u.str.contains("NEGATIVE"), 0.0, np.nan))), index=s.index)

def build(c, d):
    X = pd.DataFrame(index=d.index)
    X["prior_malignancy"] = yes(d.get("HISTORY_OTHER_MALIGNANCY", pd.Series(index=d.index, dtype=object)))
    X["neoadjuvant"] = yes(d.get("HISTORY_NEOADJUVANT_TRTYN", pd.Series(index=d.index, dtype=object)))
    if "RESIDUAL_TUMOR" in d and c not in ("ov", "ucec"):          # ov/ucec already in the base clinical table
        X["residual_tumor"] = residual(d["RESIDUAL_TUMOR"])
    if "ECOG_SCORE" in d: X["ecog"] = num(d["ECOG_SCORE"])
    if "LYMPH_NODE_EXAMINED_COUNT" in d and "LYMPH_NODES_EXAMINED_HE_COUNT" in d:
        X = X.join(lnr(d["LYMPH_NODES_EXAMINED_HE_COUNT"], d["LYMPH_NODE_EXAMINED_COUNT"]))
    if "TOBACCO_SMOKING_HISTORY_INDICATOR" in d:
        X = X.join(smoking(d["TOBACCO_SMOKING_HISTORY_INDICATOR"]))
    if "SMOKING_PACK_YEARS" in d: X["pack_years_log"] = np.log1p(num(d["SMOKING_PACK_YEARS"]))
    if "HEIGHT" in d and "WEIGHT" in d:
        h, w = num(d["HEIGHT"]), num(d["WEIGHT"]); X["bmi"] = (w / (h / 100) ** 2).where((h > 100) & (w > 25)).clip(12, 70)
    if c == "hnsc":
        X["margin"] = margin(d["PATH_MARGIN"])
        X["extracapsular"] = contains(d["EXTRACAPSULAR_SPREAD_PATHOLOGIC"], ["MICROSCOPIC", "GROSS"]).where(~d["EXTRACAPSULAR_SPREAD_PATHOLOGIC"].astype(str).str.upper().str.contains("NO EXTRANODAL"), 0.0)
        X["angiolymphatic"] = yes(d["ANGIOLYMPHATIC_INVASION"]); X["perineural"] = yes(d["PERINEURAL_INVASION"])
        X["alcohol"] = yes(d["ALCOHOL_HISTORY_DOCUMENTED"])
        site = d["PRIMARY_SITE_PATIENT"].astype(str).str.upper()
        X["site_larynx"] = site.str.contains("LARYNX").astype(float); X["site_oropharynx"] = site.str.contains("OROPHARYNX|TONSIL|BASE OF TONGUE").astype(float)
    if c == "skcm":
        X["breslow_log"] = np.log1p(num(d["BRESLOW_DEPTH"]))
        cl = d["CLARK_LEVEL_AT_DIAGNOSIS"].astype(str).str.upper().str.extract(r"(IV|V|III|II|I)\b")[0]
        X["clark"] = cl.map({"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}).astype(float)
        X["ulceration"] = yes(d["PRIMARY_MELANOMA_TUMOR_ULCERATION"])
    if c == "lihc":
        cp = d["CHILD_PUGH_CLASSIFICATION"].astype(str).str.upper().str.strip(); X["child_pugh"] = cp.map({"A": 0, "B": 1, "C": 2}).astype(float)
        X["afp_log"] = np.log1p(num(d["AFP_AT_PROCUREMENT"]).clip(0, 1e6))
        for k, col in [("platelets_log", "PLATELET_COUNT_PRERESECTION"), ("albumin", "SERUM_ALBUMIN_PRERESECTION"),
                       ("bilirubin_log", "BILIRUBIN_TOTAL"), ("creatinine", "CREATININE_LEVEL_PRERESECTION"), ("inr", "PROTHROMBIN_TIME_INR_AT_PROCUREMENT")]:
            v = num(d[col]); X[k] = np.log1p(v) if k.endswith("_log") else v
        X["ishak"] = num(d["ISHAK_FIBROSIS_SCORE"].astype(str).str.extract(r"^(\d)")[0])
        rf = d["HISTORY_HEPATO_CARCINOMA_RISK_FACTORS"]
        X["hbv"] = contains(rf, ["HEPATITIS B"]); X["hcv"] = contains(rf, ["HEPATITIS C"]); X["alcohol"] = contains(rf, ["ALCOHOL"])
    if c == "coadread":
        X["vascular_inv"] = yes(d["VASCULAR_INVASION_INDICATOR"]); X["lvi"] = yes(d["LYMPHOVASCULAR_INVASION_INDICATOR"])
        X["rectum"] = d["PRIMARY_SITE_PATIENT"].astype(str).str.upper().str.contains("RECT").astype(float)
    if c == "blca":
        X["angiolymphatic"] = yes(d["ANGIOLYMPHATIC_INVASION"])
        X["papillary"] = d["HISTOLOGICAL_SUBTYPE"].astype(str).str.upper().str.contains("^PAPILLARY", regex=True).astype(float)
        X["noninvasive_history"] = yes(d["NONINVASIVE_BLADDER_HISTORY"])
    if c == "brca":
        X["margin"] = margin(d["PATH_MARGIN"])
        X["mastectomy"] = contains(d["SURGICAL_PROCEDURE_FIRST"], ["MASTECTOMY"])
    if c == "ucec":
        X["myometrial_inv"] = num(d["TUMOR_INVASION_PERCENT"]).clip(0, 100) / 100
        X["washing_pos"] = yes(d["PERITONEAL_WASHING"], pos=("POSITIVE",), neg=("NEGATIVE",))
        pe, pp = num(d["LYMPH_NODES_PELVIC_EXAMINED_COUNT"]), num(d["LYMPH_NODES_PELVIC_POS_TOTAL"])
        ae, ap = num(d["LYMPH_NODES_AORTIC_EXAMINED_COUNT"]), num(d["LYMPH_NODES_AORTIC_POS_TOTAL"])
        X["ln_exam_log"] = np.log1p(pe.fillna(0) + ae.fillna(0)).where(pe.notna() | ae.notna())
        X["ln_pos_log"] = np.log1p(pp.fillna(0) + ap.fillna(0)).where(pp.notna() | ap.notna())
    if c == "cesc":
        X["keratinizing"] = contains(d["KERATINIZATION_SQUAMOUS_CELL"], ["KERATINIZING"]).where(~d["KERATINIZATION_SQUAMOUS_CELL"].astype(str).str.upper().str.contains("NON"), 0.0)
    return X.astype(float)

def main():
    out = {}
    names = {"luad": "LUAD", "lusc": "LUSC", "hnsc": "HNSC", "skcm": "SKCM", "stad": "STAD", "lihc": "LIHC",
             "coadread": "COADREAD", "blca": "BLCA", "brca": "BRCA", "cesc": "CESC", "ov": "OV", "ucec": "UCEC"}
    for c, C in names.items():
        d = pd.read_csv(RAW / c / "data_clinical_patient.txt", sep="\t", comment="#", low_memory=False).set_index("PATIENT_ID")
        d = d[~d.index.duplicated()]
        X = build(c, d)
        X = X.loc[:, X.notna().mean() >= 0.3]                     # drop variables with < 30% coverage
        X = X.loc[:, X.nunique() > 1]
        out[C] = X
        print(f"{C:9s} {X.shape[1]:2d} vars: " + ", ".join(f"{k}({v:.0%})" for k, v in X.notna().mean().items()))
    pd.to_pickle(out, OUT)

if __name__ == "__main__":
    main()
