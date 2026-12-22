"""
02 - Alignement des modalités par patient (étape SANS apprentissage : aucun paramètre estimé ici).

Tout ce qui est estimé à partir des données (sélection de gènes par variance, top-K mutations, z-score,
médianes d'imputation, seuil de valeurs manquantes) est fait plus tard, DANS chaque pli d'entraînement
(features.py), pour éviter toute fuite d'information vers le pli de test.

Sorties : data/processed/<COHORT>.pkl  = dict(
    patients, os_time, os_event, pfs_time, pfs_event,
    expr      : DataFrame patients x genes, log2(RSEM+1)  (gènes jamais exprimés retirés),
    mut       : DataFrame patients x genes, binaire (mutations non silencieuses, codantes),
    cna       : DataFrame patients x genes, GISTIC (-2..2) pour les gènes des voies Sanchez-Vega + Hallmark,
    instab    : DataFrame patients x [log_TMB, MSI_MANTIS, MSI_SENSOR, ANEUPLOIDY, FGA_proxy],
    clin      : DataFrame patients x variables cliniques BRUTES (baseline, au diagnostic),
    clin_types: dict var -> 'num' | 'cat')
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUTD = Path("data/processed"); OUTD.mkdir(parents=True, exist_ok=True)
RES = Path("resources")

# Variant classes that do not change the protein (or are outside coding sequence)
NON_CODING_OR_SILENT = {"Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA",
                        "Splice_Region", "lincRNA"}
NA_STRINGS = ["[Not Available]", "[Not Applicable]", "[Unknown]", "[Discrepancy]", "[Not Evaluated]",
              "[Completed]", "Indeterminate", "NA", ""]


def read_cbio(path, **kw):
    return pd.read_csv(path, sep="\t", comment="#", low_memory=False, na_values=NA_STRINGS, **kw)


def stage_group(s):
    """'Stage IIIC' -> 3 (ordinal main stage), keeps NaN."""
    if not isinstance(s, str):
        return np.nan
    m = re.search(r"STAGE\s*(IV|III|II|I)", s.upper())
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan


def stage_sub(s):
    """'Stage IIIC' -> 'IIIC' (fine-grained category)."""
    if not isinstance(s, str):
        return np.nan
    m = re.search(r"STAGE\s*([IV]+[A-C]?[0-9]?)", s.upper())
    return m.group(1) if m else np.nan


def tnm(s, letter):
    if not isinstance(s, str):
        return np.nan
    m = re.match(rf"{letter}([0-4])", s.upper().strip())
    return float(m.group(1)) if m else np.nan


def grade_num(g):
    if not isinstance(g, str):
        return np.nan
    g = g.upper()
    if g in ("G1",): return 1.0
    if g in ("G2",): return 2.0
    if g in ("G3", "G4", "HIGH GRADE"): return 3.0
    return np.nan


def bmi(h, w):
    h, w = pd.to_numeric(h, errors="coerce"), pd.to_numeric(w, errors="coerce")
    b = w / (h / 100) ** 2
    return b.where((b > 12) & (b < 80))


def menopause(x):
    if not isinstance(x, str): return np.nan
    return x.split(" ")[0]           # Pre / Post / Peri / Indeterminate


def build_clinical(name, pan_p, pan_s, leg_p):
    """Explicit whitelist of baseline covariables available at diagnosis (no treatment, no follow-up)."""
    df = pd.DataFrame(index=pan_p.index)
    df["age"] = pd.to_numeric(pan_p["AGE"], errors="coerce")
    df["race"] = pan_p["RACE"].where(pan_p["RACE"].isin(["White", "Black or African American", "Asian"]), "Other/Unknown")
    L = leg_p.reindex(pan_p.index)
    if name == "BRCA":
        st = pan_p["AJCC_PATHOLOGIC_TUMOR_STAGE"]
        df["stage"] = st.map(stage_group)
        df["T"] = pan_p["PATH_T_STAGE"].map(lambda s: tnm(s, "T"))
        df["N"] = pan_p["PATH_N_STAGE"].map(lambda s: tnm(s, "N"))
        df["M"] = pan_p["PATH_M_STAGE"].map(lambda s: 1.0 if isinstance(s, str) and s.upper().startswith("M1") else
                                            (0.0 if isinstance(s, str) and "M0" in s.upper() else np.nan))
        df["ER"] = L["ER_STATUS_BY_IHC"]
        df["PR"] = L["PR_STATUS_BY_IHC"]
        her2 = L["IHC_HER2"].copy()
        fish = L["HER2_FISH_STATUS"]
        her2 = her2.where(her2 != "Equivocal", fish.where(fish.isin(["Positive", "Negative"]), "Equivocal"))
        df["HER2"] = her2
        h = pan_s["CANCER_TYPE_DETAILED"]
        df["histology"] = np.where(h.str.contains("Ductal", na=False), "ductal",
                                   np.where(h.str.contains("Lobular", na=False), "lobular", "other"))
        df["menopause"] = L["MENOPAUSE_STATUS"].map(menopause)
    elif name not in ("UCEC", "CESC", "OV"):                         # pre-specified extension cohorts (PanCanAtlas only)
        col = lambda k: pan_p[k] if k in pan_p else pd.Series(np.nan, index=pan_p.index, dtype=object)  # auxiliary cohorts may lack staging
        df["stage"] = col("AJCC_PATHOLOGIC_TUMOR_STAGE").map(stage_group)
        df["T"] = col("PATH_T_STAGE").map(lambda s: tnm(s, "T"))
        df["N"] = col("PATH_N_STAGE").map(lambda s: tnm(s, "N"))
        df["M"] = col("PATH_M_STAGE").map(lambda s: 1.0 if isinstance(s, str) and s.upper().startswith("M1") else
                                            (0.0 if isinstance(s, str) and "M0" in s.upper() else np.nan))
        df["sex"] = col("SEX")
        if "GRADE" in pan_s:
            df["grade"] = pan_s["GRADE"].map(grade_num)
        if name == "SKCM":                                           # mostly metastatic samples in TCGA-SKCM
            df["sample_type"] = pan_s["SAMPLE_TYPE"].reindex(pan_p.index)
    else:                                                            # FIGO stage from legacy TCGA tables
        st = L["CLINICAL_STAGE"]
        df["stage"] = st.map(stage_group)
        df["stage_sub"] = st.map(stage_sub)
        df["grade"] = pan_s["GRADE"].map(grade_num) if name != "OV" else L["GRADE"].map(grade_num)
        if name == "UCEC":
            h = pan_s["CANCER_TYPE_DETAILED"]
            df["histology"] = np.where(h.str.contains("Endometrioid", na=False), "endometrioid",
                                       np.where(h.str.contains("Serous", na=False), "serous", "mixed"))
            df["bmi"] = bmi(L["HEIGHT"], L["WEIGHT"])
            df["menopause"] = L["MENOPAUSE_STATUS"].map(menopause)
            df["diabetes"] = L["DIABETES_DIAGNOSIS_INDICATOR"]
            df["residual_tumor"] = L["RESIDUAL_TUMOR"]            # surgical-staging outcome (primary surgery)
        if name == "CESC":
            h = pan_s["CANCER_TYPE_DETAILED"]
            df["histology"] = np.where(h.str.contains("Squamous", na=False), "squamous", "adeno/other")
            df["bmi"] = bmi(L["HEIGHT"], L["WEIGHT"])
            df["menopause"] = L["MENOPAUSE_STATUS"].map(menopause)
            df["lvi"] = L["LYMPHOVASCULAR_INVOLVEMENT"]
        if name == "OV":
            df["residual_tumor"] = L["RESIDUAL_TUMOR"]            # mostly missing -> removed by NaN rule
            df["lvi"] = L["LYMPHOVASCULAR_INVASION_INDICATOR"]
    types = {c: ("num" if c in ("age", "stage", "T", "N", "M", "grade", "bmi") else "cat") for c in df.columns}
    if name not in ("BRCA", "UCEC", "CESC", "OV"):
        # pre-specified core set for extension cohorts: age, sex, stage, T, N, M, grade, (sample type)
        pass
    return df, types


def main(name):
    d = RAW / name
    leg = RAW / "legacy" / name.lower()
    pan_p = read_cbio(d / "data_clinical_patient.txt").set_index("PATIENT_ID")
    pan_s = read_cbio(d / "data_clinical_sample.txt")
    if name == "SKCM":     # keep metastatic samples, prefer the primary tumour when both exist
        pan_s = pan_s.assign(_o=pan_s["SAMPLE_TYPE"].ne("Primary")).sort_values("_o").drop(columns="_o")
    else:
        pan_s = pan_s[pan_s["SAMPLE_TYPE"].eq("Primary")]
    pan_s = pan_s.drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    leg_f = leg / "data_clinical_patient.txt"
    leg_p = (read_cbio(leg_f).drop_duplicates("PATIENT_ID").set_index("PATIENT_ID") if leg_f.exists()
             else pd.DataFrame(index=pan_p.index))

    # ---------------- labels (OS primary endpoint, PFS secondary)
    lab = pd.DataFrame(index=pan_p.index)
    lab["os_time"] = pd.to_numeric(pan_p["OS_MONTHS"], errors="coerce")
    lab["os_event"] = pan_p["OS_STATUS"].astype(str).str.startswith("1").astype(float).where(pan_p["OS_STATUS"].notna())
    lab["pfs_time"] = pd.to_numeric(pan_p["PFS_MONTHS"], errors="coerce")
    lab["pfs_event"] = pan_p["PFS_STATUS"].astype(str).str.startswith("1").astype(float).where(pan_p["PFS_STATUS"].notna())
    lab["dss_time"] = pd.to_numeric(pan_p["DSS_MONTHS"], errors="coerce")
    lab["dss_event"] = pan_p["DSS_STATUS"].astype(str).str.startswith("1").astype(float).where(pan_p["DSS_STATUS"].notna())

    # ---------------- expression (RSEM, batch-corrected PanCanAtlas) -> log2(x+1)
    ex = pd.read_csv(d / "data_mrna_seq_v2_rsem.txt", sep="\t", low_memory=False)
    ex = ex[ex["Hugo_Symbol"].notna()].drop(columns=[c for c in ["Entrez_Gene_Id"] if c in ex])
    ex = ex.groupby("Hugo_Symbol").mean(numeric_only=True)          # duplicated symbols -> mean
    ex = ex.T
    ex.index = ex.index.str[:12]                                     # sample -> patient barcode
    ex = ex[~ex.index.duplicated()]
    ex = np.log2(ex.clip(lower=0) + 1.0)
    ex = ex.loc[:, ex.notna().mean() > 0.95]
    ex = ex.loc[:, (ex > 0).mean() > 0.2]                           # label-free: drop genes almost never expressed
    ex = ex.fillna(ex.median()).astype(np.float32)

    # ---------------- mutations (MAF) -> binary non-silent
    maf = pd.read_csv(d / "data_mutations.txt", sep="\t", comment="#", low_memory=False,
                      usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"])
    n_all = len(maf)
    maf = maf[~maf["Variant_Classification"].isin(NON_CODING_OR_SILENT)]
    maf["pid"] = maf["Tumor_Sample_Barcode"].str[:12]
    seq_patients = sorted(set(pd.read_csv(d / "data_mutations.txt", sep="\t", comment="#", usecols=["Tumor_Sample_Barcode"])
                              ["Tumor_Sample_Barcode"].str[:12]))
    mut = (maf.drop_duplicates(["pid", "Hugo_Symbol"]).assign(v=1)
           .pivot_table(index="pid", columns="Hugo_Symbol", values="v", fill_value=0, aggfunc="max"))
    mut = mut.reindex(seq_patients, fill_value=0).astype(np.int8)
    # keep only genes mutated in >=1% of patients (label-free, storage only)
    mut = mut.loc[:, mut.mean() >= 0.01]

    # ---------------- CNA (GISTIC) for curated pathway genes
    sv = json.load(open(RES / "sanchez_vega_2018_pathways.json"))
    hall = {l.split("\t")[0]: l.strip().split("\t")[2:] for l in open(RES / "h.all.v7.0.symbols.gmt")}
    keep_genes = set(g for v in sv.values() for g in v) | set(g for v in hall.values() for g in v)
    cna = pd.read_csv(d / "data_cna.txt", sep="\t", low_memory=False)
    cna = cna[cna["Hugo_Symbol"].notna()].drop(columns=[c for c in ["Entrez_Gene_Id", "Cytoband"] if c in cna])
    cna = cna.groupby("Hugo_Symbol").first()
    fga = (cna.abs() > 0).mean(axis=0)                               # proxy of fraction of genome altered (genes)
    cna = cna.loc[cna.index.isin(keep_genes)].T
    cna.index = cna.index.str[:12]
    cna = cna[~cna.index.duplicated()].fillna(0).astype(np.int8)
    fga.index = fga.index.str[:12]; fga = fga[~fga.index.duplicated()]

    # ---------------- genomic instability summaries (molecular, NOT clinical)
    inst = pd.DataFrame(index=pan_s.index)
    inst["log_TMB"] = np.log1p(pd.to_numeric(pan_s["TMB_NONSYNONYMOUS"], errors="coerce"))
    inst["MSI_MANTIS"] = pd.to_numeric(pan_s["MSI_SCORE_MANTIS"], errors="coerce")
    inst["MSI_SENSOR"] = pd.to_numeric(pan_s["MSI_SENSOR_SCORE"], errors="coerce")
    inst["ANEUPLOIDY"] = pd.to_numeric(pan_s["ANEUPLOIDY_SCORE"], errors="coerce")
    inst["FGA"] = fga.reindex(inst.index)

    clin, types = build_clinical(name, pan_p, pan_s, leg_p)

    # ---------------- alignment: patients with all modalities + valid OS label
    steps = {"clinical_patients": len(pan_p)}
    ids = lab.index[lab["os_time"].notna() & lab["os_event"].notna() & (lab["os_time"] > 0)]
    steps["with_valid_OS"] = len(ids)
    ids = ids.intersection(ex.index); steps["+expression"] = len(ids)
    ids = ids.intersection(mut.index); steps["+mutation(sequenced)"] = len(ids)
    ids = ids.intersection(cna.index); steps["+CNA"] = len(ids)
    ids = ids.intersection(pan_s.index); steps["+primary_sample"] = len(ids)
    ids = sorted(ids)
    if FULL:   # all patients with OS, a primary sample and >= 1 omics modality (pre-registered missing-data study)
        ok = lab.index[lab["os_time"].notna() & lab["os_event"].notna() & (lab["os_time"] > 0)]
        ok = ok.intersection(pan_s.index)
        ok = sorted(ok.intersection(ex.index.union(mut.index).union(cna.index)))
        avail = pd.DataFrame({"expr": pd.Index(ok).isin(ex.index), "mut": pd.Index(ok).isin(mut.index),
                              "cna": pd.Index(ok).isin(cna.index)}, index=ok).astype(np.int8)
        out = dict(patients=ok, labels=lab.loc[ok], expr=ex.reindex(ok), mut=mut.reindex(ok, fill_value=0),
                   cna=cna.reindex(ok, fill_value=0), instab=inst.reindex(ok), clin=clin.reindex(ok), clin_types=types,
                   steps=steps, avail=avail, n_maf_rows=n_all, hallmark=hall, sanchez_vega=sv)
        pickle.dump(out, open(OUTD.parent / "processed_full" / f"{name}.pkl", "wb"))
        l = lab.loc[ok]; inc = avail.min(1) == 0
        print(f"[{name}] full {len(ok)} (complete {int((~inc).sum())}, incomplete {int(inc.sum())}) deaths {int(l.os_event.sum())}")
        return
    out = dict(patients=ids, labels=lab.loc[ids], expr=ex.loc[ids], mut=mut.loc[ids], cna=cna.loc[ids],
               instab=inst.loc[ids], clin=clin.loc[ids], clin_types=types, steps=steps,
               n_maf_rows=n_all, hallmark=hall, sanchez_vega=sv)
    pickle.dump(out, open(OUTD / f"{name}.pkl", "wb"))
    l = lab.loc[ids]
    print(f"[{name}] {steps} | events OS {int(l.os_event.sum())} ({l.os_event.mean():.0%}) | "
          f"expr {ex.shape[1]} genes | mut {mut.shape[1]} genes>=1% | cna {cna.shape[1]} genes | clin {list(clin.columns)}")
    print("   clinical NaN fraction:", clin.loc[ids].isna().mean().round(2).to_dict())


FULL = "--full" in sys.argv
if __name__ == "__main__":
    if FULL:
        (OUTD.parent / "processed_full").mkdir(exist_ok=True)
    for n in ([a for a in sys.argv[1:] if a != "--full"] or ["BRCA", "UCEC", "CESC", "OV"]):
        main(n)
