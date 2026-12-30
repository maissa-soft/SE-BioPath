"""
10 - External validation cohort: METABRIC (brca_metabric, cBioPortal datahub), same format as prepare_data.py.

Harmonisation choices (documented in the paper):
  * expression : Illumina HT-12 log2 intensities (no transform) ; standardised later WITHIN the cohort (label-free) ;
  * mutations  : targeted panel (173 genes) -> 'panel_genes' is stored so that training uses only measurable genes ;
  * CNA        : GISTIC -2..2 (genome-wide) ; FGA proxy computed exactly as for TCGA ;
  * instability: log TMB (panel) and FGA ; MSI / aneuploidy not available ;
  * clinical   : age, AJCC stage (reported, or derived from T = tumour size and N = positive nodes when missing),
                 T (size <=20 / <=50 / >50 mm), N (0 / 1-3 / 4-9 / >=10 positive nodes), M unknown, ER, PR, HER2,
                 histology (ductal / lobular / other), grade (not used: absent from TCGA-BRCA).
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_data import NON_CODING_OR_SILENT, read_cbio

D = Path("../data/raw/METABRIC")


def t_cat(size):
    return np.select([size <= 20, size <= 50, size > 50], [1.0, 2.0, 3.0], np.nan)


def n_cat(n):
    return np.select([n == 0, n <= 3, n <= 9, n >= 10], [0.0, 1.0, 2.0, 3.0], np.nan)


def ajcc_from_tn(T, N):
    """Simplified AJCC 7th: I=T1N0 ; II=T0-1N1, T2N0-1, T3N0 ; III=N2-3 or T3N1 or T4 ; M unknown."""
    st = np.full(len(T), np.nan)
    for i, (t, n) in enumerate(zip(T, N)):
        if np.isnan(t) or np.isnan(n):
            continue
        if n >= 2 or (t >= 3 and n >= 1):
            st[i] = 3
        elif t == 1 and n == 0:
            st[i] = 1
        else:
            st[i] = 2
    return st


def main():
    p = read_cbio(D / "data_clinical_patient.txt").set_index("PATIENT_ID")
    s = read_cbio(D / "data_clinical_sample.txt").drop_duplicates("PATIENT_ID").set_index("PATIENT_ID")
    lab = pd.DataFrame(index=p.index)
    lab["os_time"] = pd.to_numeric(p["OS_MONTHS"], errors="coerce")
    lab["os_event"] = p["OS_STATUS"].astype(str).str.startswith("1").astype(float).where(p["OS_STATUS"].notna())
    lab["pfs_time"] = np.nan; lab["pfs_event"] = np.nan
    # disease-specific survival: death from breast cancer = event ; death from other causes = censored at death
    vs = p["VITAL_STATUS"]
    lab["dss_time"] = lab["os_time"]
    lab["dss_event"] = np.where(vs.eq("Died of Disease"), 1.0, np.where(vs.isin(["Living", "Died of Other Causes"]), 0.0, np.nan))

    ex = pd.read_csv(D / "data_mrna_illumina_microarray.txt", sep="\t", low_memory=False)
    ex = ex[ex["Hugo_Symbol"].notna()].drop(columns=["Entrez_Gene_Id"]).groupby("Hugo_Symbol").mean().T
    ex = ex.loc[:, ex.notna().mean() > 0.95]
    ex = ex.fillna(ex.median()).astype(np.float32)

    maf = pd.read_csv(D / "data_mutations.txt", sep="\t", comment="#", low_memory=False,
                      usecols=["Hugo_Symbol", "Tumor_Sample_Barcode", "Variant_Classification"])
    panel = sorted(maf["Hugo_Symbol"].dropna().unique())
    seq = sorted(maf["Tumor_Sample_Barcode"].unique())
    maf = maf[~maf["Variant_Classification"].isin(NON_CODING_OR_SILENT)]
    mut = (maf.drop_duplicates(["Tumor_Sample_Barcode", "Hugo_Symbol"]).assign(v=1)
           .pivot_table(index="Tumor_Sample_Barcode", columns="Hugo_Symbol", values="v", fill_value=0, aggfunc="max"))
    mut = mut.reindex(index=seq, columns=panel, fill_value=0).astype(np.int8)

    cna = pd.read_csv(D / "data_cna.txt", sep="\t", low_memory=False)
    cna = cna[cna["Hugo_Symbol"].notna()].drop(columns=["Entrez_Gene_Id"]).groupby("Hugo_Symbol").first()
    fga = (cna.abs() > 0).mean(axis=0)
    cna = cna.T.fillna(0).astype(np.int8)

    inst = pd.DataFrame(index=s.index)
    inst["log_TMB"] = np.log1p(pd.to_numeric(s["TMB_NONSYNONYMOUS"], errors="coerce"))
    for c in ["MSI_MANTIS", "MSI_SENSOR", "ANEUPLOIDY"]:
        inst[c] = np.nan
    inst["FGA"] = fga.reindex(inst.index)

    cl = pd.DataFrame(index=p.index)
    cl["age"] = pd.to_numeric(p["AGE_AT_DIAGNOSIS"], errors="coerce")
    S = s.reindex(p.index)
    T = t_cat(pd.to_numeric(S["TUMOR_SIZE"], errors="coerce").values)
    N = n_cat(pd.to_numeric(p["LYMPH_NODES_EXAMINED_POSITIVE"], errors="coerce").values)
    st = pd.to_numeric(S["TUMOR_STAGE"], errors="coerce").replace(0, np.nan).values
    derived = np.isnan(st)
    st = np.where(derived, ajcc_from_tn(T, N), st)
    cl["stage"], cl["T"], cl["N"], cl["M"] = st, T, N, np.nan
    cl["ER"], cl["PR"], cl["HER2"] = S["ER_STATUS"], S["PR_STATUS"], S["HER2_STATUS"]
    h = p["HISTOLOGICAL_SUBTYPE"].astype(str)
    cl["histology"] = np.where(h.str.contains("Ductal"), "ductal", np.where(h.str.contains("Lobular"), "lobular", "other"))
    cl["grade"] = pd.to_numeric(S["GRADE"], errors="coerce")
    types = {c: ("num" if c in ("age", "stage", "T", "N", "M", "grade") else "cat") for c in cl.columns}

    steps = {"clinical_patients": len(p)}
    ids = lab.index[lab["os_time"].notna() & lab["os_event"].notna() & (lab["os_time"] > 0)]; steps["with_valid_OS"] = len(ids)
    ids = ids.intersection(ex.index); steps["+expression"] = len(ids)
    ids = ids.intersection(mut.index); steps["+mutation(panel)"] = len(ids)
    ids = ids.intersection(cna.index); steps["+CNA"] = len(ids)
    ids = sorted(ids)
    tcga = pickle.load(open("../data/processed/BRCA.pkl", "rb"))
    out = dict(patients=ids, labels=lab.loc[ids], expr=ex.loc[ids], mut=mut.loc[ids], cna=cna.loc[ids],
               instab=inst.reindex(ids), clin=cl.loc[ids], clin_types=types, steps=steps, panel_genes=panel,
               stage_derived=pd.Series(derived, index=p.index).loc[ids], hallmark=tcga["hallmark"], sanchez_vega=tcga["sanchez_vega"])
    pickle.dump(out, open("../data/processed/METABRIC.pkl", "wb"))
    l = lab.loc[ids]
    print(f"[METABRIC] {steps} | deaths {int(l.os_event.sum())} ({l.os_event.mean():.0%}) | median follow-up "
          f"{l.os_time.median():.0f} mo | stage derived for {int(out['stage_derived'].sum())}")
    print("   clinical NaN:", cl.loc[ids].isna().mean().round(2).to_dict())


if __name__ == "__main__":
    main()
