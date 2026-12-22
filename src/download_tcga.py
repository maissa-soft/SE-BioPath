"""
01 - Téléchargement des cohortes TCGA PanCancer Atlas depuis le datahub cBioPortal (GitHub / Git-LFS).

Pourquoi le datahub plutôt que l'API REST ?
  * mêmes fichiers que ceux servis par cBioPortal (PanCancer Atlas 2018, harmonisés GDC) ;
  * un seul fichier par modalité -> reproductible, versionnable (commit du datahub), pas de pagination ;
  * contient aussi la CNA GISTIC (SCNA), demandée par le relecteur pour OV.

Fichiers récupérés par étude :
  data_clinical_patient.txt, data_clinical_sample.txt   (clinique)
  data_mutations.txt                                     (MAF, une ligne par mutation)
  data_mrna_seq_v2_rsem.txt                              (RSEM brut, normalisé par lot PanCanAtlas)
  data_cna.txt                                           (GISTIC -2..2, SCNA)

Usage : python download_tcga.py --out data/raw [--studies BRCA UCEC CESC OV]
"""
import argparse
import logging
import time
from pathlib import Path

import requests

LFS = "https://media.githubusercontent.com/media/cBioPortal/datahub/master/public"
# some LFS objects of `master` intermittently return 404 -> fall back to a pinned datahub commit
# (86690e1, 2026-01-30 "Gene Table v7"), which also makes the dataset version explicit in the paper.
PINNED_COMMIT = "86690e1ed9752b1dcd50b5657f5f05eafa4b6b78"
LFS_PINNED = f"https://media.githubusercontent.com/media/cBioPortal/datahub/{PINNED_COMMIT}/public"
RAW = "https://raw.githubusercontent.com/cBioPortal/datahub/master/public"
STUDIES = {
    "BRCA": "brca_tcga_pan_can_atlas_2018",
    "UCEC": "ucec_tcga_pan_can_atlas_2018",
    "CESC": "cesc_tcga_pan_can_atlas_2018",
    "OV": "ov_tcga_pan_can_atlas_2018",
    "LUAD": "luad_tcga_pan_can_atlas_2018",
    # pre-specified extension cohorts (>=100 OS deaths with 3 modalities, AJCC stage >=85%)
    "HNSC": "hnsc_tcga_pan_can_atlas_2018", "LUSC": "lusc_tcga_pan_can_atlas_2018",
    "SKCM": "skcm_tcga_pan_can_atlas_2018", "BLCA": "blca_tcga_pan_can_atlas_2018",
    "STAD": "stad_tcga_pan_can_atlas_2018", "LIHC": "lihc_tcga_pan_can_atlas_2018",
    "COADREAD": "coadread_tcga_pan_can_atlas_2018",
    # auxiliary cohorts for 33-type pre-training (training only, never evaluated)
    "ACC": "acc_tcga_pan_can_atlas_2018",
    "CHOL": "chol_tcga_pan_can_atlas_2018",
    "DLBC": "dlbc_tcga_pan_can_atlas_2018",
    "ESCA": "esca_tcga_pan_can_atlas_2018",
    "GBM": "gbm_tcga_pan_can_atlas_2018",
    "KICH": "kich_tcga_pan_can_atlas_2018",
    "KIRC": "kirc_tcga_pan_can_atlas_2018",
    "KIRP": "kirp_tcga_pan_can_atlas_2018",
    "LAML": "laml_tcga_pan_can_atlas_2018",
    "LGG": "lgg_tcga_pan_can_atlas_2018",
    "MESO": "meso_tcga_pan_can_atlas_2018",
    "PAAD": "paad_tcga_pan_can_atlas_2018",
    "PCPG": "pcpg_tcga_pan_can_atlas_2018",
    "PRAD": "prad_tcga_pan_can_atlas_2018",
    "SARC": "sarc_tcga_pan_can_atlas_2018",
    "TGCT": "tgct_tcga_pan_can_atlas_2018",
    "THCA": "thca_tcga_pan_can_atlas_2018",
    "THYM": "thym_tcga_pan_can_atlas_2018",
    "UCS": "ucs_tcga_pan_can_atlas_2018",
    "UVM": "uvm_tcga_pan_can_atlas_2018",
}
# external validation cohorts (not TCGA): name -> (study, expression file)
EXTERNAL = {
    "METABRIC": ("brca_metabric", "data_mrna_illumina_microarray.txt"),
    "CPTAC_UCEC": ("ucec_cptac_2020", "data_mrna_seq_rsem.txt"),
    "CPTAC_BRCA": ("brca_cptac_2020", "data_mrna_seq_fpkm.txt"),
}
FILES = ["data_clinical_patient.txt", "data_clinical_sample.txt", "data_mutations.txt",
         "data_mrna_seq_v2_rsem.txt", "data_cna.txt"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("download")


def fetch(url, dest, tries=5):
    """Streaming download with retry; refuses Git-LFS pointer files."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for k in range(tries):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                if r.status_code != 200:
                    raise IOError(f"HTTP {r.status_code}")
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            head = tmp.open("rb").read(200)
            if b"git-lfs.github.com/spec" in head:
                raise IOError("LFS pointer received instead of file")
            tmp.rename(dest)
            return True
        except Exception as ex:  # noqa: BLE001
            log.warning(f"   try {k + 1}/{tries} failed for {url}: {ex}")
            time.sleep(2 ** k)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--studies", nargs="+", default=["BRCA", "UCEC", "CESC", "OV"])
    ap.add_argument("--legacy", action="store_true", help="also fetch the legacy TCGA clinical tables (FIGO stage, ER/PR/HER2)")
    ap.add_argument("--all", action="store_true", help="the 32 PanCanAtlas studies")
    ap.add_argument("--reports", action="store_true", help="also fetch TCGA_Reports.csv (Kefeli & Tatonetti 2024, Mendeley Data)")
    a = ap.parse_args()
    if a.reports:
        import io, zipfile
        rep = Path(a.out).parent / "reports"; rep.mkdir(parents=True, exist_ok=True)
        if not (rep / "TCGA_Reports.csv").exists():
            url = ("https://data.mendeley.com/public-files/datasets/hyg5xkznpx/files/"
                   "60abe141-9352-4a54-943c-3d015eabefea/file_downloaded")      # TCGA_Reports.csv.zip, DOI 10.17632/hyg5xkznpx.1
            r = requests.get(url, timeout=600); r.raise_for_status()
            zipfile.ZipFile(io.BytesIO(r.content)).extract("TCGA_Reports.csv", rep)
        log.info(f"[reports] TCGA_Reports.csv OK ({(rep / 'TCGA_Reports.csv').stat().st_size / 1e6:.1f} MB)")
    if a.all:
        a.studies = list(STUDIES)
    if a.legacy:                     # read by prepare_data.py from data/raw/legacy/<cohort>/data_clinical_patient.txt
        for name in ("BRCA", "UCEC", "CESC", "OV"):
            d = Path(a.out) / "legacy" / name.lower(); d.mkdir(parents=True, exist_ok=True)
            dest = d / "data_clinical_patient.txt"
            if not (dest.exists() and dest.stat().st_size > 1000):
                sid = f"{name.lower()}_tcga"
                ok = fetch(f"{LFS}/{sid}/data_clinical_patient.txt", dest, tries=2) or fetch(f"{RAW}/{sid}/data_clinical_patient.txt", dest, tries=1)
                log.info(f"[legacy {name}] {'OK' if ok else 'FAILED'}")
    for name in a.studies:
        if name in EXTERNAL:
            sid, ef = EXTERNAL[name]
            files = ["data_clinical_patient.txt", "data_clinical_sample.txt", "data_mutations.txt", ef, "data_cna.txt"]
        else:
            sid, files = STUDIES[name], FILES
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for f in files:
            dest = d / f
            if dest.exists() and dest.stat().st_size > 1000:
                log.info(f"[{name}] {f} already present"); continue
            ok = (fetch(f"{LFS}/{sid}/{f}", dest, tries=2)
                  or fetch(f"{LFS_PINNED}/{sid}/{f}", dest)       # reproducible fallback
                  or fetch(f"{RAW}/{sid}/{f}", dest, tries=1))
            log.info(f"[{name}] {f}: {'OK %.1f MB' % (dest.stat().st_size / 1e6) if ok else 'FAILED'}")


if __name__ == "__main__":
    main()
