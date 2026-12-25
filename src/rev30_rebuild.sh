#!/usr/bin/env bash
# Revision 30: rebuild the processed data (no pathology reports needed) and repeat the ridge joint-training
# contrast (pooled over the 12 cohorts vs one ridge per cohort, no report) on outer-fold seeds 7, 99, 31 and on
# site-grouped folds. Seed 2024 is rerun into BENCH_check first to verify that the rebuild reproduces BENCH.
set -e
cd "$(dirname "$0")/.."
python src/download_tcga.py --out data/raw --all --legacy
for s in BRCA UCEC CESC OV HNSC LUSC SKCM BLCA LUAD STAD LIHC COADREAD ACC CHOL DLBC ESCA GBM KICH KIRC KIRP LAML LGG MESO PAAD PCPG PRAD SARC TGCT THCA THYM UCS UVM; do
  [ -f data/processed/$s.pkl ] || python src/prepare_data.py $s
done
# placeholder reports: the no-report designs drop the report block, which only has to exist
python - <<'EOF'
import glob, numpy as np, pandas as pd
pids = sorted({p for f in glob.glob("data/raw/*/data_clinical_patient.txt")
               for p in pd.read_csv(f, sep="\t", comment="#", usecols=["PATIENT_ID"]).PATIENT_ID})
rng = np.random.default_rng(0)
vocab = sorted({"".join(rng.choice(list("bcdfghjklmnpqrstvwxz"), 6)) for _ in range(600)})[:400]   # alphabetic tokens for TF-IDF
pd.DataFrame({"patient_filename": [p + ".placeholder" for p in pids],
              "text": [" ".join(rng.choice(vocab, 60)) for _ in pids]}).to_csv("/tmp/placeholder_reports.csv", index=False)
print(len(pids), "placeholder reports")
EOF
export REPORTS_CSV=/tmp/placeholder_reports.csv
cd src
bash rev30_bench.sh          # ridge runs, then: python rev30_joint_stats.py
