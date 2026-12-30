#!/usr/bin/env bash
# Revision 42: three-penalty models with the clinical factor grid {1, 0.1, 0.01} (as the block-penalty models without
# report), 4 seeds + site folds; one process at a time (two do not fit in 8 GB); per-cohort fits run in 2 spawned workers.
# Order: full report (per cohort, joint), then R1 only (per cohort, joint).
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" REPORTS_CSV=${REPORTS_CSV:-../data/reports/TCGA_Reports.csv} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() { M="$1"; python bench_linear.py --models $M; for s in 7 99 31; do python bench_linear.py --models $M --fold-seed $s; done; python bench_linear.py --models $M --site; }
for M in percohort_b3x_noalt_rep pooled12_b3x_noalt_rep percohort_b3x_noalt_r1 pooled12_b3x_noalt_r1; do run "$M" >> /tmp/rev42_$M.log 2>&1; done
echo DONE
