#!/usr/bin/env bash
# Revision 41: ridge with three penalty factors (clinical, R1, R2) and R1-only variant, joint vs per cohort,
# clinical + report + expression, on seeds 2024, 7, 99, 31 and site-grouped folds. Joint and per-cohort models
# run in two parallel processes. Then: python rev41_b3_stats.py
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" REPORTS_CSV=${REPORTS_CSV:-../data/reports/TCGA_Reports.csv} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run() { M="$1"; python bench_linear.py --models $M && for s in 7 99 31; do python bench_linear.py --models $M --fold-seed $s; done && python bench_linear.py --models $M --site; }
( run "pooled12_b3_noalt_rep pooled12_b3_noalt_r1" ) > /tmp/rev41_joint.log 2>&1 &
( run "percohort_b3_noalt_rep percohort_b3_noalt_r1" ) > /tmp/rev41_pc.log 2>&1 &
wait
echo DONE
