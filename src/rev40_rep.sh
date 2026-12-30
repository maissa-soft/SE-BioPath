#!/usr/bin/env bash
# Revision 40: ridge models WITH the pathology report (real TCGA_Reports.csv), single and block penalty,
# joint over the 12 cohorts and per cohort, on outer-fold seeds 2024, 7, 99, 31 (two seeds per process).
# Then: python rev40_rep_stats.py
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" REPORTS_CSV=${REPORTS_CSV:-../data/reports/TCGA_Reports.csv} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
M="pooled12_rep percohort_rep pooled12_noalt_rep percohort_noalt_rep pooled12_blk_rep percohort_blk_rep pooled12_blk_noalt_rep percohort_blk_noalt_rep"
( python bench_linear.py --models $M; python bench_linear.py --models $M --fold-seed 7 ) > /tmp/rev40_a.log 2>&1 &
( python bench_linear.py --models $M --fold-seed 99; python bench_linear.py --models $M --fold-seed 31 ) > /tmp/rev40_b.log 2>&1 &
wait
echo DONE
