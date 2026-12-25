#!/usr/bin/env bash
# Revision 38: joint vs per-cohort ridge with the same block penalty (clinical penalty factor chosen by inner CV),
# on the main split (BENCH), outer-fold seeds 7, 99, 31 and site-grouped folds. Then: python rev38_blk_stats.py
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" REPORTS_CSV=${REPORTS_CSV:-/tmp/placeholder_reports.csv}
M="pooled12_blk_norep percohort_blk_norep pooled12_blk_noalt_norep percohort_blk_noalt_norep"
python bench_linear.py --models $M
for s in 7 99 31; do python bench_linear.py --models $M --fold-seed $s; done
python bench_linear.py --models $M --site
echo DONE
