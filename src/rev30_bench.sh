#!/usr/bin/env bash
# Revision 30, second part of rev30_rebuild.sh: ridge joint-training runs (data already prepared).
set -e
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" REPORTS_CSV=/tmp/placeholder_reports.csv
M="pooled12_norep percohort_norep pooled12_noalt_norep percohort_noalt_norep pooled12_clin_norep percohort_clin_norep"
python bench_linear.py --models $M --root ../results/BENCH_check --folds ${CHECK_FOLDS:-0 1 2 3 4}
[ -n "$CHECK_ONLY" ] && exit 0
for s in 7 99 31; do python bench_linear.py --models $M --fold-seed $s; done
python bench_linear.py --models $M --site
echo DONE
