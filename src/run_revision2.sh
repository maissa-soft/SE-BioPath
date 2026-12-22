#!/usr/bin/env bash
# Revision 2 -- all new experiments, in the recommended order (run from src/, one heavy job at a time).
# Each step skips folds that are already done, so the script can be stopped and restarted.
set -e

# 0. analyses that need no retraining (already run for the revised article; minutes)
python review2_h3_bestbaseline.py           # M4: H3 against the baselines of Table 2
python review2_primary.py                  # M4: 5 primary hypotheses + Holm
python review2_calibration.py              # M6: calibration, Brier, tertiles, METABRIC DCA

# 1. fast linear / tree baselines (CPU, < 1 h each)
python review2_linear.py modalities --models ridge mlp          # M2, pooled linear
python review2_linear.py metabric --endpoint os                 # M3
python review2_linear.py metabric --endpoint dss                # M3
python review2_linear.py gbm --trials 20                        # M5 (pip install xgboost optuna)

# 2. deep ablations of the final model (about 1 h 30 per variant on 2 CPU cores, 10 min on a GPU)
python review2_ablations33.py --variants A_noSE A_norank A_mlp A_flat A_rand          # M1
python review2_ablations33.py --variants M_clin M_clinrep M_clinrep_expr M_clinrep_alt # M2, deep

# 3. confirmatory split never looked at (fold seed 31): final model, no-report model and the ablations
python review2_ablations33.py --variants T3 T0 A_noSE A_norank A_mlp A_flat A_rand --fold-seed 31

# 4. statistics and LaTeX rows for the article
python review2_stats.py
python review2_stats.py --fold-seed 31
