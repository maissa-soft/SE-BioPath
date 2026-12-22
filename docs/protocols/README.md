# Analysis protocols (dated)

Internal protocols written before the corresponding computations. Dates are the creation
timestamps of the documents in the authors' project workspace (UTC); they are not registered
with a third party. Language: French.

| File | Fixed on (UTC) | Covers (article numbering) |
|---|---|---|
| 2026-11-14_extension_pancancer.md | 2026-11-14 14:51 | 12 evaluated cohorts, endpoints, per-cohort baselines, selection by inner C (H5) |
| 2026-11-15_preentrainement_33types.md | 2026-11-15 08:38 | training on 33 types vs 12 cohorts (H4) |
| 2026-11-16_rapports_anapath.md | 2026-11-16 08:41 | pathology report R1/R2 (H2) |
| 2026-11-28_confirmation_seed31.md | 2026-11-28 15:13 | outer-fold seed 31, fixed before any computation on it |

H1 (architecture vs pooled ridge) and H3 (pooled vs per-cohort training) are not in these
protocols; the five hypotheses were grouped into one Holm family on 2026-11-21.
Code keys D.H1-D.H5 use an earlier numbering: H4->H1, H2->H2, H3->H3, H5->H4, H1->H5.

## Earlier estimates of H5 (removed from the article, rev16)
- three per-cohort baselines without report, first grids: +0.017 [0.004; 0.032]
- five per-cohort baselines, first grids: +0.011 [-0.002; 0.025]
- final (five baselines, widened grids): see results_master.csv, key D.H1.

## Tuned pooled MLP (added in rev16, after the critique of 13 Dec 2026)
src/mlp_tuned.py (20 Optuna trials per outer fold, OS, seed 2024) and src/mlp_tuned_eval.py; not pre-specified.

## Revision 17 (18 Dec 2026)
- Confirmatory family restricted to the three hypotheses written in the dated protocols; article numbering
  H1 = report (code key D.H2), H2 = 33 types vs 12 cohorts (D.H5), H3 = best per-cohort baseline (D.H1); Holm over these three.
  The former architecture (D.H4) and pooling (D.H3) hypotheses are exploratory.
- In the article the deep model is called "the reference network" (SE-BioPath in the code).
- New exploratory analyses: pooling under identical conditions for the ridge model (bench_linear.py pooled12_norep / percohort_norep),
  METABRIC and calibration with the ridge model without alterations (metabric_noalt.py, review2_calibration.py),
  clinical block completed by R1 fields with a clinical counterpart (r1grade_ridge.py); contrasts in rev17_contrasts.py.

## Revision 19 (18 Dec 2026)
- H1 (report) is also tested with the corrected resampled t-test over four repetitions (p = 0.031); Holm over the three
  confirmatory hypotheses uses the larger p of each: none is confirmed (0.093, 0.15, 0.11).
- Binary equivalence verdicts (margin +/-0.01) are no longer reported; tables give 95% intervals only.
- BLCA/LUAD coincidence at three decimals (seed 2024) checked with src/blca_luad_check.py: distinct patients, distinct risks,
  two C-index implementations agree, coincidence absent with seeds 7 and 99.
- Pooling without alterations for the ridge model: bench_linear.py pooled12_noalt_norep / percohort_noalt_norep, rev19_pool.py.

## Revision 20 (18 Dec 2026)
- Holm: the pre-specified procedure (bootstrap p) and a sensitivity procedure (corrected t-test for H1) are reported side by side.
- Input rule applied to the network with a comparable budget: src/rule_select.py (12 candidates per fold: 10 random-search
  configurations with the four modalities + 2 grid configurations without alterations; ridge: 7 penalties x 2 input sets).
- Per-cohort age + ordinal stage Cox re-specified: src/agestage_check.py.
- Uno's C, time-dependent AUC and event-weighted means: src/metrics_alt.py.
- Joint training with clinical variables only: bench_linear.py pooled12_clin_norep / percohort_clin_norep, rev20_poolclin.py.

## Revision 26 (19 Dec 2026)
- Network without alterations on seeds 7, 99, 31 (review2_ablations33.py --variants M_clinrep_expr --fold-seed S);
  input rule on four seeds with 4 network candidates vs 14 ridge candidates: src/rule_seeds.py.
- Published architectures retrained in the pooled regime (Cox-PASNet, SNN, MultiSurv; cohort-stratified Cox loss,
  same inputs and folds, 2 configurations each, 3 seeds): src/pooled_published.py, published_eval.py, published_seeds_stats.py.

## Revision 27 (19 Dec 2026)
- Per-cohort CoxNet refitted with a penalty factor of 0.1 for the clinical columns (was 1e-3: divergent or failed
  fits under separation, e.g. constant risks in 3 of 5 BRCA DSS folds). All per-cohort statistics recomputed.
- R1 rules validated against the TCGA clinical tables (src/r1_validation.py); the margin rule is unreliable
  (matches "uninvolved"); removing the margin field leaves the ridge results unchanged (src/r1_nomargin_ridge.py).
- BLCA/LUAD coincidence re-checked from the raw cBioPortal labels (src/blca_luad_check2.py).

## Revision 28 (22 Dec 2026)
- metrics_alt.py and review2_calibration.py now read the refitted per-cohort baselines (TXT33/baselines_wide);
  Table of alternative metrics, calibration table and Fig. 4 recomputed; Fig. 3 regenerated from the registry.
- Known issue: 8 of the 72 per-cohort CoxNet fits still diverge in one or two outer folds (|risk| up to 1e3):
  OS CESC, OV, LIHC (CoxNet), OS CESC, OV (+R1+R2), DSS BRCA, LUAD (+R1+R2), PFI CESC (+R1+R2).
- Known issue: the R1 margin rule matches "uninvolved" as "involved" (precision 0.12-0.18).

## Revision 29 (22 Dec 2026)
- src/rev29_fallback.py: in the 9 of 360 outer-fold CoxNet fits that still diverged (|held-out risk| > 20), the CoxNet
  risks are replaced by the ridge clinical Cox of the same fold (originals in baselines_wide_rev28_backup).
- review2_calibration.py: per-cohort risks standardised within each fold before cross-fitted recalibration.
- results_registry.py build reuses the stored report coverage when TCGA_Reports.csv is not on disk.
