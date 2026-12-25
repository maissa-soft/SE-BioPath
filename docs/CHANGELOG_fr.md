## Révision 2 (rapport du relecteur, 21 novembre 2026)

Tous les scripts se lancent depuis `src/`. L'ordre conseillé est dans `src/run_revision2.sh`. Ne lancer qu'un seul job lourd à la fois.

| Point | Script | Données nécessaires | Sorties |
|---|---|---|---|
| M4 : H3 contre les baselines du tableau 2 | `review2_h3_bestbaseline.py` | non (prédictions hors-pli) | `results/report/review2_h3_bestbaseline.csv` |
| M4 : 5 hypothèses primaires + Holm | `review2_primary.py` | non | `results/report/review2_primary.csv` |
| M6 : calibration, Brier, tertiles, courbe de décision METABRIC | `review2_calibration.py` | non | `review2_calibration_*.csv`, `review2_strat_tcga.csv`, `review2_metabric.csv`, `fig_calibration.png`, `fig_km_tertiles.png`, `fig_dca_metabric_final.png` |
| M10 : figure « waterfall » | `fig_waterfall.py` | non | `fig_waterfall.pdf` |
| M2 (linéaire) : modalités en régime poolé | `review2_linear.py modalities` | oui | `results/REV2_POOLED_MOD/` |
| M3 : ridge / MLP poolés sur METABRIC | `review2_linear.py metabric --endpoint os\|dss` | oui | `results/EXTERNAL/metabric_pooled_*.json` |
| M5 : gradient boosting Cox (Optuna, 20 essais) | `review2_linear.py gbm` | oui (+ `xgboost`, `optuna`) | `results/REV2_GBM/` |
| M1 : ablations du modèle final poolé | `review2_ablations33.py --variants A_noSE A_norank A_mlp A_flat A_rand` | oui | `results/REV2_ABL33/` |
| M2 (profond) : modalités du modèle final | `review2_ablations33.py --variants M_clin M_clinrep M_clinrep_expr M_clinrep_alt` | oui | `results/REV2_ABL33/` |
| Pli confirmatoire jamais examiné | `review2_ablations33.py --variants T3 T0 A_... --fold-seed 31` | oui | `results/REV2_ABL33_seed31/` |
| Statistiques + lignes LaTeX | `review2_stats.py [--fold-seed 31]` | non | `review2_ablations33.csv`, `review2_modalities.csv`, `review2_tables.tex` |

- Les quatre premières lignes ont déjà été calculées pour l'article révisé.
- Les valeurs marquées **[run]** dans l'article viennent des autres scripts.
- Test rapide avant un long calcul : `python review2_ablations33.py --smoke --variants A_noSE`.

**Coût :** environ 1 h 30 par variante profonde sur 2 cœurs CPU, et environ 10 min sur un GPU. Les scripts linéaires prennent moins d'une heure chacun.

## Révision 3 — Cox à coefficients conditionnés par le cancer (hyper-réseau)

Le protocole est dans `docs/protocole_coefficients_conditionnes.md`.

| Script | Rôle |
|---|---|
| `src/varcoef_core.py` | Cœur des modèles : ridge poolée, ridge hiérarchique, faible rang, hyper-réseau. Ce fichier n'importe rien du projet. |
| `src/varcoef_selftest.py` | Vérification sur données synthétiques (≈ 1 min, sans données TCGA). |
| `src/embed_cancer_text.py` | Calcule les embeddings PubMedBERT des descriptions de cancers (`resources/cancer_descriptions.json`). |
| `src/review3_varcoef.py cv / loco / stats` | CV imbriquée, zéro-shot cancer par cancer, statistiques et figure des coefficients. |

Les sorties vont dans `results/REV3_VARCOEF/` et `results/report/review3_*`. Le pipeline complet a été testé de bout en bout sur un jeu synthétique au format des `.pkl`.

### Résultats de la révision 3 (21 novembre 2026)

- Les données ont été reconstruites avec `prepare_all_data.bat`, c'est-à-dire `download_tcga.py --all --legacy --reports` puis `prepare_data.py`. Elles sont identiques aux plis de l'article : mêmes patients, mêmes temps, 12/12 cohortes.
- Les résultats de `review3_varcoef.py` sont dans `results/REV3_VARCOEF.zip`, à décompresser dans `results/`. Les tableaux et la figure sont dans `results/report/review3_*`.

**C moyen sur les 12 cohortes (OS) :**

| Modèle | C moyen |
|---|---|
| R0 (ridge poolée) | 0,688 |
| H (ridge hiérarchique) | 0,695 |
| L | 0,691 |
| HM | 0,694 |
| HT | 0,692 |
| SE-BioPath final (pour mémoire) | 0,696 |

**Décision selon le protocole : échec de l'architecture.**
- HT, retenue par le C interne, ne bat pas H : −0,003 [−0,011 ; +0,004].
- Le zéro-shot est négatif : HM −0,004, HT −0,001, avec ΔC ≥ 0 dans 5 cohortes sur 12.
- La graine 31 n'a pas été utilisée.

**Résultat utile.** La ridge hiérarchique bat la ridge poolée (+0,0075 [+0,001 ; +0,014]) et égale le modèle profond (−0,0005 [−0,010 ; +0,009]).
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

## Revision 30 (22 Dec 2026)
- Cohort eligibility: a patient counts as sequenced only if present in the filtered PanCanAtlas mutation file.
  With this rule KIRC has 350 eligible patients and 93 OS deaths (505 and 167 without the mutation requirement)
  and stays auxiliary; the same rule gives the published BLCA (400/176) and LUAD (490/175) counts.
- Text-only revision; nine tables moved to an appendix; "published network" renamed "reference network".

## Révision 31 (22 déc. 2026)
- Entraînement conjoint du ridge refait sur les graines 7, 99, 31 et les plis par site (`rev30_rebuild.sh`, `rev30_bench.sh`,
  `rev30_joint_stats.py` -> `results/BENCH_seed*/`, `results/BENCH_SITE/`, `results/report/rev30_joint_stats.csv`).
  Contrôle : la reconstruction redonne les risques stockés du pli 0 (corrélation 1,000).
- Les modèles sans compte-rendu ne lisent pas le bloc rapport ; un fichier de comptes-rendus factice (`REPORTS_CSV`)
  suffit donc pour les relancer sans TCGA_Reports.csv.
- README en anglais, licence MIT, notes de révision déplacées ici.

## Révision 32 (22 déc. 2026)
- Tableaux supplémentaires dans un fichier séparé (`supplement.tex`, tableaux S1–S11).
- Tableau S2 « autres analyses » : protocoles indiqués (^p), distillation du compte-rendu (−0,003 [−0,006 ; 0,000])
  et test sur cancer jamais vu ajoutés ; réserve sur SurvPath/MCAT (par cohorte contre réseau poolé).
- Protocole du 21 novembre (coefficients conditionnés) ajouté à `docs/protocols/`.
- Bootstrap de l'entraînement conjoint à 1 000 tirages ; split principal identique au tableau 4.

## Révision 36 (22 déc. 2026)
- Analyses sur lames retirées de l'article et du dépôt (protocole lames supprimé de docs/protocols).
- Révision 37 : résultats de la reconstruction GDC retirés de l'article (mention qualitative en section 7) ; protocole lames remis dans docs/protocols.

## rev39 (22/12/2026)
- `src/bench_linear.py` : modèles `pooled12_blk_norep`, `percohort_blk_norep`, `pooled12_blk_noalt_norep`, `percohort_blk_noalt_norep` (facteur de pénalité du bloc clinique ∈ {1 ; 0,1 ; 0,01} choisi en CV interne avec λ, identique en conjoint et par cohorte).
- `src/rev38_blk.sh` (5 découpages : graines 2024, 7, 99, 31, plis par site) et `src/rev38_blk_stats.py` → `results/report/rev38_blk_stats.csv`.
- Résultat : conjoint − par cohorte à pénalité par bloc = +0,005 [−0,007 ; 0,016] (clin+expr+alt), +0,011 [−0,001 ; 0,023] (clin+expr) sur 4 graines ; le ridge par cohorte à pénalité par bloc gagne +0,036 sur le ridge à pénalité unique et égale CoxNet (+0,004 [−0,008 ; 0,016]).

## rev40 (22/12/2026)
- `src/bench_linear.py` : modèles avec compte-rendu `pooled12_rep`, `percohort_rep`, `pooled12_noalt_rep`, `percohort_noalt_rep` (pénalité unique) et `*_blk_rep` (le compte-rendu partage le facteur de pénalité de la clinique). Vérifié : avec TCGA_Reports.csv, `percohort_ridge` reproduit le résultat enregistré (corrélation 1,000).
- `src/rev40_rep.sh`, `src/rev40_rep_stats.py` → `results/report/rev40_rep_stats.csv` ; `src/rev39_expr_stats.py` → `results/report/rev39_expr_stats.csv`.
- Résultats (4 graines) : compte-rendu, ridge conjoint à pénalité par bloc +0,013 [0,004 ; 0,023] ; ridge par cohorte −0,002. Gain conjoint avec compte-rendu : +0,020 [0,010 ; 0,030] (bloc, 3 modalités) et +0,025 [0,014 ; 0,036] (bloc, sans altérations). Expression : +0,026 [0,013 ; 0,039].

## rev41 (24/12/2026)
- `src/bench_linear.py` : modèles à trois pénalités `pooled12_b3_noalt_rep`, `percohort_b3_noalt_rep` (facteurs clinique {1 ; 0,1}, R1 {1 ; 0,1}, R2 {1 ; 10}, choisis en CV interne avec λ) et variante R1 seul `*_b3_noalt_r1` ; blocs `r1`/`r2` séparés dans `make_blocks`.
- `src/rev41_b3.sh` (4 graines + plis par site) et `src/rev41_b3_stats.py` (contrastes pondérés, dont l'interaction compte-rendu × entraînement conjoint) → `results/report/rev41_b3_stats.csv`.
- Résultats (4 graines) : gain conjoint avec compte-rendu, trois pénalités +0,019 [0,005 ; 0,033] (site +0,031) ; R1 seul +0,021 [0,010 ; 0,033] (site +0,039). Compte-rendu par cohorte +0,001 ; conjoint +0,009. Interaction R1 × conjoint +0,010 [0,003 ; 0,018] ; R1+R2 × conjoint +0,008 [−0,005 ; 0,020].

## rev42 (25/12/2026)
- Les modèles par cohorte sans compte-rendu choisissaient le facteur clinique 0,01 dans 56 % des ajustements (168/300) ; la grille à trois pénalités s'arrêtait à 0,1. Nouveaux modèles `*_b3x_*` avec le facteur clinique {1 ; 0,1 ; 0,01} (`src/rev42_b3x.sh`, `src/rev42_b3x_stats.py` → `results/report/rev42_b3x_stats.csv`). Les ajustements par cohorte tournent dans deux processus `spawn` (résultats identiques à la version séquentielle, écart max des risques 5e-4).
- Résultats (4 graines) : gain conjoint avec compte-rendu +0,019 [0,005 ; 0,032] (site +0,031) ; R1 seul +0,017 [0,005 ; 0,029] ; compte-rendu par cohorte +0,002 ; interaction compte-rendu × conjoint +0,008 [−0,003 ; 0,018], R1 × conjoint +0,006 [−0,001 ; 0,013].
