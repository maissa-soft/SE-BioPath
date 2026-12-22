# SE-BioPath — code complet

Code du modèle et de l'étude « What Improves Multimodal Cancer Survival Prediction? ».

Tous les scripts se lancent depuis `src/`. Ils lisent `../data`, `../resources` et `../final_model`, et écrivent dans `../results`.

```
SE-BioPath_code/
├── src/            tout le code Python
├── resources/      gene sets Hallmark (MSigDB) et voies Sanchez-Vega
├── final_model/    poids du modèle final (3 seeds) + featurizer + configuration
├── data/
│   ├── raw/        données brutes cBioPortal (créées par download_tcga.py)
│   ├── processed/  une table .pkl par cohorte (créée par prepare_data.py)
│   └── reports/    TCGA_Reports.csv (+ embeddings PubMedBERT)
├── results/        sorties des expériences
└── requirements.txt
```

## Installation

```
pip install -r requirements.txt
```

Fonctionne sur CPU (Python 3.11 ou plus récent, PyTorch). Prévoir environ 3,5 Go de mémoire par job d'entraînement, et lancer un seul job lourd à la fois.

## Pipeline, étape par étape

### 1. Données

| Script | Rôle |
|---|---|
| `download_tcga.py` | Télécharge les 32 études TCGA PanCanAtlas 2018 depuis le datahub cBioPortal (commit `86690e1`) : expression RSEM, mutations (MAF), copy-number GISTIC, tables cliniques. |
| `prepare_external.py` | Même chose pour METABRIC (validation externe). |

Pour les comptes-rendus, télécharger `TCGA_Reports.csv` (TCGA-Reports, Kefeli & Tatonetti 2024, Mendeley Data, DOI 10.17632/hyg5xkznpx.1). Le placer dans `data/reports/`.

Si tu as déjà les zips de données `SE-BioPath_final_data_*.zip`, décompresse-les dans `data/`. Les étapes 1 et 2 sont alors inutiles.

### 2. Prétraitement (sans apprentissage)

| Script | Rôle |
|---|---|
| `prepare_data.py` | Aligne les modalités par patient, applique les critères d'inclusion (OS valide, RNA-seq, mutations, CNA) et récupère le stade FIGO et ER/PR/HER2 dans les tables legacy. Écrit `data/processed/<COHORTE>.pkl`. |
| `embed_reports.py` | Optionnel : embeddings PubMedBERT des comptes-rendus (variantes T4/T5). |

### 3. Construction des variables (ajustée sur le pli d'entraînement seulement)

| Script | Rôle |
|---|---|
| `features.py` | Featurizer par cohorte : standardisation, tokens de voies (Hallmark + Sanchez-Vega), altérations, instabilité, clinique. |
| `joint_cv.py` (`JointFeaturizer`) | Featurizer multi-cohortes : standardisation par cohorte, tokens « activité » PCA, encodage clinique, `cat()` pour concaténer les cohortes. |
| `text_feats.py` | Comptes-rendus : filtre des phrases sur le décès et l'autopsie (`LEAK_STRICT=1` pour le filtre strict), **R1** (variables extraites par règles : grade, invasions, marges, ganglions, taille…) et **R2** (TF-IDF → SVD 64). |
| `text_feats_ext.py` | R1x : champs fins par type de cancer (annexe). |
| `txt33.py` (`TextJF`) | Ajoute les variables du compte-rendu au featurizer multi-cohortes : c'est le featurizer du modèle final. |

### 4. Modèle

| Fichier | Contenu |
|---|---|
| `models.py` | `SEBioPath` (encodeurs de tokens de voies + Transformer, encodeur clinique, porte SE cross-modale, tête de risque) ; `SEBioPathCond` (adapters FiLM par cohorte, utilisé par le modèle final) ; pertes `cox_loss`, `rank_margin_loss`, `hybrid_loss` ; baselines neuronales (`DeepSurvConcat`, `PathwaySparseNet`, `UnweightedMultimodalTransformer`). |

### 5. Entraînement et validation croisée imbriquée

| Script | Rôle |
|---|---|
| `train_utils.py` | `train_model` (early stopping interne, perte de Cox stratifiée par cohorte + rank loss), `predict`, `cindex`. |
| `run_cv.py` | Modèle par cohorte et ses ablations (composants, modalités) : `python run_cv.py --cohort BRCA`. |
| `joint_ext.py` | Modèle joint sur 12 types (variantes V0–V3). |
| `pretrain33.py` | Modèle joint sur 33 types (P1/P2) ; fonction `run_fold` (CV interne 3 plis, grille, 3 seeds). |
| `txt33.py` | **Modèle final**, 4 modalités, 33 types : `python txt33.py --variants T3`. Options : `--endpoint dss`, `--site` (plis groupés par site), `--fold-seed 7` (CV répétée). |
| `txt_oof.py` | Prédictions hors pli par cohorte. |
| `pooled_baselines.py` | Cox ridge et MLP pan-cancer, stratifiés par cohorte, mêmes entrées que le modèle final. |
| `sota_cv.py`, `fast_survpath.py` | SurvPath et MCAT réentraînés sur les mêmes plis (le code officiel doit être cloné à part). |
| `missing33.py` | Patients avec modalités manquantes (annexe D). |

### 6. Évaluation et statistiques

| Script | Rôle |
|---|---|
| `ext12_stats.py` | Bootstrap hiérarchique, Nadeau–Bengio, Holm. |
| `review_stats.py` | Tests d'équivalence (TOST ±0.01), C d'Uno, AUC dépendante du temps. |
| `paired_folds.py` | Comparaisons sur d'autres découpages (sites, seeds). |
| `r1_overlap.py` | Recouvrement entre compte-rendu et variables cliniques. |
| `site_eval.py` | Validation sur sites non vus. |
| `ext12_metabric.py`, `pre33_metabric.py`, `external_validation.py`, `added_value.py` | METABRIC : C, AUC, test du rapport de vraisemblance, decision curves. |
| `faithfulness.py` | Fidélité de l'attention sur les voies. |
| `analyze12.py`, `ext12_figs.py`, `review_tables.py`, `fig_dataset12.py` | Tableaux et figures de l'article. |

### 7. Modèle final publié

```
python train_final.py          # réentraîne sur tous les patients (3 seeds) -> final_model/
python predict_final.py BRCA   # -> final_model/predictions_BRCA.csv (patient, risque)
```

Le modèle publié a vu tous les patients TCGA. Ses performances de référence sont celles de la CV imbriquée, pas celles mesurées sur ces patients.

## Exemple minimal (reproduire le modèle final en CV)

```
cd src
python download_tcga.py && python prepare_data.py     # ou décompresser les zips de données
python txt33.py --variants T3 T0                       # final (T3) et sans compte-rendu (T0), ~1 h 30 chacun
python txt33.py --variants T3 T0 --summarise           # C-index par cohorte
python pooled_baselines.py --models ridge --types 33   # baseline ridge poolée
```

## Codes des variantes

| Code | Variante |
|---|---|
| T0 | sans compte-rendu |
| T1 | R1 |
| T2 | R2 |
| **T3** | **R1 + R2 (modèle final)** |
| T4 / T5 | + PubMedBERT |
| T6 | R1 + R1x + R2 |
| T3N | sans clinique |
| V0–V3 | conditionnement, 12 types |
| P1 / P2 | 33 types, sans / avec fine-tuning |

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
