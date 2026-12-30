# Protocole pré-spécifié — extension pan-cancer de SE-BioPath

Fixé le 14 novembre 2026, avant tout calcul sur les nouvelles cohortes. Aucun résultat de modèle n'a été consulté pour établir ces règles. Seul le recensement des données disponibles a été utilisé (`results/report/tcga_cohort_census.csv`).

## 1. Cohortes

| Niveau | Règle | Cohortes |
|---|---|---|
| Principales (hypothèse de l'article) | Les 4 cohortes gynécologiques, gardées quel que soit le résultat | BRCA, UCEC, CESC, OV |
| Extension (C-index rapporté) | Tumeur solide TCGA PanCanAtlas, ≥ 100 décès OS parmi les patients ayant RNA-seq + mutations + CNA, stade AJCC disponible pour ≥ 85 % des patients | HNSC, LUSC, SKCM, BLCA, LUAD, STAD, LIHC, COADREAD |
| Pré-entraînement (étape ultérieure) | Les 32 cohortes PanCanAtlas, sans labels | toutes |

Exclusions et justification :
- LGG et GBM : pas de stade AJCC.
- LAML : cancer hématologique.
- Les autres cohortes ont moins de 100 décès.

Le seuil de 100 décès donne environ 20 événements par pli de test.

## 2. Critères

- Principal : survie globale (OS).
- Secondaire : survie spécifique au cancer (DSS).

## 3. Variantes d'architecture évaluées (liste fermée)

- V0 : SE-BioPath conjoint, encodeur clinique linéaire (modèle actuel de l'article).
- V1 : fusion conditionnée par la clinique. FiLM / cross-attention clinique → tokens de pathways, et risque = Cox clinique (ajusté dans le pli) + résidu omique.
- V2 : V0 + adaptateurs par type de cancer (FiLM par cohorte) sur l'encodeur de pathways partagé.
- V3 : V1 + V2.

Chaque variante retenue sera accompagnée des ablations : sans le module ajouté, et avec des pathways aléatoires.

## 4. Baselines (par cohorte)

- CoxPH âge + stade (+ grade si disponible).
- CoxPH avec toutes les variables cliniques.
- CoxNet multimodal.
- Ensemble par rangs (modèle conjoint + CoxNet).

## 5. Protocole d'évaluation

- CV externe à 5 plis stratifiée sur l'événement (seed 2024), et CV interne à 3 plis pour les hyperparamètres et le nombre d'époques. Tout prétraitement est ajusté sur le train.
- Sélection de la variante finale : uniquement sur le C-index moyen de la CV interne, toutes cohortes confondues (moyenne des C-index par cohorte).
- Test unique de la variante finale sur METABRIC (OS et DSS), sans réglage.
- Toutes les variantes essayées seront rapportées, y compris celles qui échouent.
- Tests : Nadeau–Bengio corrigé + bootstrap, correction de Holm par cohorte, α = 0.05.
