# Protocole pré-enregistré — pré-entraînement de SE-BioPath sur les 33 types de cancer TCGA

Fixé le 15 novembre 2026, avant tout téléchargement ou calcul. Il fait suite à l'extension à 12 cohortes, dont le modèle retenu est V2 (adaptateurs de cohorte).

## Question

L'extension à 12 cohortes a montré que le gain vient du nombre de types de cancer vus à l'entraînement. Ajouter les 20 autres études TCGA améliore-t-il encore les 12 cohortes évaluées et METABRIC ?

## Données

- **Cohortes auxiliaires.** Ce sont les 20 études PanCanAtlas 2018 restantes : ACC, CHOL, DLBC, ESCA, GBM, KICH, KIRC, KIRP, LAML, LGG, MESO, PAAD, PCPG, PRAD, SARC, TGCT, THCA, THYM, UCS et UVM. Avec les 12 cohortes, on obtient 32 études, soit 33 types de cancer (COAD et READ sont réunis).
  - Patients retenus : survie globale valide, RNA-seq, mutations, CNA, échantillon primaire. LAML est gardée telle quelle si cBioPortal la marque « Primary ».
  - Clinique : âge, sexe, stade AJCC, T, N, M et grade, quand ils existent. Une variable présente chez moins de 60 % des patients d'une cohorte est codée « non applicable » pour cette cohorte (règle existante).
  - Aucun minimum d'événements n'est exigé. Une cohorte sans décès ne contribue pas à la vraisemblance de Cox stratifiée.
- **Rôle des cohortes auxiliaires.** Tous leurs patients sont dans l'entraînement de chaque pli externe et de chaque split interne. Ils ne sont jamais évalués.
- **Évaluation.** Elle porte sur les 12 cohortes, avec les mêmes plis externes (StratifiedKFold(5, seed 2024)). Les splits internes sont calculés exactement comme pour V2, sur les seuls patients des 12 cohortes. Ce sont donc les mêmes splits que V2, et le C interne est directement comparable.

## Variantes (liste fermée)

- **P0** : V2, 12 cohortes. Référence, résultats existants, non recalculée.
- **P1** : V2 entraîné sur les 32 études. L'embedding de cohorte passe à 32 niveaux.
- **P2** : P1, puis un fine-tuning par cohorte cible.
  - On part du modèle P1 et on entraîne sur les seuls patients d'entraînement de la cohorte, avec lr × 0,1.
  - La perte est la même : Cox + marge de rang.
  - Le nombre d'époques E ∈ {0, 3, 6} est choisi par cohorte et par pli externe, sur la CV interne (seed 0). En cas d'égalité, on garde le plus petit E.
  - Avec E = 0 partout, P2 = P1.

Hyperparamètres : même grille que V2 (tokens PCA, d = 32 ou 64), 3 seeds, 60 époques maximum, patience 10.

## Règle de décision

- Le modèle « 33 types » (P2) remplace V2 si son C interne moyen sur les 12 cohortes dépasse celui de V2 (0,6815). Sinon V2 reste le modèle final.
- P1 et P2 sont rapportés dans tous les cas, ainsi que leurs C de test.

## Tests

Ce sont les mêmes que pour l'extension :
- Différence moyenne sur les 12 cohortes, avec bootstrap hiérarchique, contre V2, contre chaque baseline et contre le meilleur baseline.
- Par cohorte : Nadeau–Bengio et bootstrap, avec correction de Holm.
- Ensemble par rangs avec CoxNet.

## Critères

- **Principal :** survie globale.
- **Secondaire :** DSS, seulement pour le modèle retenu et si le temps de calcul le permet.

## METABRIC

Un seul test du modèle retenu. Les patientes passent par l'adaptateur BRCA. Si P2 est retenu, il est affiné sur TCGA-BRCA, avec le E le plus souvent choisi pour BRCA dans les plis. Rien n'est ajusté sur METABRIC.
