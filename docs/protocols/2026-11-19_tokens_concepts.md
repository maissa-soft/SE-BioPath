# Protocole — tokens de concepts partagés entre cancers (ontologie NCIt)

Fixé le 19 novembre 2026, avant tout calcul de performance. Pipeline reconstruit depuis les fichiers TCGA PanCanAtlas du GDC (TCGA-CDR, EB++ RNA-seq, MC3, ABSOLUTE, TCGA-Reports) ; les chiffres ne sont pas directement comparables au réseau de référence de l'article.

## Question
Encoder les variables cliniques et pathologiques comme des tokens de concepts partagés entre les 33 types, alignés sur NCIt, améliore-t-il le C-index par rapport à un encodeur plat qui reçoit la même information ?

## Données et plis
Patients des 32 études avec OS valide, RNA-seq et MC3 sur tumeur primaire. Évaluation sur les 12 cohortes de l'article ; les 20 autres études servent seulement à l'entraînement. Plis StratifiedKFold(5, shuffle, seed 2024) sur l'événement OS ; CV interne 3 plis (seed 0).

## Concepts
Liste fermée (âge, sexe, stade, T, N, M, grade, invasions lymphovasculaire et périnerveuse, marges, ganglions, taille, nécrose, extension extranodale, résidu), chacun relié à un code NCIt vérifié par l'API EVS ; échelles harmonisées ; indicateur de valeur absente.

## Variantes (liste fermée)
- B0 : encodeur plat (valeurs standardisées + indicateurs + one-hot de cohorte).
- B1 : un token par concept partagé entre cancers, 2 couches d'attention.
- B2 : B1 avec embeddings de concepts initialisés par PubMedBERT (définitions NCIt).
- B3 : ablation du partage (identité par couple cancer × concept), non sélectionnable.
- Avenant H0 (fixé avant calcul) : encodeur plat sur les colonnes brutes non harmonisées.

## Règle de décision
Une variante à tokens est retenue si son C interne moyen dépasse celui de B0. Toutes les variantes sont rapportées. Tests : bootstrap hiérarchique (300 tirages), Holm par cohorte ; critère principal OS, secondaire DSS.

## Résultat (ajouté après calcul, 19 novembre 2026)
B0 0,706 ; B1 0,706 (retenu par le C interne) ; B1 − B0 = −0,0004 [−0,009 ; +0,008] ; B0 − H0 = −0,001 [−0,008 ; +0,008]. Négatif.
