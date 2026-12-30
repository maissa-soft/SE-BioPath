# Protocole — Cox à coefficients conditionnés par le cancer (hyper-réseau)

Fixé le 21 novembre 2026, avant tout calcul sur les données réelles. Les scripts ont été vérifiés uniquement sur données synthétiques.

## Question

Le Cox ridge poolé utilise les mêmes coefficients pour les 33 types de cancer ; seul le risque de base change par cohorte. On pose deux questions :
1. Laisser les coefficients varier selon le cancer améliore-t-il la discrimination ?
2. Le faire au moyen d'une **description** du cancer (hyper-réseau) apporte-t-il plus qu'une simple hiérarchie statistique, et permet-il de prédire pour un cancer jamais vu ?

## Modèle

Prédicteur linéaire du patient i de la cohorte s :

η_i = x_i · β + x_i^dev · d_s

Le Cox est stratifié par cohorte. La matrice x^dev contient les colonnes autorisées à varier : soit toutes, soit clinique + compte-rendu. Ce choix est fait sur la CV interne.

| Variante | Écart d_s | Rôle |
|---|---|---|
| R0 | 0 | Cox ridge poolé (référence, réajusté sur les mêmes variables) |
| H | δ_s libre, pénalisé plus que β | contrôle statistique (ridge hiérarchique) |
| L | U · g(one-hot_s) | même réseau que HM/HT, mais la « description » est l'identité de la cohorte |
| HM | U · g(e_s), e_s = profil moléculaire du cancer | hyper-réseau, description moléculaire |
| HT | U · g(e_s), e_s = embedding texte de la description du cancer | hyper-réseau, description textuelle |

**Profil moléculaire e_s.** Il est calculé sans labels sur les patients d'entraînement :
- expression moyenne des 50 ensembles Hallmark ;
- fréquence de mutation des 10 voies de Sanchez-Vega ;
- scores d'instabilité médians ;
- âge moyen.

Ces 66 valeurs sont standardisées entre cohortes, puis réduites à 8 composantes principales.

**Description textuelle e_s.** On encode avec PubMedBERT la description factuelle du cancer (`resources/cancer_descriptions.json` : organe, histologie, altérations typiques, sans aucune mention de survie), puis on la réduit à 8 composantes principales.

## Données, plis, sélection

- **Données.** Mêmes entrées que le modèle final : clinique one-hot, R1 + R2, tokens ACP de l'expression, altérations. Mêmes 32 études ; les 12 cohortes évaluées sont les mêmes.
- **Plis.** Plis externes avec la graine 2024 (exploratoire). La graine 31 est scellée jusqu'à la décision. Les splits internes 3 plis sont ceux de SE-BioPath ; les études auxiliaires sont toujours dans l'entraînement.
- **Grilles de sélection :**
  - R0 : λ parmi 7 valeurs (0,03 à 30).
  - Les autres variantes reprennent le λ retenu pour R0.
  - H : λ_d = λ × {1, 3, 10, 30, 100}, croisé avec dev ∈ {tout, clinique + compte-rendu} (10 configurations).
  - L, HM, HT ont la même grille : rang ∈ {2, 4}, λ_d = λ × {0,3 ; 3}, λ_g ∈ {0,01 ; 0,03}, dev (16 configurations).
- **Entraînement.** Démarrage à chaud depuis la solution de R0. Les variantes non convexes (L, HM, HT) sont ajustées avec 3 graines dont on moyenne les risques standardisés.

## Règles de décision (fixées avant calcul)

**1. Hétérogénéité (contrôle).** On compare H à R0 sur la graine 2024 (exploratoire). C'est rapporté dans tous les cas.

**2. Variante architecturale.** A* est la meilleure variante parmi {L, HM, HT} selon le C interne moyen, sur la graine 2024. Aucun pli de test n'intervient dans ce choix.

**3. Confirmation sur la graine 31.** On ne relance que R0, H et A*, avec A* fixé à l'étape 2. On parle de **succès** si les trois conditions sont remplies :
- A* − R0 ≥ +0,007 en point, avec une borne inférieure de l'IC à 95 % > 0 (bootstrap hiérarchique) ;
- A* − H > 0 en point : l'architecture apporte plus que la hiérarchie statistique ;
- la même direction sur la graine 2024.

On ne parle de « gain robuste » que si A* − R0 ≥ +0,01 en point.

**4. Zéro-shot (LOCO).** Chaque cohorte évaluée est retirée à son tour, et les hyperparamètres sont figés depuis l'étape cv. Pour une cohorte jamais vue, H et L se réduisent à R0 ; seuls HM et HT peuvent prédire autrement. On rapporte HM − R0 et HT − R0 : ΔC moyen, IC bootstrap, nombre de cohortes avec un ΔC ≥ 0. On parle de succès si la borne inférieure de l'IC est > 0.

**5. Attribution.**
- HM ou HT > L : le gain vient de la description du cancer.
- L ≈ HM ≈ HT > H : le gain vient de la contrainte de faible rang.
- H ≈ A* : l'hétérogénéité est réelle, mais l'architecture n'apporte rien de plus qu'une ridge hiérarchique.

**6. Rapport.** Toutes les variantes sont rapportées, quel que soit le résultat, ainsi que :
- le C d'Uno et l'AUC dépendante du temps ;
- la figure des coefficients par cancer (âge, stade, grade, T, N, M, champs R1).

## Étape 2 (seulement en cas de succès)

On greffe la tête à coefficients conditionnés sur SE-BioPath :

risque = sortie profonde + x_clin+cr · d_s

Même protocole, avec le contrôle « T3 + ridge hiérarchique en ensemble ».

## Points de vigilance

- En CV, e_s (moléculaire) n'utilise que les patients d'entraînement.
- En LOCO, le profil de la cohorte retirée est calculé sur ses propres patients, sans labels. Ce point est transductif, comme pour METABRIC, et il est déclaré comme tel.
- Le prétraitement LOCO (ACP, TF-IDF, standardisation) est ajusté sur tous les patients, sans labels.
- Si HT gagne, vérifier qu'une description permutée entre cancers fait disparaître le gain (placebo).

## Commandes

Depuis `src/`, dans cet ordre :
```
python varcoef_selftest.py
python embed_cancer_text.py
python review3_varcoef.py cv
python review3_varcoef.py loco
python review3_varcoef.py stats
```
Puis, seulement après la décision de l'étape 2 :
```
python review3_varcoef.py cv --fold-seed 31
python review3_varcoef.py stats --fold-seed 31
```

## Temps de calcul

Sur données synthétiques (~2 000 patients), l'étape cv prend environ 7 min. Sur les données réelles, compter quelques heures sur CPU.

## Résultats attendus si l'idée est juste

H > R0 de quelques millièmes ; A* > H ; un zéro-shot positif dans une majorité de cohortes.
