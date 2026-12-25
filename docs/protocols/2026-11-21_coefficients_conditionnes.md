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

**Profil moléculaire e_s.** Calculé sans labels sur les patients d'entraînement : expression moyenne des 50 ensembles Hallmark, fréquence de mutation des 10 voies de Sanchez-Vega, scores d'instabilité médians, âge moyen. Ces 66 valeurs sont standardisées entre cohortes, puis réduites à 8 composantes principales.

**Description textuelle e_s.** Encodage PubMedBERT de la description factuelle du cancer (`resources/cancer_descriptions.json` : organe, histologie, altérations typiques, sans mention de survie), réduit à 8 composantes principales.

## Données, plis, sélection

- **Données.** Mêmes entrées que le modèle final : clinique one-hot, R1 + R2, tokens ACP de l'expression, altérations. Mêmes 32 études ; mêmes 12 cohortes évaluées.
- **Plis.** Plis externes avec la graine 2024 (exploratoire). La graine 31 est scellée jusqu'à la décision. Splits internes 3 plis de SE-BioPath ; études auxiliaires toujours dans l'entraînement.
- **Grilles :** R0 : λ parmi 7 valeurs (0,03 à 30) ; les autres variantes reprennent ce λ. H : λ_d = λ × {1, 3, 10, 30, 100}, croisé avec dev ∈ {tout, clinique + compte-rendu}. L, HM, HT : rang ∈ {2, 4}, λ_d = λ × {0,3 ; 3}, λ_g ∈ {0,01 ; 0,03}, dev (16 configurations).
- **Entraînement.** Démarrage à chaud depuis R0. Les variantes non convexes (L, HM, HT) sont ajustées avec 3 graines dont on moyenne les risques standardisés.

## Règles de décision (fixées avant calcul)

1. **Hétérogénéité (contrôle).** H contre R0 sur la graine 2024 (exploratoire), rapporté dans tous les cas.
2. **Variante architecturale.** A* = meilleure variante parmi {L, HM, HT} selon le C interne moyen, graine 2024.
3. **Confirmation sur la graine 31** (R0, H et A* seulement). Succès si A* − R0 ≥ +0,007 avec borne inférieure de l'IC > 0, A* − H > 0, et même direction sur la graine 2024.
4. **Zéro-shot (LOCO).** Chaque cohorte évaluée est retirée à son tour, hyperparamètres figés. On rapporte HM − R0 et HT − R0 (ΔC moyen, IC bootstrap, cohortes avec ΔC ≥ 0). Succès si la borne inférieure de l'IC est > 0.
5. **Attribution.** HM ou HT > L : gain dû à la description ; L ≈ HM ≈ HT > H : gain dû au faible rang ; H ≈ A* : hétérogénéité réelle sans apport de l'architecture.
6. **Rapport.** Toutes les variantes sont rapportées, quel que soit le résultat, avec le C d'Uno, l'AUC dépendante du temps et la figure des coefficients par cancer.

## Points de vigilance

- En CV, e_s (moléculaire) n'utilise que les patients d'entraînement.
- En LOCO, le profil de la cohorte retirée est calculé sur ses propres patients, sans labels (transductif, déclaré).
- Si HT gagne, vérifier qu'une description permutée fait disparaître le gain (placebo).

## Commandes (depuis `src/`)

```
python varcoef_selftest.py
python embed_cancer_text.py
python review3_varcoef.py cv
python review3_varcoef.py loco
python review3_varcoef.py stats
```

## Résultat (ajouté après calcul, 21 novembre 2026)

Échec de l'architecture à l'étape 2 (A* = HT ne bat pas H ; A* − R0 < 0,007 ; zéro-shot non positif) : la graine 31 n'a pas été utilisée. H − R0 = +0,0075 [+0,0009 ; +0,0142]. Zéro-shot : HT − R0 = −0,0013 [−0,004 ; +0,0015] ; HM − R0 = −0,0038 [−0,008 ; +0,0005].
