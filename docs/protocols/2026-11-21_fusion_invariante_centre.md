# Protocole — fusion invariante au centre de prélèvement

Fixé le 21 novembre 2026, avant tout calcul de performance. Pipeline reconstruit depuis le GDC, architecture de référence B0.

## Question
Rendre chaque modalité invariante au centre (TSS) améliore-t-il le C-index sur des centres jamais vus ?

## Plis
Plis externes StratifiedGroupKFold(5, shuffle, seed 2024) groupés par TSS dans chaque cohorte ; splits internes groupés par centre (3 plis, seed 0) ; études auxiliaires toujours à l'entraînement.

## Variantes (liste fermée)
- R1 : B0 sans invariance.
- I1 : perte stratifiée par étude × centre, λ ∈ {0,25 ; 0,5}.
- I2 : adversaire de centre par modalité (inversion de gradient), conditionné à la cohorte et au stade, β ∈ {0,1 ; 0,3}.
- I3 : I1 + I2.
- Placebo : variante retenue avec centres permutés.
- Cox ridge poolée.

## Règle de décision
La meilleure de I1–I3 au C interne est retenue si elle dépasse R1 ; composant déclaré utile si (1) IC 95 % de la différence avec R1 > 0, (2) elle dépasse le placebo, (3) non-infériorité (marge 0,005) sur plis aléatoires. Toutes les variantes, le DSS et le résultat par cohorte sont rapportés.

## Résultat (ajouté après calcul, 21 novembre 2026)
R1 0,694 ; I2 (retenu) 0,693 ; I2 − R1 = −0,0002 [−0,002 ; +0,001], p = 0,67. Placebo identique. Négatif.
