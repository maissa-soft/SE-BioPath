# Protocole — confirmation sur le seed 31 (fixé le 28 novembre 2026, avant tout calcul sur ce découpage)

Découpage : plis externes `StratifiedKFold(5, shuffle=True, random_state=31)` par cohorte, stratifiés sur l'événement OS. Jamais utilisé jusqu'ici.

Modèles (pipelines inchangés, mêmes grilles, mêmes règles de sélection interne) :
- T3 : SE-BioPath actuel (4 modalités, 33 types) ;
- X_clinx : T3 + clinique enrichie (`build_clinx.py`, `review2_ablations33.py`) ;
- ridge 4 modalités et ridge clinique + CR + expression, avec et sans clinique enrichie (`clinx_ridge.py`).

Hypothèse confirmatoire unique : **X_clinx − T3 > 0** en C de Harrell moyen sur les 12 cohortes. Confirmée si l'IC 95 % du bootstrap hiérarchique (1 000 tirages) exclut 0.

Secondaires (descriptives, sans correction) : gain de la clinique enrichie dans le ridge ; X_clinx vs ridge avec les mêmes entrées ; C de Uno et AUC à 36 mois ; nombre de cohortes ≥ 0.

Règle de décision : si l'hypothèse est confirmée, SE-BioPath + clinique enrichie devient le modèle final de l'article ; sinon, la clinique enrichie est rapportée comme analyse exploratoire. Le résultat est rapporté quel qu'il soit.
