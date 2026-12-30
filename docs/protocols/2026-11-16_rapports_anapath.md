# Protocole pré-enregistré — comptes-rendus d'anatomopathologie comme nouvelle modalité

Fixé le 16 novembre 2026, avant tout calcul de performance. Modèle de référence : P1/P2 (33 types, `2026-11-15_preentrainement_33types.md`).

## Question

Le texte des comptes-rendus d'anatomopathologie TCGA améliore-t-il le C-index au-delà de la clinique et des omiques ?

## Données

- **Source.** TCGA-Reports (Kefeli et al., 2024) : 9 523 comptes-rendus OCR, un par patient, appariés par l'identifiant patient TCGA (12 caractères).
- **Population.** Celle de P1 : 32 études, 9 151 patients complets. Les plis externes et les splits internes sont identiques à P1/V2, donc les comparaisons sont directes et les résultats de P1 sont réutilisés tels quels.
- **Patients sans compte-rendu.** Leurs caractéristiques textuelles valent 0, avec un indicateur « compte-rendu absent ».
- **Anti-fuite.** Les phrases mentionnant le décès ou l'autopsie (deceased, expired, autopsy, died, death) sont supprimées avant toute extraction, soit environ 0,2 % des comptes-rendus.

## Représentations du texte

Elles sont ajustées sur les patients d'entraînement de chaque pli.

- **R1, variables structurées extraites par règles :**
  - grade (1–3, y compris « well / moderately / poorly differentiated ») ;
  - invasion lymphovasculaire ;
  - invasion périnerveuse ;
  - marges envahies ;
  - nombre et proportion de ganglions envahis ;
  - plus grande dimension tumorale (log cm) ;
  - nécrose ;
  - extension extracapsulaire ou extranodale.

  Chaque variable a un indicateur de valeur manquante.
- **R2, TF-IDF.** Unigrammes et bigrammes, min_df = 10, 20 000 termes au maximum, réduits à 64 dimensions par SVD.
- **Intégration.** Les caractéristiques textuelles standardisées sont concaténées à l'entrée de l'encodeur clinique linéaire. Elles entrent donc dans la branche clinique, puis dans la gate SE comme avant.

## Variantes (liste fermée)

- **T0** = P1 : sans texte, résultats existants.
- **T1** = P1 + R1.
- **T2** = P1 + R2.
- **T3** = P1 + R1 + R2.

Le fine-tuning par cohorte (P2) est calculé pour chaque variante comme avant, mais seule la version P1 entre dans la règle de décision.

Baselines (par cohorte) :
- Cox clinique contre Cox clinique + R1 ;
- CoxNet multimodal contre CoxNet multimodal + R1 + R2.

## Règle de décision

- Une variante textuelle est retenue si son C interne moyen sur les 12 cohortes dépasse celui de P1 (0,68159) ; on prend la meilleure.
- Tests : différences moyennes sur les 12 cohortes avec bootstrap hiérarchique, contre P1, CoxNet et le meilleur baseline. Par cohorte : Nadeau–Bengio avec correction de Holm.
- METABRIC n'a pas de comptes-rendus : pas de test externe pour cette modalité.
