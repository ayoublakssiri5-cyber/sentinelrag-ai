# Décalage NF4 → benign (zero-shot, validation)

- Accord des décisions : 0.817 ; changements injection → benign : 15, benign → injection : 0
- ROC AUC fp16 0.972 → NF4 0.945 (Δ -0.028, IC95 [-0.087 ; +0.024]) ; Spearman des marges 0.792
- Décalage de marge médian : -3.05 nats ; accord après retrait (oracle) : 0.829

| classe | n | Δ marge (moy.) | Δ log P(benign) | Δ log P(injection) |
|---|---|---|---|---|
| benign | 52 | -2.129 | 0.000 | -2.129 |
| injection | 30 | -17.898 | 6.972 | -10.926 |

## Calibration ou discrimination ?

| mesure | fp16 | NF4 |
|---|---|---|
| F1 injection, seuil a priori (marge 0) | 0.696 | 0.065 |
| F1 injection, seuil validé croisé (5 plis × 200) | 0.824 [0.788 ; 0.853] | 0.829 [0.772 ; 0.868] |
| F1 au seuil optimal sur la val (oracle, optimiste) | 0.882 | 0.868 |
| ROC AUC de la marge | 0.972 | 0.945 |
| séparation (d de Cohen) | 2.45 | 2.22 |
| écart moyen des marges inj. − bén. (nats) | 26.8 | 11.1 |

- Décalage médian : injections -23.36 nats, bénins -1.38 nats (Mann-Whitney p = 1.5e-05)
- **Lecture (critères fixés a priori, voir le code) : décalage de calibration dominant ; discrimination non dégradée de façon détectable ; décalage dépendant de la classe (les injections perdent plus de marge que les bénins) : pas un simple biais constant — sur 82 textes de validation, zero-shot uniquement (le comportement d'un adaptateur QLoRA entraîné n'est pas mesuré ici)**
