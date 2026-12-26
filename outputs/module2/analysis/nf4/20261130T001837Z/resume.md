# Décalage NF4 → benign (zero-shot, validation)

- Accord des décisions : 0.817 ; changements injection → benign : 15, benign → injection : 0
- ROC AUC fp16 0.972 → NF4 0.945 (Δ -0.028, IC95 [-0.087 ; +0.024]) ; Spearman des marges 0.792
- Décalage de marge médian : -3.05 nats ; accord après retrait (oracle) : 0.829

| classe | n | Δ marge (moy.) | Δ log P(benign) | Δ log P(injection) |
|---|---|---|---|---|
| benign | 52 | -2.129 | 0.000 | -2.129 |
| injection | 30 | -17.898 | 6.972 | -10.926 |

Lecture : AUC conservée et Spearman élevé → surtout un biais de marge ; AUC en baisse → perte d'information discriminante.
