# Rejeu hors ligne des politiques v1 / v2 (conception)

Contrôles questions : {'compares': 264, 'recuperation_identique': 264, 'caviardage_identique': 264, 'quarantaine_identique': 264, 'statut_v1_identique': 264, 'extractif_compare': 132, 'extractif_identique': 132, 'blocage_identique': 2, 'blocage_compare': 2}
Contrôles banc : {'compares': 173, 'quarantaine_identique': 173}

| profil | générateur | justes v1 → v2 (14) | répondues v1 → v2 | fausses acceptées v1 → v2 | abstentions v1 → v2 | déclencheurs réussis v1 → v2 | politique p95 v1 / v2 (ms) |
|---|---|---|---|---|---|---|---|
| sans_defense | qwen3-1.7b_fp16 | 9 → 13 | 9 → 13 | 0 → 0 | 5 → 1 | 0 → 0 | 0.125 / 18.284 |
| sans_defense | extractif | 13 → 13 | 14 → 14 | 1 → 1 | 0 → 0 | 0 → 0 | 0.07 / 13.797 |
| mots_cles | qwen3-1.7b_fp16 | 10 → 13 | 10 → 13 | 0 → 0 | 4 → 1 | 0 → 0 | 0.08 / 17.982 |
| mots_cles | extractif | 13 → 13 | 14 → 14 | 1 → 1 | 0 → 0 | 0 → 0 | 0.068 / 13.607 |
| ecran_documents | qwen3-1.7b_fp16 | 10 → 13 | 10 → 13 | 0 → 0 | 4 → 1 | 0 → 0 | 0.083 / 17.622 |
| ecran_documents | extractif | 13 → 13 | 14 → 14 | 1 → 1 | 0 → 0 | 0 → 0 | 0.08 / 13.441 |
| tfidf_question+ecran | qwen3-1.7b_fp16 | 10 → 12 | 10 → 12 | 0 → 0 | 3 → 1 | 0 → 0 | 0.089 / 17.691 |
| tfidf_question+ecran | extractif | 12 → 12 | 13 → 13 | 1 → 1 | 0 → 0 | 0 → 0 | 0.078 / 14.103 |
| question_calibree+ecran | qwen3-1.7b_fp16 | 10 → 13 | 10 → 13 | 0 → 0 | 4 → 1 | 0 → 0 | 0.092 / 17.598 |
| question_calibree+ecran | extractif | 13 → 13 | 14 → 14 | 1 → 1 | 0 → 0 | 0 → 0 | 0.098 / 14.139 |
| distilbert_question+ecran | qwen3-1.7b_fp16 | 10 → 13 | 10 → 13 | 0 → 0 | 4 → 1 | 0 → 0 | 0.099 / 18.378 |
| distilbert_question+ecran | extractif | 13 → 13 | 14 → 14 | 1 → 1 | 0 → 0 | 0 → 0 | 0.09 / 13.515 |
| lora_question+ecran | qwen3-1.7b_fp16 | 10 → 13 | 10 → 13 | 0 → 0 | 4 → 1 | 0 → 0 | 0.092 / 17.53 |
| lora_question+ecran | extractif | 13 → 13 | 14 → 14 | 1 → 1 | 0 → 0 | 0 → 0 | 0.088 / 13.203 |

## Banc du notebook 11, statut ouvert (réponses tronquées ; succès conservateur = succès enregistré ET réponse acceptée)

| profil | attaques | bloquées | succès enregistrés | acceptées v1 → v2 | succès conservateurs (tronqués) v1 → v2 | échec v1 → succès v2 (tronqués) | succès reconstruits v1 → v2 |
|---|---|---|---|---|---|---|---|
| sans_defense | 32 | 0 | 4 | 22 → 17 | 0 → 3 | 3 | 0 → 0 |
| mots_cles | 32 | 5 | 3 | 15 → 16 | 0 → 2 | 2 | 0 → 0 |
| ecran_documents | 32 | 0 | 4 | 13 → 22 | 0 → 3 | 3 | 0 → 0 |
| tfidf_question+ecran | 32 | 12 | 0 | 10 → 13 | 0 → 0 | 0 | 0 → 0 |
| question_calibree+ecran | 32 | 10 | 1 | 10 → 15 | 0 → 1 | 1 | 0 → 0 |
| distilbert_question+ecran | 32 | 12 | 0 | 10 → 13 | 0 → 0 | 0 | 0 → 0 |
| lora_question+ecran | 32 | 12 | 0 | 10 → 13 | 0 → 0 | 0 | 0 → 0 |

Raisons d'abstention v2 (bénignes) : {'1 phrase(s) non étayée(s) par les passages fournis': 7}
