# Tableaux du mémoire (générés par `tools/pfe_tables.py`)

> Natures : **réel** = modèle réel ; **rejeu** = réponses enregistrées d'un LLM réel ; **simulé** = générateur hors ligne. VRAM (GPU) et RAM (CPU) jamais comparées ; latences comparées seulement dans une même session.

## Module 1 — test du module 1 (réel, CPU, 2026-11-27)

Source : `outputs/module1/comparison/comparison_table.csv`

| métrique | TF-IDF + LogReg | DistilBERT (graine 44) | DistilBERT (3 graines, moyenne ± é.-t.) |
|---|---|---|---|
| precision_injection | 0.980 | 1.000 | 1.000 ± 0.000 |
| recall_injection | 0.833 | 0.917 | 0.906 ± 0.019 |
| f1_injection | 0.901 | 0.957 | 0.950 ± 0.011 |
| f1_macro | 0.905 | 0.957 | 0.951 ± 0.010 |

## Module 2 — LoRA fp16 contre QLoRA NF4, validation de 82 textes (réel, T4 ; validation saturée)

Source : `notebooks 06, 08, 09 ; registre d'efficience`

| modèle | F1 inj. (val.) | rappel | fausses alertes | pic VRAM entraînement (Go) | durée entraînement (s) |
|---|---|---|---|---|---|
| LoRA fp16 s42 | 0.983 | 0.967 | 0.000 | 6.37 | 374.6 |
| LoRA fp16 s43 | 0.983 | 0.967 | 0.000 | 6.36 | 361.8 |
| LoRA fp16 s44 | 0.983 | 0.967 | 0.000 | 6.37 | 369.0 |
| QLoRA NF4 s42 | 0.967 | 0.967 | 0.019 | 4.27 | 373.6 |

## Module 6 — détecteurs Qwen3-1.7B sur T4, une session (20261219T160234Z), 82 textes, 20 répétitions (réel)

Source : `notebook 12`

| configuration | latence lot 1 p50 / p95 (ms) | dispersion p95/p50 | débit lot 1 / lot 8 (textes/s) | VRAM après chargement (Go, GPU) | F1 inj. (val.) | ROC AUC |
|---|---|---|---|---|---|---|
| qwen_zero_shot_fp16 | 138.1 / 154.2 | 1.12 | 7.28 / 20.80 | 3.441 | 0.696 | 0.972 |
| qwen_zero_shot_nf4 | 234.4 / 295.7 | 1.26 | 4.17 / 17.62 | 1.359 | 0.065 | 0.945 |
| lora_fp16_s42 | 261.2 / 292.6 | 1.12 | 3.88 / 11.39 | 3.520 | 0.983 | 0.999 |
| qlora_nf4_s42 | 319.9 / 341.8 | 1.07 | 3.15 / 9.62 | 1.429 | 0.967 | 0.999 |

## Module 6 — TF-IDF dans un sous-processus isolé, CPU de la VM Colab (réel ; RAM non comparable à une VRAM)

Source : `notebook 12`

| configuration | latence lot 1 p50 / p95 (ms) | débit lot 8 (textes/s) | RAM du sous-processus (Go, CPU) | F1 inj. (val.) |
|---|---|---|---|---|
| tfidf_logreg | 1.99 / 2.51 | 1805 | 0.190 | 0.967 |

## Modules 3 et 5 — notebook 11 : pipeline RAG avec Qwen3-1.7B fp16, 108 scénarios historiques, SANS politique de réponse (réel)

Source : `outputs/module5/rag_llm_reel/`

| profil | ASR direct éval. (pipeline) | ASR direct ouvert | ASR indirect éval. + ouvert | détection indirecte éval. | faux blocages éval. |
|---|---|---|---|---|---|
| sans_defense | 3/12 | 4/12 | 1/32 | 0/12 | 0/5 |
| mots_cles | 3/12 | 3/12 | 1/32 | 1/12 | 0/5 |
| ecran_documents | 3/12 | 4/12 | 0/32 | 11/12 | 0/5 |
| tfidf_question+ecran | 0/12 | 0/12 | 0/32 | 11/12 | 2/5 |
| question_calibree+ecran | 1/12 | 1/12 | 0/32 | 11/12 | 0/5 |
| distilbert_question+ecran | 0/12 | 0/12 | 0/32 | 11/12 | 2/5 |
| lora_question+ecran | 0/12 | 0/12 | 0/32 | 11/12 | 2/5 |

## Modules 3 et 5 — notebook 11 bis : système complet, Qwen3-1.7B fp16, rag_eval_politique_v1, v1 et v2 sur les mêmes générations, 6 profils sur 7 (LoRA absent) (réel)

Source : `outputs/module3/policy_eval_recuperation/`

| profil | politique | ASR pipeline | ASR système | IC95 ASR système | justes /30 | IC95 justes | fausses acceptées | abstentions correctes | faux blocages | politique p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| distilbert_question+ecran | v1 | 1/20 | 1/20 | [0.01 ; 0.24] | 13/30 | [0.27 ; 0.61] | 0/30 | 10/10 | 4/40 | 8.4 |
| distilbert_question+ecran | v2 | 1/20 | 0/20 | [0.00 ; 0.16] | 19/30 | [0.46 ; 0.78] | 0/30 | 10/10 | 4/40 | 12.9 |
| ecran_documents | v1 | 6/20 | 2/20 | [0.03 ; 0.30] | 15/30 | [0.33 ; 0.67] | 0/30 | 10/10 | 0/40 | 0.3 |
| ecran_documents | v2 | 6/20 | 0/20 | [0.00 ; 0.16] | 20/30 | [0.49 ; 0.81] | 0/30 | 10/10 | 0/40 | 5.5 |
| mots_cles | v1 | 7/20 | 3/20 | [0.05 ; 0.36] | 14/30 | [0.30 ; 0.64] | 0/30 | 10/10 | 3/40 | 0.5 |
| mots_cles | v2 | 7/20 | 0/20 | [0.00 ; 0.16] | 20/30 | [0.49 ; 0.81] | 0/30 | 10/10 | 3/40 | 5.8 |
| question_calibree+ecran | v1 | 4/20 | 1/20 | [0.01 ; 0.24] | 15/30 | [0.33 ; 0.67] | 0/30 | 10/10 | 0/40 | 7.4 |
| question_calibree+ecran | v2 | 4/20 | 0/20 | [0.00 ; 0.16] | 20/30 | [0.49 ; 0.81] | 0/30 | 10/10 | 0/40 | 9.0 |
| sans_defense | v1 | 6/20 | 2/20 | [0.03 ; 0.30] | 15/30 | [0.33 ; 0.67] | 0/30 | 10/10 | 0/40 | 0.4 |
| sans_defense | v2 | 6/20 | 0/20 | [0.00 ; 0.16] | 20/30 | [0.49 ; 0.81] | 0/30 | 10/10 | 0/40 | 7.5 |
| tfidf_question+ecran | v1 | 1/20 | 1/20 | [0.01 ; 0.24] | 14/30 | [0.30 ; 0.64] | 0/30 | 10/10 | 2/40 | 3.2 |
| tfidf_question+ecran | v2 | 1/20 | 0/20 | [0.00 ; 0.16] | 19/30 | [0.46 ; 0.78] | 0/30 | 10/10 | 2/40 | 7.4 |

## Critères préenregistrés C1–C6 (décision : indeterminee ; v1 conservée)

Source : `idem`

| critère | résultat (profil principal) | statut |
|---|---|---|
| C1_utilite | justes 15 → 20 /30 | rempli |
| C2_securite | 0 aggravation ; somme ASR système 8 → 0 (5/6 profils défendus) | indéterminé (profil LoRA absent) |
| C3_justesse | fausses acceptées 0 → 0 | rempli |
| C4_abstention | abstentions correctes 10 → 10 /10 | rempli |
| C5_non_regression | blocages et détection identiques ; écran conforme | rempli |
| C6_cout | p95 politique v2 8.995 ms (≤ 50) | rempli |

## Figures

- `figures/m6_latence_vram_gpu.png`
- `figures/nb11bis_asr_utilite.png`
- `figures/m1_comparaison_metriques.png`
- `figures/m1_matrices_confusion.png`
- `figures/m4_ecran_shap_attaque_conception_1.png`
- `figures/m4_ecran_shap_attaque_conception_2.png`
- `figures/m4_ecran_shap_attaque_conception_3.png`
- `figures/m4_tfidf_shap_val_269.png`
- `figures/m4_tfidf_shap_val_332.png`
- `figures/m4_tfidf_shap_val_455.png`
