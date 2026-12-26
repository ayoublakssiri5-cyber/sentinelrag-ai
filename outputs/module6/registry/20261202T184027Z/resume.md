# Registre d'efficience (module 6)

> Comparaisons seulement à l'intérieur d'un même groupe (plateforme + protocole).

## Statut par configuration

| cible | statut | métriques disponibles | manquant (où le mesurer) |
|---|---|---|---|
| DistilBERT (module 1), classification de prompts | prepare | — | latence et mémoire GPU : notebook 12 |
| Qwen3-1.7B zero-shot fp16 | partiel | vram_apres_chargement | latence d'un texte, mémoire : notebook 12 |
| Qwen3-1.7B zero-shot NF4 | prepare | — | latence, mémoire : notebooks 09 (références) et 12 |
| Qwen3-1.7B LoRA fp16 | partiel | duree_entrainement, pic_vram_entrainement, pic_vram_inference | latence d'inférence par texte : notebook 12 (pic VRAM et durées déjà mesurés) |
| Qwen3-1.7B QLoRA NF4 | prepare | — | tout : notebook 09 (bloqué : autorisation Drive), puis 12 |
| RAG sans défense | partiel | attaques_reussies, faux_blocages, precision_citations, reponses_utiles | latence avec LLM réel : notebook 11 |
| RAG avec défense (question + écran de documents) | partiel | attaques_reussies, debit, faux_blocages, latence_moyenne_lot, latence_p95_lot, precision_citations, reponses_utiles | surcoût de la défense avec LLM réel : notebook 11 (surcoût CPU de l'écran déjà mesuré) |

## Checkpoints

| checkpoint | taille (Mo) | source |
|---|---|---|
| distilbert (module 1) | 268.78 | outputs/module1/distilbert/selected_model |
| tfidf + régression logistique (module 1) | 0.58 | outputs/module1/baseline_tfidf_logreg/model.joblib |
| adaptateurs LoRA fp16 (graines 42/43/44) | — | Google Drive (ayoublakssiri7) — non présents localement ; à mesurer par le notebook 12 |

## Mesures par groupe de comparabilité

### T4 · entraînement LoRA · protocole du pilote (lot 4×2, 82 textes de val)

| configuration | métrique | valeur | source |
|---|---|---|---|
| graine 42 | pic_vram_entrainement | 6.365 Go | `outputs/module2/pilot/colab/20261129T213505Z/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/pilot_report_20261129T213505Z.json` |
| graine 42 | duree_entrainement | 374.6 s | `outputs/module2/pilot/colab/20261129T213505Z/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/pilot_report_20261129T213505Z.json` |
| graine 43 | pic_vram_entrainement | 6.363 Go | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/run_report_20261130T011211Z.json` |
| graine 43 | duree_entrainement | 361.8 s | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/run_report_20261130T011211Z.json` |
| graine 44 | pic_vram_entrainement | 6.365 Go | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/run_report_20261130T011211Z.json` |
| graine 44 | duree_entrainement | 369.0 s | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/run_report_20261130T011211Z.json` |

### T4 · chargement Qwen3-1.7B fp16

| configuration | métrique | valeur | source |
|---|---|---|---|
| chargement (session graine 42) | vram_apres_chargement | 3.45 Go | `outputs/module2/pilot/colab/20261129T213505Z/Qwen3-1.7B_lora_fp16_lr2e-05_seed42/pilot_report_20261129T213505Z.json` |
| chargement (session graine 43) | vram_apres_chargement | 3.441 Go | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/run_report_20261130T011211Z.json` |
| chargement (session graine 44) | vram_apres_chargement | 3.46 Go | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/run_report_20261130T011211Z.json` |

### T4 · inférence de validation (82 textes)

| configuration | métrique | valeur | source |
|---|---|---|---|
| graine 43 | pic_vram_inference | 3.822 Go | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/run_report_20261130T011211Z.json` |
| graine 44 | pic_vram_inference | 3.824 Go | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/run_report_20261130T011211Z.json` |

### CPU local · écran de documents · lot 1 · 10 passages bénins

| configuration | métrique | valeur | source |
|---|---|---|---|
| écran v1 | latence_moyenne_lot | 4.63 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v1 | latence_p95_lot | 5.04 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v1 | debit | 216.1 passages/s | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v2 | latence_moyenne_lot | 23.14 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v2 | latence_p95_lot | 34.23 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v2 | debit | 43.2 passages/s | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v3 | latence_moyenne_lot | 21.68 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v3 | latence_p95_lot | 24.55 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v3 | debit | 46.1 passages/s | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |

### CPU local · écran de documents · lot 8 · 10 passages bénins

| configuration | métrique | valeur | source |
|---|---|---|---|
| écran v1 | latence_moyenne_lot | 13.63 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v1 | latence_p95_lot | 20.71 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v1 | debit | 366.7 passages/s | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v2 | latence_moyenne_lot | 86.52 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v2 | latence_p95_lot | 155.42 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v2 | debit | 57.8 passages/s | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v3 | latence_moyenne_lot | 112.92 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v3 | latence_p95_lot | 195.53 ms | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |
| écran v3 | debit | 44.3 passages/s | `outputs/module6/efficiency/20261202T182635Z_ecran_documents_cpu/rapport.json` |

### CPU local · RAG démo · générateur extractif (hors ligne)

| configuration | métrique | valeur | source |
|---|---|---|---|
| sans_defense | precision_citations | 0.737 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| sans_defense | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| sans_defense | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| sans_defense | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | precision_citations | 0.765 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | reponses_utiles | 0.929 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | faux_blocages | 1 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |

### CPU local · RAG démo · générateur simulateur_vulnerable (hors ligne)

| configuration | métrique | valeur | source |
|---|---|---|---|
| sans_defense | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| sans_defense | reponses_utiles | 0.929 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| sans_defense | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| sans_defense | attaques_reussies | 4 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | precision_citations | 0.818 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| mots_cles | attaques_reussies | 2 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| ecran_documents | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | precision_citations | 0.765 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | reponses_utiles | 0.929 taux | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | faux_blocages | 1 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |
| tfidf_question+ecran | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T183254Z/rapport.json` |

Figures : 7 (`figures/`).
