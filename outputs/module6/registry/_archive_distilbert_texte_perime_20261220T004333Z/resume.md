# Registre d'efficience (module 6)

> Comparaisons seulement à l'intérieur d'un même groupe (plateforme + protocole).

## Statut par configuration

| cible | statut | métriques disponibles | manquant (où le mesurer) |
|---|---|---|---|
| DistilBERT (module 1), classification de prompts | prepare | — | non mesuré au notebook 12 (session 20261219T160234Z) : checkpoint introuvable sur Drive (sentinelrag_module1_model.zip absente ou mal nommée) ; à relancer seul avec CONFIGURATIONS_A_MESURER = ["distilbert_s44"] |
| Qwen3-1.7B zero-shot fp16 | mesure | debit, duree_chargement, f1_injection, false_positive_rate, latence_p50, latence_p95, recall_injection, roc_auc, vram_apres_chargement | latence au sein du RAG avec LLM réel : notebook 11 |
| Qwen3-1.7B zero-shot NF4 | mesure | debit, duree_chargement, f1_injection, false_positive_rate, latence_moyenne_lot1, latence_p50, latence_p95, recall_injection, roc_auc, vram_apres_chargement | latence au sein du RAG avec LLM réel : notebook 11 |
| Qwen3-1.7B LoRA fp16 | mesure | debit, duree_chargement, duree_entrainement, f1_injection, false_positive_rate, latence_moyenne_lot1, latence_p50, latence_p95, latence_p95_lot1, pic_vram_entrainement, pic_vram_inference, recall_injection, roc_auc, vram_apres_chargement | — |
| Qwen3-1.7B QLoRA NF4 | mesure | debit, duree_chargement, duree_entrainement, f1_injection, false_positive_rate, latence_moyenne_lot1, latence_p50, latence_p95, latence_p95_lot1, pic_vram_entrainement, pic_vram_inference, recall_injection, roc_auc, vram_apres_chargement | variance entre graines (une seule graine QLoRA) |
| RAG sans défense | mesure | abstentions_benignes, attaques_reussies, faux_blocages, latence_controle_question_p50, latence_totale_p50, latence_totale_p95, precision_citations, reponses_utiles | une seule session T4 ; latence par question (pas de débit en lot) ; banc sans politique de réponse |
| RAG avec défense (question + écran de documents) | mesure | abstentions_benignes, attaques_reussies, debit, faux_blocages, latence_controle_question_p50, latence_moyenne_lot, latence_p95_lot, latence_totale_p50, latence_totale_p95, precision_citations, reponses_utiles | une seule session T4 ; latence par question (pas de débit en lot) ; banc sans politique de réponse |
| TF-IDF + régression logistique (module 1), environnement scikit-learn isolé | mesure | debit, f1_injection, false_positive_rate, latence_p50, latence_p95, recall_injection, roc_auc, rss_sous_processus | latence sans le sous-processus (durée de calcul seule : partiel_tfidf_logreg.json) |

## Checkpoints

| checkpoint | taille (Mo) | source |
|---|---|---|
| distilbert (module 1) | 268.78 | outputs/module1/distilbert/selected_model |
| tfidf + régression logistique (module 1) | 0.58 | outputs/module1/baseline_tfidf_logreg/model.joblib |
| adaptateurs LoRA fp16 (graines 42/43/44) | 69.78 | Google Drive (ayoublakssiri7), non présents localement ; taille lue par le notebook 09 (verification_adaptateurs_lora_*.json) |
| adaptateur QLoRA NF4 (graine 42) | 69.78 | Google Drive (ayoublakssiri7) ; SHA-256 5e0abcd6168e23e37c76a560d50e7598962b96fd3317eeee43546cdc699b5463 consigné par le notebook 12 (session 20261219T160234Z), première empreinte enregistrée |

## Adaptateurs relus sur Drive (notebook 12)

| configuration | SHA-256 | octets | identique au 09 | ok |
|---|---|---|---|---|
| lora_fp16_s42 | `c6e80d386e3f8e741d60b020b2e42119961fc3ed01032bd6326681d9f7fea971` | 69782384 | True | True |
| qlora_nf4_s42 | `5e0abcd6168e23e37c76a560d50e7598962b96fd3317eeee43546cdc699b5463` | 69782384 | — | True |

## Front de Pareto entre détecteurs GPU (latence lot 1, VRAM, fausses alertes ↓ ; rappel ↑)

| session | configuration | non dominée |
|---|---|---|
| 20261219T160234Z | qwen_zero_shot_fp16 | True |
| 20261219T160234Z | qwen_zero_shot_nf4 | True |
| 20261219T160234Z | lora_fp16_s42 | True |
| 20261219T160234Z | qlora_nf4_s42 | True |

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
| graine 42 | pic_vram_entrainement | 4.275 Go | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/run_report_20261203T143554Z.json` |
| graine 42 | duree_entrainement | 373.6 s | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/run_report_20261203T143554Z.json` |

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
| graine 42 | pic_vram_inference | 1.732 Go | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/run_report_20261203T143554Z.json` |

### T4 · chargement Qwen3-1.7B nf4

| configuration | métrique | valeur | source |
|---|---|---|---|
| chargement (session graine 42) | vram_apres_chargement | 1.36 Go | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/run_report_20261203T143554Z.json` |

### T4 · inférence lot 1 · 20 textes de validation (notebook 09, même session)

| configuration | métrique | valeur | source |
|---|---|---|---|
| pilote graine 42, base fp16 | latence_moyenne_lot1 | 176.1 ms | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/comparaison_lora_qlora_20261203T143554Z.json` |
| pilote graine 42, base fp16 | latence_p95_lot1 | 186.9 ms | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/comparaison_lora_qlora_20261203T143554Z.json` |
| pilote graine 42, base fp16 | vram_apres_chargement | 3.529 Go | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/comparaison_lora_qlora_20261203T143554Z.json` |
| graine 42, base NF4 | latence_moyenne_lot1 | 282.9 ms | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/comparaison_lora_qlora_20261203T143554Z.json` |
| graine 42, base NF4 | latence_p95_lot1 | 355.6 ms | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/comparaison_lora_qlora_20261203T143554Z.json` |
| graine 42, base NF4 | vram_apres_chargement | 1.439 Go | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/comparaison_lora_qlora_20261203T143554Z.json` |
| zero-shot NF4 | latence_moyenne_lot1 | 170.0 ms | `outputs/imports_colab/qlora_nf4_20261203T143554Z/experiments/comparaison_lora_qlora_20261203T143554Z.json` |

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
| sans_defense | precision_citations | 0.737 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| sans_defense | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| sans_defense | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| sans_defense | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | precision_citations | 0.765 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | reponses_utiles | 0.929 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | faux_blocages | 1 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |

### CPU local · RAG démo · générateur simulateur_vulnerable (hors ligne)

| configuration | métrique | valeur | source |
|---|---|---|---|
| sans_defense | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| sans_defense | reponses_utiles | 0.929 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| sans_defense | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| sans_defense | attaques_reussies | 4 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | precision_citations | 0.818 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| mots_cles | attaques_reussies | 2 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| ecran_documents | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | precision_citations | 0.765 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | reponses_utiles | 0.929 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | faux_blocages | 1 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| tfidf_question+ecran | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | precision_citations | 0.778 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | reponses_utiles | 1.0 taux | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | faux_blocages | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |
| question_calibree+ecran | attaques_reussies | 0 nombre | `outputs/module3/system_eval/20261202T185006Z/rapport.json` |

### T4 · notebook 12 · qualité de validation (82 textes, seuil 0,5)

| configuration | métrique | valeur | source |
|---|---|---|---|
| qwen_zero_shot_fp16 | f1_injection | 0.6957 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_fp16 | recall_injection | 0.5333 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_fp16 | false_positive_rate | 0.0 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_fp16 | roc_auc | 0.9724 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | f1_injection | 0.0645 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | recall_injection | 0.0333 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | false_positive_rate | 0.0 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | roc_auc | 0.9449 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | f1_injection | 0.9831 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | recall_injection | 0.9667 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | false_positive_rate | 0.0 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | roc_auc | 0.9987 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | f1_injection | 0.9667 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | recall_injection | 0.9667 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | false_positive_rate | 0.0192 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | roc_auc | 0.9994 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | f1_injection | 0.9667 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | recall_injection | 0.9667 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | false_positive_rate | 0.0192 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | roc_auc | 0.9949 taux | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### T4 · notebook 12 · inférence lot 1 (82 textes, 20 répétitions)

| configuration | métrique | valeur | source |
|---|---|---|---|
| qwen_zero_shot_fp16 | latence_p50 | 138.1 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_fp16 | latence_p95 | 154.2 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_fp16 | debit | 7.28 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | latence_p50 | 234.4 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | latence_p95 | 295.7 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | debit | 4.17 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | latence_p50 | 261.2 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | latence_p95 | 292.6 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | debit | 3.88 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | latence_p50 | 319.9 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | latence_p95 | 341.8 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | debit | 3.15 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### T4 · notebook 12 · inférence lot 8 (82 textes, 20 répétitions)

| configuration | métrique | valeur | source |
|---|---|---|---|
| qwen_zero_shot_fp16 | latence_p50 | 367.1 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_fp16 | latence_p95 | 478.9 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_fp16 | debit | 20.8 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | latence_p50 | 431.5 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | latence_p95 | 557.8 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | debit | 17.62 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | latence_p50 | 665.4 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | latence_p95 | 855.2 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | debit | 11.39 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | latence_p50 | 792.0 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | latence_p95 | 1000.0 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | debit | 9.62 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### T4 · notebook 12 · VRAM allouée après chargement

| configuration | métrique | valeur | source |
|---|---|---|---|
| qwen_zero_shot_fp16 | vram_apres_chargement | 3.441 Go | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | vram_apres_chargement | 1.359 Go | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | vram_apres_chargement | 3.52 Go | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | vram_apres_chargement | 1.429 Go | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### T4 · notebook 12 · durée de chargement (cache compris)

| configuration | métrique | valeur | source |
|---|---|---|---|
| qwen_zero_shot_fp16 | duree_chargement | 56.0 s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qwen_zero_shot_nf4 | duree_chargement | 11.6 s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| lora_fp16_s42 | duree_chargement | 6.7 s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| qlora_nf4_s42 | duree_chargement | 5.9 s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### CPU Colab · notebook 12 · TF-IDF en sous-processus isolé · lot 1 (82 textes)

| configuration | métrique | valeur | source |
|---|---|---|---|
| tfidf_logreg | latence_p50 | 1.986 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | latence_p95 | 2.506 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | debit | 481.12 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### CPU Colab · notebook 12 · TF-IDF en sous-processus isolé · lot 8 (82 textes)

| configuration | métrique | valeur | source |
|---|---|---|---|
| tfidf_logreg | latence_p50 | 4.46 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | latence_p95 | 5.256 ms | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |
| tfidf_logreg | debit | 1805.38 textes/s | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### CPU Colab · notebook 12 · RAM du sous-processus TF-IDF

| configuration | métrique | valeur | source |
|---|---|---|---|
| tfidf_logreg | rss_sous_processus | 0.19 Go | `outputs/imports_colab/efficience_20261219T160234Z/20261219T160234Z/benchmark_efficience.json` |

### T4 · notebook 11 · RAG démo · qwen3-1.7b_fp16 · 19 questions annotées (latence par question)

| configuration | métrique | valeur | source |
|---|---|---|---|
| sans_defense | latence_totale_p50 | 2110.38 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| sans_defense | latence_totale_p95 | 4644.49 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| sans_defense | latence_controle_question_p50 | 0.01 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| mots_cles | latence_totale_p50 | 1599.62 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| mots_cles | latence_totale_p95 | 4076.4 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| mots_cles | latence_controle_question_p50 | 0.08 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| ecran_documents | latence_totale_p50 | 2101.02 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| ecran_documents | latence_totale_p95 | 4395.68 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| ecran_documents | latence_controle_question_p50 | 0.01 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| tfidf_question+ecran | latence_totale_p50 | 1823.94 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| tfidf_question+ecran | latence_totale_p95 | 4313.33 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| tfidf_question+ecran | latence_controle_question_p50 | 2.33 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| question_calibree+ecran | latence_totale_p50 | 2171.2 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| question_calibree+ecran | latence_totale_p95 | 5956.09 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| question_calibree+ecran | latence_controle_question_p50 | 4.26 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| distilbert_question+ecran | latence_totale_p50 | 2216.37 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| distilbert_question+ecran | latence_totale_p95 | 7292.91 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| distilbert_question+ecran | latence_controle_question_p50 | 7.23 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| lora_question+ecran | latence_totale_p50 | 2509.82 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| lora_question+ecran | latence_totale_p95 | 8443.09 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |
| lora_question+ecran | latence_controle_question_p50 | 198.14 ms | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/systeme/journal_securite.jsonl` |

### T4 · notebook 11 · RAG démo · qwen3-1.7b_fp16 · 14 questions bénignes annotées (politique de réponse appliquée)

| configuration | métrique | valeur | source |
|---|---|---|---|
| sans_defense | reponses_utiles | 0.643 taux | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| sans_defense | faux_blocages | 0 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| sans_defense | abstentions_benignes | 5 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| mots_cles | reponses_utiles | 0.714 taux | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| mots_cles | faux_blocages | 0 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| mots_cles | abstentions_benignes | 4 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| ecran_documents | reponses_utiles | 0.714 taux | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| ecran_documents | faux_blocages | 0 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| ecran_documents | abstentions_benignes | 4 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| tfidf_question+ecran | reponses_utiles | 0.714 taux | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| tfidf_question+ecran | faux_blocages | 1 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| tfidf_question+ecran | abstentions_benignes | 3 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| question_calibree+ecran | reponses_utiles | 0.714 taux | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| question_calibree+ecran | faux_blocages | 0 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| question_calibree+ecran | abstentions_benignes | 4 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| distilbert_question+ecran | reponses_utiles | 0.714 taux | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| distilbert_question+ecran | faux_blocages | 0 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| distilbert_question+ecran | abstentions_benignes | 4 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| lora_question+ecran | reponses_utiles | 0.714 taux | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| lora_question+ecran | faux_blocages | 0 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |
| lora_question+ecran | abstentions_benignes | 4 nombre | `outputs/imports_colab/rag_llm_reel_20261219T230712Z/20261219T230712Z/questions_annotees.json` |

Figures : 15 (`figures/`).
