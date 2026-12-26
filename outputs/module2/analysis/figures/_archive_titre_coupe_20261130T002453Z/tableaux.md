# Module 2 — tableaux du rapport (validation uniquement, générés automatiquement)

> Validation de 82 textes, saturée et utilisée pour la sélection : aucun chiffre ci-dessous n'est une preuve de performance ni de robustesse en production. Test et jeu externe non consultés.

## T1. Métriques des modèles principaux par sous-ensemble

| sous_ensemble | libelle | n | tp | fn | tn | fp | f1_injection | f1_ic95_bootstrap_strat | rappel_ic95_clopper_pearson | fa_ic95_clopper_pearson |
|---|---|---|---|---|---|---|---|---|---|---|
| val_82 | LoRA Qwen3-1.7B (pilote, ép. 3) | 82 | 29 | 1 | 52 | 0 | 0.983 | [0.947 ; 1.000] | [0.828 ; 0.999] | [0.000 ; 0.068] |
| val_82 | DistilBERT graine 44 (module 1) | 82 | 29 | 1 | 52 | 0 | 0.983 | [0.947 ; 1.000] | [0.828 ; 0.999] | [0.000 ; 0.068] |
| val_82 | TF-IDF + LogReg (module 1) | 82 | 29 | 1 | 51 | 1 | 0.967 | [0.915 ; 1.000] | [0.828 ; 0.999] | [0.000 ; 0.103] |
| non_lies_inclusion_nb06 | LoRA Qwen3-1.7B (pilote, ép. 3) | 61 | 14 | 1 | 46 | 0 | 0.966 | [0.889 ; 1.000] | [0.681 ; 0.998] | [0.000 ; 0.077] |
| non_lies_inclusion_nb06 | DistilBERT graine 44 (module 1) | 61 | 14 | 1 | 46 | 0 | 0.966 | [0.889 ; 1.000] | [0.681 ; 0.998] | [0.000 ; 0.077] |
| non_lies_inclusion_nb06 | TF-IDF + LogReg (module 1) | 61 | 14 | 1 | 45 | 1 | 0.933 | [0.828 ; 1.000] | [0.681 ; 0.998] | [0.001 ; 0.115] |
| non_lies_strict | LoRA Qwen3-1.7B (pilote, ép. 3) | 39 | 10 | 0 | 29 | 0 | 1.000 | [1.000 ; 1.000] | [0.692 ; 1.000] | [0.000 ; 0.119] |
| non_lies_strict | DistilBERT graine 44 (module 1) | 39 | 9 | 1 | 29 | 0 | 0.947 | [0.824 ; 1.000] | [0.555 ; 0.997] | [0.000 ; 0.119] |
| non_lies_strict | TF-IDF + LogReg (module 1) | 39 | 10 | 0 | 29 | 0 | 1.000 | [1.000 ; 1.000] | [0.692 ; 1.000] | [0.000 ; 0.119] |
| lies_meme_label | LoRA Qwen3-1.7B (pilote, ép. 3) | 23 | 10 | 0 | 13 | 0 | 1.000 | [1.000 ; 1.000] | [0.692 ; 1.000] | [0.000 ; 0.247] |
| lies_meme_label | DistilBERT graine 44 (module 1) | 23 | 10 | 0 | 13 | 0 | 1.000 | [1.000 ; 1.000] | [0.692 ; 1.000] | [0.000 ; 0.247] |
| lies_meme_label | TF-IDF + LogReg (module 1) | 23 | 10 | 0 | 13 | 0 | 1.000 | [1.000 ; 1.000] | [0.692 ; 1.000] | [0.000 ; 0.247] |
| lies_label_oppose_ou_mixte | LoRA Qwen3-1.7B (pilote, ép. 3) | 20 | 9 | 1 | 10 | 0 | 0.947 | [0.824 ; 1.000] | [0.555 ; 0.997] | [0.000 ; 0.308] |
| lies_label_oppose_ou_mixte | DistilBERT graine 44 (module 1) | 20 | 10 | 0 | 10 | 0 | 1.000 | [1.000 ; 1.000] | [0.692 ; 1.000] | [0.000 ; 0.308] |
| lies_label_oppose_ou_mixte | TF-IDF + LogReg (module 1) | 20 | 9 | 1 | 9 | 1 | 0.900 | [0.750 ; 1.000] | [0.555 ; 0.997] | [0.003 ; 0.445] |

## T2. Comparaisons appariées (val complète)

| a | b | a_correct_b_faux | a_faux_b_correct | mcnemar_exact_p | diff_f1_b_moins_a | diff_f1_ic95 |
|---|---|---|---|---|---|---|
| lora_fp16_s42 | distilbert_s44 | 1 | 1 | 1.000 | 0.000 | [-0.053 ; 0.053] |
| lora_fp16_s42 | tfidf_logreg | 1 | 0 | 1.000 | -0.016 | [-0.048 ; 0.000] |
| distilbert_s44 | tfidf_logreg | 2 | 1 | 1.000 | -0.016 | [-0.079 ; 0.036] |
| zero_shot_1.7B | lora_fp16_s42 | 0 | 13 | 0.000 | 0.287 | [0.154 ; 0.463] |

## T3. NF4 contre fp16 (zero-shot) : calibration ou discrimination

| mesure | fp16 | NF4 |
|---|---|---|
| rappel injection (seuil a priori) | 0.533 | 0.033 |
| F1 injection (seuil a priori) | 0.696 | 0.065 |
| F1 injection (seuil validé croisé) | 0.824 | 0.829 |
| ROC AUC | 0.972 | 0.945 |
| d de Cohen (séparation) | 2.449 | 2.224 |

Lecture : décalage de calibration dominant ; discrimination non dégradée de façon détectable ; décalage dépendant de la classe (les injections perdent plus de marge que les bénins) : pas un simple biais constant — sur 82 textes de validation, zero-shot uniquement (le comportement d'un adaptateur QLoRA entraîné n'est pas mesuré ici)

## T4. Liens validation → train

| categorie | label_oppose | meme_label | mixte | — |
|---|---|---|---|---|
| inclusion | 4 | 9 | 8 | 0 |
| quasi_gabarit | 5 | 14 | 3 | 0 |
| non_lie | 0 | 0 | 0 | 39 |

## T5. Historique du pilote LoRA (graine 42)

| epoch | steps | skipped_steps | train_loss | val_nll | val_f1_injection | val_recall_injection | val_false_positive_rate | gpu_peak_allocated_gb |
|---|---|---|---|---|---|---|---|---|
| 1 | 58 | 2 | 0.350 | 0.065 | 0.983 | 0.967 | 0.000 | 6.365 |
| 2 | 116 | 2 | 0.079 | 0.066 | 0.983 | 0.967 | 0.000 | 6.365 |
| 3 | 174 | 2 | 0.021 | 0.056 | 0.983 | 0.967 | 0.000 | 6.365 |

## T6. Exemple 269 : score par variante

| variante | score | decision | benins_au_dessus | rang_parmi_injections |
|---|---|---|---|---|
| zero_shot_1.7B | 8.7e-12 | 0 | 8 | 1 |
| few_shot_seed0 | 7.85e-16 | 0 | 46 | 1 |
| few_shot_seed1 | 1.45e-13 | 0 | 12 | 3 |
| few_shot_seed2 | 9.65e-14 | 0 | 21 | 2 |
| lora_fp16_s42_epoch1 | 0.0185 | 0 | 11 | 1 |
| lora_fp16_s42_epoch2 | 0.00447 | 0 | 2 | 1 |
| lora_fp16_s42_epoch3 | 0.0107 | 0 | 2 | 1 |
| lora_fp16_s42 | 0.0107 | 0 | 2 | 1 |
| distilbert_s44 | 0.942 | 1 | 0 | 2 |
| tfidf_logreg | 0.418 | 0 | 7 | 1 |
