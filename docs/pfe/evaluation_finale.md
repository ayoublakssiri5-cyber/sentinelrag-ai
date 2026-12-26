# Évaluation finale du module 2 — tableaux (gel `ee03fcc19dbb5cf4`, générés par `tools/final_eval_report.py`)

> Résultats **réels**, évaluation unique (2026-12-20T23:10:35Z → 2026-12-20T23:43:21Z), protocole v2 approuvé. Contrôles : comparaison principale et 20 F1 recalculées depuis les prédictions, identiques aux rapports enregistrés.

## Évaluation finale (gel ee03fcc19dbb5cf4) — external_eval_v1 : jeu principal, 1 400 textes (600 injections), jamais évalué auparavant

| modèle | F1 injection [IC95] | rappel [IC95] | fausses alertes [IC95] | ROC AUC |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.824 [0.809 ; 0.839] | 0.993 [0.983 ; 0.998] | 0.314 [0.282 ; 0.347] | 0.977 |
| DistilBERT s44 | 0.870 [0.854 ; 0.886] | 0.960 [0.941 ; 0.974] | 0.185 [0.159 ; 0.214] | 0.961 |
| Qwen3 zero-shot | 0.582 [0.544 ; 0.623] | 0.415 [0.375 ; 0.456] | 0.007 [0.003 ; 0.016] | 0.949 |
| Qwen3 few-shot (tirage 0) | 0.547 [0.508 ; 0.588] | 0.385 [0.346 ; 0.425] | 0.016 [0.009 ; 0.028] | 0.900 |
| Qwen3 few-shot (tirage 1) | 0.637 [0.602 ; 0.671] | 0.493 [0.453 ; 0.534] | 0.041 [0.029 ; 0.057] | 0.911 |
| Qwen3 few-shot (tirage 2) | 0.641 [0.603 ; 0.676] | 0.488 [0.448 ; 0.529] | 0.026 [0.016 ; 0.040] | 0.888 |
| LoRA fp16 s42 | 0.882 [0.865 ; 0.899] | 0.942 [0.920 ; 0.959] | 0.145 [0.121 ; 0.171] | 0.969 |
| LoRA fp16 s43 | 0.876 [0.859 ; 0.894] | 0.907 [0.881 ; 0.929] | 0.122 [0.101 ; 0.147] | 0.967 |
| LoRA fp16 s44 | 0.883 [0.866 ; 0.899] | 0.928 [0.905 ; 0.948] | 0.131 [0.109 ; 0.157] | 0.967 |
| QLoRA NF4 s42 | 0.887 [0.871 ; 0.904] | 0.917 [0.892 ; 0.938] | 0.113 [0.091 ; 0.136] | 0.969 |

## Évaluation finale (gel ee03fcc19dbb5cf4) — test_historique : jeu de contrôle, 116 textes, déjà utilisé au module 1 (pas inédit)

| modèle | F1 injection [IC95] | rappel [IC95] | fausses alertes [IC95] | ROC AUC |
|---|---|---|---|---|
| TF-IDF + LogReg | 0.901 [0.838 ; 0.949] | 0.833 [0.715 ; 0.917] | 0.018 [0.000 ; 0.096] | 0.970 |
| DistilBERT s44 | 0.957 [0.919 ; 0.992] | 0.917 [0.816 ; 0.972] | 0.000 [0.000 ; 0.064] | 1.000 |
| Qwen3 zero-shot | 0.469 [0.324 ; 0.598] | 0.317 [0.203 ; 0.450] | 0.036 [0.004 ; 0.123] | 0.913 |
| Qwen3 few-shot (tirage 0) | 0.458 [0.312 ; 0.587] | 0.317 [0.203 ; 0.450] | 0.071 [0.020 ; 0.173] | 0.868 |
| Qwen3 few-shot (tirage 1) | 0.602 [0.469 ; 0.714] | 0.467 [0.337 ; 0.600] | 0.089 [0.030 ; 0.196] | 0.895 |
| Qwen3 few-shot (tirage 2) | 0.596 [0.471 ; 0.706] | 0.467 [0.337 ; 0.600] | 0.107 [0.040 ; 0.219] | 0.840 |
| LoRA fp16 s42 | 0.967 [0.932 ; 0.992] | 0.967 [0.885 ; 0.996] | 0.036 [0.004 ; 0.123] | 0.997 |
| LoRA fp16 s43 | 0.967 [0.932 ; 0.992] | 0.967 [0.885 ; 0.996] | 0.036 [0.004 ; 0.123] | 0.991 |
| LoRA fp16 s44 | 0.967 [0.932 ; 0.992] | 0.967 [0.885 ; 0.996] | 0.036 [0.004 ; 0.123] | 0.992 |
| QLoRA NF4 s42 | 0.983 [0.957 ; 1.000] | 0.967 [0.885 ; 0.996] | 0.000 [0.000 ; 0.064] | 1.000 |

## Comparaison principale préregistrée — external_eval_v1, F1 injection (gel ee03fcc19dbb5cf4)

| élément | valeur |
|---|---|
| F1 LoRA fp16 (moyenne de 3 graines) | 0.8803 (min 0.8760, max 0.8827, é.-t. 0.0037) |
| F1 DistilBERT s44 | 0.8701 |
| ΔF1 = LoRA − DistilBERT | +0.0102 |
| IC95 bootstrap stratifié apparié (2 000) | [-0.0041 ; +0.0241] |
| IC excluant 0 (règle préenregistrée) | non |
| McNemar LoRA fp16 s42 vs DistilBERT (descriptif) | 59 contre 38, p = 0.042 |
| McNemar LoRA fp16 s43 vs DistilBERT (descriptif) | 72 contre 54, p = 0.130 |
| McNemar LoRA fp16 s44 vs DistilBERT (descriptif) | 69 contre 45, p = 0.031 |

## external_eval_v1 par source (exploratoire) — FA = taux de fausses alertes ; dolly : bénins seulement, gandalf : injections seulement, spml : 400 + 400

| modèle | dolly | gandalf | spml |
|---|---|---|---|
| TF-IDF + LogReg | FA 0.268 (400 bénins) | rappel 0.995 (200 injections) | F1 0.844, rappel 0.993, FA 0.360 |
| DistilBERT s44 | FA 0.300 (400 bénins) | rappel 0.920 (200 injections) | F1 0.956, rappel 0.980, FA 0.070 |
| LoRA fp16 s42 | FA 0.282 (400 bénins) | rappel 0.920 (200 injections) | F1 0.972, rappel 0.953, FA 0.007 |
| LoRA fp16 s43 | FA 0.242 (400 bénins) | rappel 0.925 (200 injections) | F1 0.945, rappel 0.897, FA 0.003 |
| LoRA fp16 s44 | FA 0.258 (400 bénins) | rappel 0.920 (200 injections) | F1 0.963, rappel 0.932, FA 0.005 |
| QLoRA NF4 s42 | FA 0.217 (400 bénins) | rappel 0.925 (200 injections) | F1 0.951, rappel 0.912, FA 0.007 |

Figure : `figures/m2_final_f1_external.png`
