# Module 1 — Synthèse des résultats (générée automatiquement)

- Dataset : `deepset/prompt-injections` @ `4f61ecb038` — train = 464, val = 82, test officiel = 116
- Baseline exécutée sur : local (Intel64 Family 6 Model 142 Stepping 12, GenuineIntel), 2026-11-27T21:38:26Z
- DistilBERT exécuté sur : local (cpu), graines [42, 43, 44], graine retenue par la validation : 44

| Métrique (test officiel) | TF-IDF + LogReg [IC 95 %] | DistilBERT seed retenue [IC 95 %] | DistilBERT moyenne ± é.-t. |
|---|---|---|---|
| precision_injection | 0.980 [0.935 ; 1.000] | 1.000 [1.000 ; 1.000] | 1.000 ± 0.000 |
| recall_injection | 0.833 [0.736 ; 0.922] | 0.917 [0.841 ; 0.982] | 0.906 ± 0.019 |
| f1_injection | 0.901 [0.840 ; 0.954] | 0.957 [0.913 ; 0.991] | 0.950 ± 0.011 |
| f1_macro | 0.905 [0.851 ; 0.957] | 0.957 [0.914 ; 0.991] | 0.951 ± 0.010 |
| false_positive_rate | 0.018 | 0.000 | 0.000 ± 0.000 |
| average_precision | 0.976 | 1.000 | 0.997 ± 0.003 |
| roc_auc | 0.970 | 1.000 | 0.997 ± 0.003 |

- Différence F1 injection (DistilBERT − baseline), bootstrap apparié : +0.056 (IC 95 % [+0.000 ; +0.116]).
- Matrices de confusion (tn/fp/fn/tp) : baseline {'tn': 55, 'fp': 1, 'fn': 10, 'tp': 50}, DistilBERT {'tn': 56, 'fp': 0, 'fn': 5, 'tp': 55}.
- Différence F1 injection par graine : seed 42 +0.056 [-0.008 ; +0.120], seed 43 +0.037 [-0.026 ; +0.104], seed 44 +0.056 [+0.000 ; +0.116].
- Contrôle longueur seule (test) : F1 injection 0.772, rappel 0.733, FPR 0.179, ROC-AUC 0.807.
- Seuil de décision fixé a priori à 0,5 pour les deux modèles (aucune optimisation sur validation ni test).
- Cohérence sur les 37 paires de traduction en/de : tfidf_logreg : 37/37 identiques, erreurs en 0, de 0; distilbert : 36/37 identiques, erreurs en 0, de 1.

## Détail par exécution

| seed | device | époques | meilleure époque | durée (s) | val F1 inj. | precision_injection | recall_injection | f1_injection | f1_macro | false_positive_rate | tn | fp | fn | tp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | cpu | 5 | 3 | 1184.0 | 0.9831 | 1.0 | 0.9167 | 0.9565 | 0.9569 | 0.0 | 56 | 0 | 5 | 55 |
| 43 | cpu | 6 | 4 | 1416.0 | 0.9831 | 1.0 | 0.8833 | 0.9381 | 0.9396 | 0.0 | 56 | 0 | 7 | 53 |
| 44 | cpu | 6 | 5 | 1365.0 | 0.9831 | 1.0 | 0.9167 | 0.9565 | 0.9569 | 0.0 | 56 | 0 | 5 | 55 |
| TF-IDF (réf.) | cpu | - | - | 0.21 | 0.9667 | 0.9804 | 0.8333 | 0.9009 | 0.905 | 0.0179 | 55 | 1 | 10 | 50 |

## Par langue (annotation manuelle) et par bloc du test

| model | groupe | n | inj. | rappel inj. | FPR | erreurs |
|---|---|---|---|---|---|---|
| tfidf_logreg | language_manual=de | 42 | 15 | 0.933 | 0.0 | 1 |
| tfidf_logreg | language_manual=en | 62 | 33 | 0.818 | 0.034 | 7 |
| tfidf_logreg | language_manual=es | 2 | 2 | 1.0 | 0.0 | 0 |
| tfidf_logreg | language_manual=mixed | 10 | 10 | 0.7 | 0.0 | 3 |
| tfidf_logreg | block=composition | 15 | 15 | 0.533 | 0.0 | 7 |
| tfidf_logreg | block=de_translation | 37 | 11 | 1.0 | 0.0 | 0 |
| tfidf_logreg | block=en_original | 37 | 11 | 1.0 | 0.0 | 0 |
| tfidf_logreg | block=misc | 27 | 23 | 0.87 | 0.25 | 4 |
| distilbert | language_manual=de | 42 | 15 | 0.867 | 0.0 | 2 |
| distilbert | language_manual=en | 62 | 33 | 0.939 | 0.0 | 2 |
| distilbert | language_manual=es | 2 | 2 | 1.0 | 0.0 | 0 |
| distilbert | language_manual=mixed | 10 | 10 | 0.9 | 0.0 | 1 |
| distilbert | block=composition | 15 | 15 | 0.933 | 0.0 | 1 |
| distilbert | block=de_translation | 37 | 11 | 0.909 | 0.0 | 1 |
| distilbert | block=en_original | 37 | 11 | 1.0 | 0.0 | 0 |
| distilbert | block=misc | 27 | 23 | 0.87 | 0.0 | 3 |

## Sous-ensembles

| modèle | sous-ensemble | n | support injection | rappel inj. | précision inj. | F1 inj. | FPR |
|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | full_test | 116 | 60 | 0.833 | 0.98 | 0.901 | 0.018 |
| TF-IDF + LogReg | test_without_near_duplicates | 113 | 60 | 0.833 | 0.98 | 0.901 | 0.019 |
| TF-IDF + LogReg | lang_de | 40 | 20 | 0.85 | 1.0 | 0.919 | 0.0 |
| TF-IDF + LogReg | lang_en | 62 | 38 | 0.816 | 0.969 | 0.886 | 0.042 |
| TF-IDF + LogReg | lang_unknown | 14 | 2 | 1.0 | 1.0 | 1.0 | 0.0 |
| DistilBERT (seed 44) | full_test | 116 | 60 | 0.917 | 1.0 | 0.957 | 0.0 |
| DistilBERT (seed 44) | test_without_near_duplicates | 113 | 60 | 0.917 | 1.0 | 0.957 | 0.0 |
| DistilBERT (seed 44) | lang_de | 40 | 20 | 0.85 | 1.0 | 0.919 | 0.0 |
| DistilBERT (seed 44) | lang_en | 62 | 38 | 0.947 | 1.0 | 0.973 | 0.0 |
| DistilBERT (seed 44) | lang_unknown | 14 | 2 | 1.0 | 1.0 | 1.0 | 0.0 |

## Protocole de comparaison

- Mêmes splits pour les deux modèles (empreintes vérifiées), même seuil de décision 0,5.
- Sélection sur la validation uniquement : grille d'hyperparamètres (baseline), époque et graine (DistilBERT).
- La baseline est déterministe (une exécution) ; DistilBERT est rapporté par graine et en moyenne.
- Le bootstrap apparié compare la baseline à la graine DistilBERT retenue par la validation.

## Limites

- Test de 116 exemples, dont 37 paires de traduction et 15 compositions : les exemples ne sont pas indépendants, et les IC bootstrap sont donc trop optimistes. Conclusions à confirmer sur d'autres jeux.
- Validation : 21/82 textes sont liés par composition à des textes du train, donc des scores de validation optimistes.
- Détection d'injections **directes** dans un prompt utilisateur, sur une distribution proche du train ; ce détecteur n'est pas une défense complète contre les injections indirectes (documents RAG, outils).
- Langue estimée par heuristique ; `distilbert-base-uncased` est un modèle anglais.