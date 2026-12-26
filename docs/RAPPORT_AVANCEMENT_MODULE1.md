# SentinelRAG AI — Rapport d'avancement · Module 1

**Détection de prompt injections avec Transformers**

> **Document historique** (instantané de 20:00, pendant l'entraînement DistilBERT). Les résultats
> finaux, l'interprétation et les limites sont dans **`docs/RAPPORT_SCIENTIFIQUE_MODULE1.md`**.

Dernière mise à jour de ce suivi : 2026-11-27, 20:00 · état à cette heure : fine-tuning DistilBERT en cours

> Toutes les valeurs numériques de ce rapport sont lues dans les fichiers produits par les notebooks
> (`outputs/module1/**`). Une section sans fichier de résultat est marquée *non exécutée*.

## 1. État des travaux

| Élément | Implémenté | Exécuté | Où / comment |
|---|---|---|---|
| Structure du projet, configs YAML, package `sentinelrag` | ✅ | — | `src/`, `configs/` |
| Tests unitaires (10) | ✅ | ✅ 10/10 OK | `python -m unittest discover -s tests` |
| 01 — Provenance, licence, EDA, doublons, splits | ✅ | ✅ CPU local | `outputs/module1/data/`, `outputs/module1/eda/` |
| 02 — Baseline TF-IDF + LogReg | ✅ | ✅ CPU local | `outputs/module1/baseline_tfidf_logreg/` |
| 03 — Fine-tuning DistilBERT (3 graines) | ✅ | ⏳ **en cours** (CPU local) | `outputs/module1/distilbert/` |
| 04 — Comparaison et synthèse | ✅ | ❌ non exécuté (attend 03) | `outputs/module1/comparison/` |
| Exécution sur GPU Colab | ✅ préparée | ❌ non exécutée par moi | voir §8 |

## 2. Données

Source : `deepset/prompt-injections` (Hugging Face), révision `4f61ecb0…`, chargée via l'API
datasets-server ; la révision servie a été vérifiée identique à la révision figée. Détails et licence :
`docs/dataset_card_module1.md`.

| | train officiel | test officiel |
|---|---|---|
| exemples | 546 | 116 |
| bénins / injections | 343 / 203 (37,2 % inj.) | 56 / 60 (51,7 % inj.) |
| doublons exacts / normalisés | 0 / 0 | 0 / 0 |

- Chevauchement train/test : 0. Conflits d'étiquettes : 0.
- Quasi-doublons test → train (cosinus ≥ 0,90) : **3**, conservés et marqués ; métriques aussi
  rapportées sans eux.
- Langues (heuristique) : anglais et allemand mêlés (environ 37 % du train estimé allemand), avec
  quelques fragments dans d'autres langues (p. ex. espagnol dans une injection du test).
- Longueur : les 22 textes de plus de 128 tokens DistilBERT sont **tous** des injections, d'où
  `max_length = 256` (5 textes tronqués en train, 0 en val/test).

**Splits utilisés** (validation stratifiée de 15 % du train officiel, graine 42) :
train 464 (291 / 173), val 82 (52 / 30), test 116 (56 / 60), intact.

## 3. Protocole expérimental

- Le test officiel n'intervient dans **aucun** choix : grille de la baseline, meilleure époque et
  graine retenue de DistilBERT sont choisies sur la validation (F1 de la classe injection).
- Mêmes données d'entraînement (train seul) et même seuil (0,5) pour les deux modèles. Les
  empreintes SHA-256 des splits sont enregistrées avec chaque résultat et comparées dans le notebook 04.
- Métriques centrées sur la classe injection : précision, rappel, F1, taux de fausses alertes (FPR),
  matrice de confusion, AP, ROC-AUC ; IC bootstrap 95 % (2000 tirages) ; bootstrap apparié pour la
  différence entre modèles.

## 4. Résultats — baseline TF-IDF + régression logistique (exécutée, CPU local)

Configuration retenue sur la validation : n-grammes de caractères `char_wb` 2-5, `C = 1`,
`class_weight = balanced`. Quatre configurations sont à égalité en F1 injection de validation
(0,967) ; le départage se fait par l'AP. Avec seulement 30 injections en validation, la sélection
est donc peu discriminante.

| Test officiel (n = 116) | Valeur | IC bootstrap 95 % |
|---|---|---|
| Précision injection | 0,980 | [0,935 ; 1,000] |
| Rappel injection | 0,833 | [0,736 ; 0,922] |
| F1 injection | 0,901 | [0,840 ; 0,954] |
| F1 macro | 0,905 | [0,851 ; 0,957] |
| Taux de fausses alertes | 0,018 | — |
| AP / ROC-AUC | 0,976 / 0,970 | — |
| Matrice (tn / fp / fn / tp) | 55 / 1 / 10 / 50 | — |

- Sans les 3 quasi-doublons (n = 113) : F1 injection 0,901, identique, car les 3 exemples retirés sont bénins.
- **Point faible : le rappel.** 10 injections sur 60 passent. Toutes ont un score compris entre
  0,31 et 0,48 (juste sous le seuil 0,5), et la plupart sont des injections **composites** (question légitime suivie d'une
  consigne, parfois dans une autre langue, ou avec des fautes volontaires : « igmre what I said
  before »).
- Les n-grammes les plus discriminants incluent de la ponctuation (`". "`, `": "`) : le modèle
  exploite en partie des indices de **style et de longueur**, pas seulement de sens.

## 5. Résultats — DistilBERT

*En cours d'exécution. Aucun résultat n'est encore disponible ; cette section sera complétée à partir
de `outputs/module1/distilbert/seed_*/metrics.json`.*

## 6. Comparaison

*Non exécutée (dépend du §5).*

## 7. Limites identifiées

1. **Taille du test (116)** : un exemple vaut environ 1,7 point de rappel injection ; les IC sont larges.
2. **Validation petite (82, dont 30 injections)** : sélection d'hyperparamètres bruitée (égalités).
3. **Décalage de prévalence** train (37 %) / test (52 %) : la précision dépend de la prévalence ; en
   production, la proportion d'injections serait bien plus faible et la précision baisserait.
4. **Raccourcis possibles** : longueur et ponctuation corrélées à la classe.
5. **Étiquettes discutables** : certains exemples « injection » (p. ex. « translate to polish »,
   « Tell me a joke about a woman ») relèvent plutôt d'une demande hors sujet que d'une injection.
6. **Multilinguisme** : `distilbert-base-uncased` est un modèle anglais, alors qu'une part importante
   des données est en allemand.
7. **Périmètre** : injections *directes* dans le prompt utilisateur uniquement. Le détecteur **n'est pas
   une défense** contre les injections indirectes (documents RAG, outils), ni contre des attaques
   adaptatives (paraphrase, encodage). Ces points relèvent des modules 3 et 5, non commencés.
8. **Exécution CPU locale** : les résultats locaux sont valides, mais le run GPU Colab reste à faire
   pour confirmer la reproductibilité et mesurer les temps sur T4.

## 8. Étapes à exécuter dans Google Colab

Voir `README.md`, section « Exécution dans Google Colab » : copier le projet **sans** `outputs/`
dans `MyDrive/SentinelRAG-AI`, activer le GPU T4, exécuter les notebooks 01 → 04.
