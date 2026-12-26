# Module 2 : protocole des expériences restantes (préparé le 2026-11-30, non lancé)

Code commun : `src/sentinelrag/llm/experiment.py`. Configuration : `configs/module2_experiments.yaml`.
Notebooks : `dist/colab/08…12`. Ordre et ressources : `docs/ORDRE_EXECUTION_COLAB.md`.

## Principe : le protocole du pilote, sans modification

`spec_from_config(cfg, précision, graine)` reconstruit la configuration du pilote : learning rate 2·10⁻⁵,
3 époques, lots de 4 × 2 accumulations, warmup 0,1, LoRA r16/α32/dropout 0,05 sur 7 modules, GradScaler fp16,
garde-fou (NLL ×1,5 ou σ < 0,02, deux alertes de suite), sélection par F1 de validation puis NLL.
Les tests unitaires vérifient que :

- la spécification de la graine 42 redonne **exactement** le dossier et la configuration d'entraînement du
  notebook 06 ;
- les specs 43 et 44 ne diffèrent que par la graine ;
- la spec QLoRA ne diffère que par la précision.

**Aucune correction n'a été apportée au protocole.** Il n'y a donc pas de modification à justifier.

Ajouts sans effet sur ce qui est entraîné ou mesuré :

| Ajout | Rôle |
|---|---|
| `spec.json` (empreinte) | refuse une reprise avec une autre spécification (`ProtocolMismatch`) |
| `registry.jsonl` | journal en ajout seul : début, reprise, arrêt du garde-fou, fin |
| prédictions jamais remplacées | une époque refaite après une coupure écrit un fichier suffixé ; l'historique pointe vers le bon |
| `evaluation_validation.json`, `run_report_<session>.json` | écrits en création exclusive : une seule évaluation, un rapport par session |
| mesures d'efficience | durée par pas, pic de VRAM, latence d'évaluation par texte |

## Expérience 1 : répétabilité LoRA fp16 (notebook 08)

- **Graines 43 et 44**, l'une après l'autre, chacune dans son dossier `outputs/module2/experiments/<nom>/` et
  avec sa propre reprise.
- **Prérequis vérifiés par le notebook** :
  - pilote 6/6 critères, même révision du modèle ;
  - notebook 05 PRÊT avec 2·10⁻⁵ « stable » en fp16 ;
  - références zero-shot fp16 du pilote **relues**.
- **Comparaison des graines 42, 43 et 44** (`evaluation.compare.compare_seeds`) :
  - valeurs par graine, moyenne, écart-type (ddof = 1) ;
  - intervalle de Student, donné pour mémoire : 2 ddl, t = 4,30 ;
  - erreurs communes ou propres à chaque graine, accord des décisions, McNemar exact par paire.

## Expérience 2 : QLoRA NF4 (notebook 09)

- **Même protocole et même learning rate prudent** (2·10⁻⁵, classé « stable » en NF4 par le notebook 05),
  graine 42.
- Les graines 43 et 44 ne sont lancées que si vous cochez `LANCER_GRAINES_SUPPLEMENTAIRES`.
- **Pas de relance automatique** si le garde-fou arrête l'entraînement. Le repli à 1·10⁻⁵ serait une
  nouvelle expérience, décidée après lecture du rapport.
- Mesures :
  - références zero-shot NF4, une fois, avec un contrôle de reproductibilité contre les `.npy` du pilote ;
  - pas sautés, durée, pic de VRAM ;
  - **inférence croisée** : adaptateur LoRA fp16 sur base NF4, et adaptateur QLoRA sur base fp16 ;
  - latence d'un texte, mémoire ;
  - McNemar et changements de décision LoRA → QLoRA.
- Le biais NF4 vers « benign » reste documenté dans le notebook et le rapport (voir
  `RAPPORT_ANALYSES_MODULE2_VALIDATION.md`, § 2). On ne suppose pas que QLoRA reproduira LoRA.

## Expérience 3 : évaluation finale (notebook 10), verrouillée

- **Bibliothèque** `evaluation/final.py` et **prédicteurs** `evaluation/predictors.py` (TF-IDF, DistilBERT,
  Qwen zero-shot, few-shot, LoRA, QLoRA).
- **Métriques** :
  - précision, rappel et F1 par classe ; confusion ; listes des faux positifs et faux négatifs ;
  - ROC et PR AUC ;
  - abstentions, couverture, fail-closed (et fail-open en borne) ;
  - IC95 : bootstrap stratifié et Clopper-Pearson ;
  - par source et sous-groupe ; écart validation → jeux finaux ;
  - latence et coût.
- **Trois verrous**, testés par `tests/test_final_eval.py` :
  1. **gel** : le protocole doit être au statut `pret_a_geler`. Le gel enregistre les SHA-256 du protocole et
     de tous les artefacts ;
  2. **autorisation** : il faut la phrase exacte `J'AUTORISE L'EVALUATION FINALE <id>`, que le code ne produit
     jamais. Le notebook vérifie aussi que protocole et artefacts n'ont pas changé ;
  3. **usage unique** : une 2e évaluation du même gel est refusée.
- `configs/final_protocol.yaml` est livré au statut **brouillon**. Le gel est donc refusé, et le notebook 10
  s'arrête au verrou sans lire aucun jeu final (vérifié en simulation).
- **Test historique** : déjà utilisé au module 1, il est **déclaré jeu de contrôle**, pas inédit.
  `external_eval_v1` est le jeu principal.
- **Graines LoRA** : toutes sont évaluées, et le résultat principal est leur moyenne. Aucune graine n'est
  choisie sur le test.

## Vérifications faites sans GPU

| Vérification | Résultat |
|---|---|
| `tests/test_module2_experiment.py` (9 tests) | spec = pilote ; reprise après coupure simulée sans réentraîner ni écraser ; arrêt du garde-fou consigné et non relancé ; graines indépendantes |
| `tests/test_final_eval.py` (9 tests) | cycle gel / autorisation / usage unique ; métriques avec abstentions ; IC ; prédicteurs TF-IDF, DistilBERT, Qwen minuscule |
| `tools/run_experiment_notebooks_simulation.py` | notebooks 08 à 12 exécutés de bout en bout en mode vérification. Le 08, relancé, ne réentraîne rien et ne modifie aucun fichier. Le 10 refuse sans gel. Le projet réel n'est pas modifié |

Ces vérifications valident **le code**, pas les résultats : les chiffres des simulations (modèle aléatoire)
n'ont aucun sens.
