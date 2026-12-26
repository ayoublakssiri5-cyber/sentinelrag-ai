# Correctif : modèle TF-IDF du module 1 et scikit-learn de Colab (2026-12-03)

## 1. Diagnostic

| Constat | Preuve |
|---|---|
| `model.joblib` (TF-IDF + régression logistique, module 1) a été picklé avec **scikit-learn 1.9.1**, numpy 2.4.6, Python 3.11.9 | `outputs/module1/baseline_tfidf_logreg/metrics.json` → `environment` |
| Colab fournit **scikit-learn 1.6.1** (préinstallé) | rapport du notebook 09 (`environnement.sklearn`) ; message du notebook 12 |
| Origine : `requirements-colab-module2.txt` **ne fixe pas** scikit-learn (choix du 2026-11-28 pour ne pas casser l'image Colab) ; aucune autre dépendance des notebooks 11 et 12 ne l'installe | fichier lu le 2026-12-03 |
| Sous 1.6.1, ce n'est **pas seulement un avertissement** : 4 `InconsistentVersionWarning` (Pipeline, TfidfVectorizer, TfidfTransformer, LogisticRegression), puis `predict_proba` **échoue** : `AttributeError: 'LogisticRegression' object has no attribute 'multi_class'` | reproduit en local avec scikit-learn 1.6.1 isolé (`pip install --no-deps --target`), même modèle, 82 textes de validation |
| Conséquence pour le notebook 12 (version `a0a5af198907`) : la configuration `tfidf_logreg`, **dernière** de la boucle, lève cette erreur ; la cellule s'arrête **avant** d'écrire `benchmark_efficience.json` et l'archive (seul `verification_adaptateurs.json` est écrit) | lecture du code de la cellule |
| Les composants **réajustés à chaque exécution** avec le scikit-learn de l'environnement (écran de documents v3, plongeur TF-IDF du RAG, seuil `t_haut` du détecteur de questions) sont **identiques** sous 1.6.1 et 1.9.1 : écarts 0,0 sur poids, biais, seuil, `t_haut` ; récupération identique sur 19 questions | `data/references_environnement/reference_rag_sklearn.json` comparée sous 1.6.1 |
| Le notebook 10 (verrouillé, non modifié) charge le TF-IDF de la même façon : il échouerait aussi sur Colab | `tools/notebook10_final.py`, ligne `TfidfPredictor(...)` |

## 2. Compatibilité vérifiée avant toute modification

- scikit-learn 1.9.1 exige numpy ≥ 1.24.1, scipy ≥ 1.10, joblib ≥ 1.4, threadpoolctl ≥ 3.5, narwhals ≥ 2.0.1, Python ≥ 3.11.
- Résolution **sans installation** (`pip install --dry-run --platform manylinux_2_28_x86_64 --python-version 3.13 --only-binary=:all:`)
  de scikit-learn 1.9.1, numpy 2.4.6, scipy 1.17.1, joblib 1.6.0, threadpoolctl 3.8.0, narwhals 2.30.0 : réussie (+ cloudpickle 3.1.3),
  roues binaires disponibles pour Colab (Linux, Python 3.13).
- Mettre 1.9.1 **dans** l'environnement du notebook n'a pas été retenu : il faudrait redémarrer la session après coup,
  les métriques des expériences LoRA / QLoRA (06, 08, 09) ont été calculées sous 1.6.1, et des paquets préinstallés de
  Colab peuvent dépendre de la version fournie (non vérifiable sans Colab).

## 3. Correctif

- `src/sentinelrag/evaluation/isolated_sklearn.py` : le modèle est exécuté dans un **sous-processus** dont `sys.path`
  commence par un dossier séparé (`/content/sentinelrag_sklearn_1_9_1`, installé une fois par `pip install --target`
  aux versions figées). Le sous-processus vérifie les versions importées et le dossier de scikit-learn, puis la **SHA-256**
  du modèle **avant** chargement, et transforme tout `InconsistentVersionWarning` en erreur. L'environnement du notebook
  n'est **pas** modifié. Le modèle n'est **pas** réentraîné.
- `configs/module3_rag.yaml` → `defense.tfidf_environnement` (versions figées) et `defense.tfidf_reference`.
- Avant toute mesure, `check_reference` compare les scores aux **prédictions enregistrées du module 1 sur la validation**
  (`val_predictions.csv`, 82 textes ; ni test ni `external_eval_v1`) : tolérance 1e-9 et décisions identiques. Sinon, le
  TF-IDF est **bloqué** : notebook 12 sans la configuration `tfidf_logreg`, notebook 11 sans les profils
  `tfidf_question+ecran` et `question_calibree+ecran`, avec la raison écrite dans le rapport.
- Notebook 11 : l'empreinte des composants réajustés est comparée à `data/references_environnement/reference_rag_sklearn.json`
  (`rag/env_reference.py`, `tools/make_environment_reference.py`) ; un écart arrête le notebook avant toute génération.
- Notebook 12 : sauvegarde `partiel_<configuration>.json` après chaque configuration (une erreur ne perd plus les mesures
  GPU déjà faites) ; option `CONFIGURATIONS_A_MESURER` ; la latence TF-IDF mesurée inclut l'échange avec le sous-processus
  (durée de calcul seule : `duree_calcul_ms_sous_processus`).

## 4. Vérifications réussies (locales)

| Vérification | Résultat |
|---|---|
| TF-IDF isolé (1.9.1), processus principal sous **1.6.1** (configuration Colab reproduite) | 82 textes : écart max 0,0, 0 décision différente |
| Empreinte RAG sous 1.6.1 contre référence 1.9.1 | écarts 0,0 ; récupération identique (19 questions) |
| Refus de scikit-learn 1.6.1 dans le sous-processus | refusé (`InconsistentVersionWarning` → erreur) |
| Empreinte fausse / version inattendue | chargement refusé |
| Cellules du notebook 11 (générateur factice), principal sous 1.6.1 | TF-IDF utilisable, 5 profils ; cas bloqué : 2 profils exclus avec raison, exécution complète |
| Cellule de mesure du notebook 12, configuration TF-IDF | rapport et `partiel_tfidf_logreg.json` écrits |
| Notebooks 05 à 10 régénérés | **aucune cellule modifiée** hors la ligne `EXPECTED_VERSION` |
| Tests | `tests/test_isolated_sklearn.py` (8), `tests/test_env_reference.py` (3) |

Non vérifiable ici : l'installation réelle sur Colab (réseau et image Colab) ; elle est contrôlée par la 1re cellule
concernée, qui s'arrête avec le message de pip en cas d'échec.

## 5. LoRA et QLoRA non modifiés

Aucun fichier de `src/sentinelrag/llm/` ni `evaluation/metrics.py` n'est changé ; les notebooks 06, 08, 09 ne diffèrent
que par la version attendue. Les métriques LoRA / QLoRA calculées sous 1.6.1 sur Colab sont identiques à leur recalcul
local sous 1.9.1 (`tools/compare_llm_runs.py`, matrices recalculées = matrices enregistrées). Aucune relance n'est nécessaire.

## 6. Ce qu'il faut relancer

- **Notebook 12** : oui, en entier (l'exécution précédente n'a pas pu écrire son rapport si elle a atteint `tfidf_logreg`).
  Si elle est encore en cours, la laisser finir ; ses `verification_adaptateurs.json` restent valables.
- **Notebook 11** : pas encore lancé ; utiliser la nouvelle archive.
- **Notebook 10** : non modifié (verrouillé). Avant le gel, il faudra y appliquer le même chargement isolé : à décider
  par l'utilisateur.
