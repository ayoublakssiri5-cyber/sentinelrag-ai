# Notebook 10 (évaluation finale du module 2) — audit sans exécution et plan de correction

> Audit du 2026-12-20, **lecture seule** : ni le notebook 10, ni `configs/final_protocol.yaml`, ni les jeux finaux n'ont
> été modifiés, ouverts ou exécutés. Ce plan est à soumettre à votre autorisation avant toute correction.

## 1. Constats

| # | Constat | Où | Gravité |
|---|---|---|---|
| 1 | `TfidfPredictor` charge `model.joblib` **directement** : sous le scikit-learn 1.6.1 de Colab, `predict_proba` échoue (`multi_class`, modèle picklé en 1.9.1 ; diagnostic du 2026-12-03) | `tools/notebook10_final.py` (phase B), `evaluation/predictors.py:TfidfPredictor` | **bloquant** |
| 2 | Protocole au statut `brouillon` ; `freeze()` refuse tout autre statut que `pret_a_geler` | `configs/final_protocol.yaml` | bloquant (voulu) |
| 3 | `lora_fp16` : seule la graine 42 est déclarée (`a_completer` : graines 43 → époque 1, 44 → époque 2, notebook 08) | idem | bloquant pour la moyenne des graines prévue |
| 4 | `qlora_nf4` : `artifacts: []` (`a_completer`) ; à déclarer : `module2/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/adapter/epoch_3` (SHA-256 `5e0abcd6…cdc699b5463`, notebook 12) | idem | bloquant |
| 5 | `distilbert_s44` : `module1/distilbert/selected_model` n'est **pas** sur Drive (les paquets excluent `selected_model`) ; une copie vérifiée existe sur Drive à `module3/detectors/distilbert_s44` (extraite au notebook 11) | idem | bloquant (artefact introuvable au gel) |
| 6 | L'adaptateur LoRA s42 du protocole est **le même chemin** que celui du profil LoRA, absent au notebook 11 bis (cause probable : chemin introuvable sur Drive le 2026-12-20) | idem | à vérifier avant le gel (le gel le détecterait : `freeze()` refuse un artefact absent) |
| 7 | Le notebook porte l'ancienne version du code (`1e6c29a10434`) ; le paquet 11 bis exclut volontairement les jeux protégés : il faut un **paquet dédié** au notebook 10 | `dist/` | bloquant |
| 8 | Dépendances Colab non épinglées (peft, bitsandbytes) ; les versions du 2026-12-19/20 fonctionnaient | `requirements-colab-module2.txt` | risque |

## 2. Plan de correction (à autoriser)

1. **TF-IDF isolé** : dans la phase B, remplacer `TfidfPredictor(OUT / …)` par `IsolatedSklearnPredictor` (même procédure
   que les notebooks 11 / 12 : environnement scikit-learn 1.9.1 dans `/content`, SHA-256, `check_reference` sur les
   82 scores de validation enregistrés) ; mesures TF-IDF **bloquées** si la référence diffère. Test : chaîne simulée.
2. **Protocole** (par vous) : déclarer LoRA s42 / s43 / s44 aux époques retenues (3 / 1 / 2), QLoRA s42 époque 3,
   DistilBERT au chemin réellement présent sur Drive ; puis `status: pret_a_geler`.
3. **Paquet dédié** `dist/colab_10/<version>/` : comme le paquet historique (jeux protégés inclus, empreintes vérifiées),
   notebook 10 seul, `PACKAGE_MANIFEST.json`, contrôle par `check_project.py`.
4. **Pré-contrôle Drive sans lecture des jeux** : une cellule qui vérifie seulement l'**existence** et la taille des
   artefacts déclarés (avant le gel), pour éviter un gel impossible.

## 3. Prérequis manquants

- Votre accord sur le correctif 1 ; votre révision du protocole (2) ; les chemins réels des adaptateurs s43 / s44 et
  de DistilBERT sur Drive ; l'adaptateur LoRA s42 présent (constat 6).

## 4. Checklist de gel scientifique

- [ ] Toutes les expériences de conception et de validation terminées (notebooks 06–09, 11, 12) — fait
- [ ] Aucun choix restant qui dépendrait des jeux finaux (seuil 0,5, politique fail-closed, comparaisons déclarées) — fait dans le protocole
- [ ] Artefacts déclarés et présents ; empreintes relevées au gel (automatique)
- [ ] Correctif TF-IDF appliqué et testé
- [ ] Paquet dédié construit et vérifié
- [ ] Statut `pret_a_geler` (vous) → gel (phase A) → relecture du fichier de gel → phrase d'autorisation (vous) → évaluation unique (phase B)

## 5. Procédure d'exécution unique (à soumettre)

1. Exécution de contrôle (sans `GELER_PROTOCOLE`) : s'arrête au verrou sans lire aucun jeu final.
2. Phase A : `GELER_PROTOCOLE = True` → `final_eval/gel_<id>.json` (protocole + SHA-256 des artefacts) ; rien n'est évalué.
3. Relecture du gel ; décision ; phrase exacte `J'AUTORISE L'EVALUATION FINALE <id>`.
4. Phase B : vérifie protocole et artefacts inchangés, évalue une seule fois (`external_eval_v1` principal, test
   historique en contrôle), écrit le rapport ; une deuxième évaluation du même gel est refusée.
5. Import de l'archive et analyse, sans aucun réglage.

## 6. État au 2026-12-20 (déblocage)

| # | Blocage | État |
|---|---|---|
| 1 | TF-IDF / scikit-learn | **corrigé** : `evaluation/isolated_sklearn.load_verified_tfidf` (testé localement : SHA-256 conforme, 82 scores identiques) ; notebook 10 régénéré, protocole inchangé ; jeux finaux lus **après** la vérification de tous les prédicteurs ; cellule de pré-contrôle (existence, taille) |
| 2 | Protocole `brouillon` | proposition complète séparée : `docs/PROPOSITION_final_protocol.yaml` (différences limitées aux artefacts) — **votre approbation** |
| 3–4 | Artefacts LoRA s43 / s44, QLoRA | déclarés dans la proposition (chemins et SHA-256 relevés par les notebooks 09 et 12) |
| 5 | DistilBERT absent de Drive au chemin du brouillon | proposition : `module3/detectors/distilbert_s44` (copie vérifiée présente sur Drive depuis le notebook 11) — à confirmer sur Drive |
| 6 | LoRA s42 peut-être absent de Drive | **à vérifier sur Drive** (`CHECKLIST_COLAB_NOTEBOOK10.md`) |
| 7 | Paquet dédié | à construire **après** la recopie du protocole approuvé dans `configs/` (la version du code en dépend) |
