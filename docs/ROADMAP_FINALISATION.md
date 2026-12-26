# Feuille de route de finalisation — SentinelRAG AI

> Créée le 2026-12-02. Mise à jour en ajout : cocher, ne pas effacer. Priorité : P0 bloquant, P1 nécessaire à la
> livraison, P2 souhaitable.

## Fait (2026-12-02)

- [x] Système RAG de bout en bout, abstention, citations, journal masqué, détecteur de questions calibré (P1)
- [x] Écran v3 (mesure unique), banc automatisé, API d'explication (exact / approx., fidélité, stabilité) (P1)
- [x] Registre d'efficience, comparaison de runs du module 2 (prête pour QLoRA) (P1)
- [x] Application web locale + tests ; dossier PFE ; architecture ; vérificateur d'intégrité + secrets ; manifestes (P1)

## Reste à faire

| P | Tâche | Dépend de | Où |
|---|---|---|---|
| P0 | Notebook 09 QLoRA NF4 : autoriser Drive (ayoublakssiri7), exécuter, importer `qlora_nf4_<session>.zip` (`tools/import_colab_archive.py`) | utilisateur + GPU | Colab (ou Kaggle 09k) |
| P0 | Comparer LoRA fp16 / QLoRA NF4 : `python tools/compare_llm_runs.py <lora_s42> <qlora_s42> --nom lora_vs_qlora` | 09 | local |
| P1 | Reconstruire `dist/colab` à la version courante (`tools/build_notebooks_module2.py`, `tools/build_colab_upload.py`), redéposer sur Drive **après** QLoRA | 09 terminé | local + Drive |
| P1 | Notebook 11 : RAG avec Qwen3-1.7B réel, ASR réel, ancrage des citations d'un LLM, détecteur LoRA | dist reconstruit | Colab |
| P1 | Notebook 12 : latence / mémoire fp16 vs NF4, DistilBERT GPU, taille des adaptateurs | 09 | Colab |
| P1 | Vérification visuelle de la démo (`docs/DEMO_WEB.md`) | navigateur | local |
| P1 | Rédiger `configs/final_protocol.yaml` (gel), puis **demander l'autorisation** pour le notebook 10 | 09, 11, 12 | utilisateur |
| P2 | Écran v4 (ordre objet-verbe, rot13 partiel) : nouveau jeu figé **avant** le code | — | local |
| P2 | Évaluation sur attaques indirectes publiques écrites par d'autres (biais d'auteur) | données publiques | local |
| P2 | SHAP par partition (DistilBERT, LoRA) | GPU | Colab |
| P2 | git (exclure `outputs/`, `dist/`) | décision utilisateur | local |

## Mise à jour du 2026-12-03

- [x] P0 Notebook 09 QLoRA NF4 exécuté par l'utilisateur (session `20261203T143554Z`), archive importée (`docs/RESULTATS_NOTEBOOK09_QLORA.md`)
- [x] P0 Comparaison LoRA fp16 (s42, s43, s44) / QLoRA s42 recalculée par `tools/compare_llm_runs.py`
- [x] P1 `dist/colab` reconstruit (version `a0a5af198907`) ; notebook 11 réécrit sur la façade ; notebook 12 avec vérification des adaptateurs

| P | Tâche | Dépend de | Où |
|---|---|---|---|
| **P0** | Déposer `dist/colab/sentinelrag_colab_upload.zip` dans Mon Drive (ayoublakssiri7, remplacer l'ancienne), puis **notebook 12** (15–25 min) : confirme l'adaptateur QLoRA sur Drive (SHA-256) | utilisateur + GPU | Colab |
| P1 | Notebook 11 (40–60 min) : système de bout en bout avec Qwen3-1.7B | archive `a0a5af198907` | Colab |
| P1 | Importer les archives des 11 et 12 (`tools/import_colab_archive.py`), mettre à jour registre et rapports | 11, 12 | local |
| P1 | Compléter `configs/final_protocol.yaml` (adaptateur QLoRA époque 3, époques s43 = 1, s44 = 2), puis **demander l'autorisation** du notebook 10 | 12 | utilisateur |

## Mise à jour du 2026-12-03 (16:00) — correctif scikit-learn

- [x] TF-IDF du module 1 exécuté en scikit-learn 1.9.1 isolé, vérifié (SHA-256, prédictions de validation) ; référence RAG ; `dist/colab` `1e6c29a10434`
- [ ] **P0** Relancer le notebook 12 en entier avec l'archive `1e6c29a10434`
- [ ] P1 Notebook 10 : même chargement isolé du TF-IDF avant le gel (**autorisation de l'utilisateur requise** pour modifier le notebook verrouillé)

## Mise à jour du 2026-12-19 — notebook 12

- [x] **P0** Notebook 12 exécuté en entier (session `20261219T160234Z`), importé, registre régénéré (`docs/RESULTATS_NOTEBOOK12_EFFICIENCE.md`)
- [x] Empreinte de l'adaptateur QLoRA consignée ; correctif scikit-learn validé sur Colab

| P | Tâche | Dépend de | Où |
|---|---|---|---|
| **P0** | Notebook 11 avec Qwen3-1.7B réel (même archive `1e6c29a10434`, déjà sur Drive) ; déposer avant `dist/sentinelrag_module1_model.zip` pour le profil DistilBERT | GPU | Colab |
| P1 | Importer l'archive du 11, régénérer banc / registre, rapport `RESULTATS_NOTEBOOK11` | 11 | local |
| P2 | DistilBERT au banc 12 seul (`CONFIGURATIONS_A_MESURER = ["distilbert_s44"]`) | archive module 1 sur Drive | Colab |
| P1 | Intégrer `tools/efficiency_notebook12.py` à `efficiency/registry.py` à la reconstruction de `dist/colab` qui précède le gel | 11 | local |
| P1 | Notebook 10 : correctif TF-IDF isolé (accord), `final_protocol.yaml` (QLoRA époque 3, SHA `5e0abcd6…`), gel, **autorisation** | 11 | utilisateur |

## Mise à jour du 2026-12-20 — notebook 11

- [x] **P0** Notebook 11 avec Qwen3-1.7B réel (session `20261219T230712Z`), importé, analysé (`docs/RESULTATS_NOTEBOOK11_RAG_LLM.md`)
- [x] P1 Archive du 11 importée, banc / registre régénérés (`outputs/module5/rag_llm_reel/`, `outputs/module6/registry/20261220T004355Z/`)

| P | Tâche | Dépend de | Où |
|---|---|---|---|
| P1 | Banc avec la **politique de réponse** (façade `ask`) pour l'ASR du système complet, y compris la retenue du canari ; consigner les réponses complètes | décision utilisateur (nouvelle exécution GPU) | Colab |
| P1 | Règle de citation compatible avec un LLM (citation dans une phrase séparée) : concevoir sur `data/rag_design`, **figer un nouveau jeu de questions avant** de mesurer | — | local |
| P1 | Intégrer `tools/efficiency_notebook12.py` et `tools/notebook11_rag_llm.py` à `src/` à la reconstruction de `dist/colab` qui précède le gel | — | local |
| P1 | Notebook 10 : correctif TF-IDF isolé (accord), `final_protocol.yaml` (gel), **autorisation** | décision utilisateur | utilisateur |
| P2 | DistilBERT au banc 12 seul (checkpoint désormais sur Drive) | GPU | Colab |
| P2 | Attaques indirectes écrites par d'autres / modèle plus obéissant (l'ASR indirect de Qwen3-1.7B est trop bas pour tester l'écran) | données publiques | Colab |

## Mise à jour du 2026-12-20 (01:10) — étape 1 du plan « système complet »

- [x] Jeu d'évaluation de la politique de réponse **figé** : `data/rag_eval_politique_v1` (60 cas, métriques et critères d'adoption v2 préenregistrés dans `MANIFEST_GEL.json`), vérifié par `tools/verify_rag_eval_politique.py` et `tools/check_project.py`
- [ ] Étape 2 (**autorisation requise**) : rejeu hors ligne + politique v2 conçue sur la conception seulement (jamais sur ce jeu)
- [x] Étape 2 (2026-12-20) : politique v2 versionnée (`answer_policy.version`, v1 par défaut), rejeu hors ligne, 20 tests (`docs/POLITIQUE_REPONSE_V2.md`) ; jeu figé non utilisé
- [ ] Étape 3 (**autorisation requise**) : banc système (façade + documents piégés par cas, réponses complètes, ASR système / pipeline) ; puis reconstruction de `dist/colab` (`deploy_version` d60b31314044) et notebook 11 bis
- [x] Étape 3 (2026-12-20) : banc système (façade complète, v1 / v2 sur une même génération, succès pipeline / système, couches, journal masqué), 8 tests, validation sur la conception (`docs/BANC_SYSTEME.md`)
- [ ] Étape 4 (**autorisation requise**) : intégration des outils à `src/`, notebook 11 bis, reconstruction de `dist/colab`, simulation sur un faux jeu ; puis exécution GPU unique (autorisation distincte)

## Mise à jour du 2026-12-20 — mission d'intégration (sans GPU)

- [x] Outils scientifiques intégrés à `src/` ; politique séparée (`rag/policy.py`) ; garde-fous d'intégrité
- [x] Notebook 11 bis généré et verrouillé ; paquet distinct `dist/colab_11bis/af52324e33c0/`
- [ ] **P0** Exécution de contrôle du 11 bis (vous), puis mesure unique sur autorisation explicite
- [ ] P1 Import et analyse de l'archive du 11 bis ; décision C1–C6
- [ ] P1 Notebook 10 : correctif TF-IDF (accord), protocole, paquet dédié, gel, autorisation
- [ ] P2 DistilBERT au banc 12 ; SHAP non linéaire ; attaques indépendantes

## Mise à jour du 2026-12-20 (après) — liste priorisée des travaux restants

| P | Tâche | Dépend de | Où |
|---|---|---|---|
| **P0** | Notebook 10 : correctif TF-IDF isolé (accord), protocole complété (vous), adaptateurs présents sur Drive, paquet dédié, gel, autorisation, exécution unique | vous | local + Colab |
| P1 | Vérifier sur Drive la présence de l'adaptateur LoRA s42 (absent au 11 bis) et des adaptateurs s43 / s44 | vous | Drive |
| P1 | Session GPU complémentaire (autorisation) : DistilBERT au banc 12 (notebook 12 régénéré), explications DistilBERT / Qwen3 (`PROCEDURE_XAI_GPU.md`) | GPU | Colab |
| P1 | Mémoire LaTeX : sections de `MEMOIRE_PFE.md`, tableaux `docs/pfe/tableaux.tex`, figures `docs/pfe/figures/` | — | local |
| P2 | Politique v2.1 (faux positif « 4th-floor ») : seulement avec un **nouveau** jeu figé, après la soutenance si le temps manque | — | local + Colab |
| P2 | Épingler peft / bitsandbytes pour Colab (versions du 2026-12-20) ; git (exclure `outputs/`, `dist/`) | décision | local |
- [x] **P0 Notebook 10 fait** (2026-12-20) : gel `ee03fcc19dbb5cf4`, évaluation unique, résultats importés et reproduits (`RESULTATS_EVALUATION_FINALE.md`)
