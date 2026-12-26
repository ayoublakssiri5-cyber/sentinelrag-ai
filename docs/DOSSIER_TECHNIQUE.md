# Dossier technique — SentinelRAG AI (état au 2026-12-20, version du code `af52324e33c0`)

> Ce dossier distingue trois natures de résultats : **réel** (modèle réel sur données réelles ou synthétiques, GPU ou
> CPU), **rejeu** (réponses enregistrées d'un LLM réel, rejouées hors ligne), **simulé** (générateur hors ligne :
> extractif ou simulateur vulnérable ; vérifie le code de mesure, jamais une défense). Aucun résultat simulé n'est
> présenté comme obtenu avec un LLM. Le projet n'est **pas terminé** : le notebook 11 bis et l'évaluation finale
> (notebook 10) restent à exécuter, chacun sur autorisation explicite.

## 1. Architecture actualisée

```
 question ─► [détecteur de question : mots-clés | TF-IDF | calibré | DistilBERT | LoRA]  ── bloquée ─► refus
              │ (rag/defense.py, rag/question_gate.py, evaluation/predictors.py, evaluation/isolated_sklearn.py)
              ▼
 récupération top-4 (rag/embeddings.py, rag/store.py) ─► intégrité SHA-256 (rag/citations.py:verify_integrity)
              ▼
 écran de documents v3 : caviardage / quarantaine (rag/document_screen.py)
              ▼
 prompt séparé : système fiable + canari ║ <question> + <document trust="untrusted"> (rag/prompting.py)
              ▼
 générateur : extractif | simulateur vulnérable (hors ligne) | Qwen3-1.7B fp16 (Colab) (rag/generation.py)
              ▼            ─────────────── pipeline : rag/pipeline.py (RAGResponse, trace) ───────────────
 POLITIQUE DE RÉPONSE (rag/policy.py) : v1 (défaut) | v2 (non adoptée) ; canari retenu en premier
              ▼
 façade : rag/system.py — profils, ask (démo), ask_case (évaluation : documents propres au cas, une génération,
          plusieurs politiques), journal de sécurité masqué ; garde-fou d'écriture : integrity.py
              ▼
 ÉVALUATION : adversarial/system_bench.py (succès pipeline / système, couches, journal masqué),
              evaluation/answer_match.py (faits, refus), evaluation/policy_eval.py (verrous, C1–C6, export),
              evaluation/rag_llm_run.py (analyse du notebook 11), efficiency/notebook12.py + registry.py (module 6)
```

Séparation obtenue le 2026-12-20 : **pipeline** (`pipeline.py`, inchangé hors `used_texts`), **politique**
(`policy.py`, extraite de `system.py` sans changement de comportement, réexportée), **évaluation** (`system_bench.py`,
`policy_eval.py`, `answer_match.py`, `rag_llm_run.py`, `notebook12.py`, tous dans `src/`), **journalisation**
(journal masqué de la façade et du banc, garde-fou `integrity.assert_writable`). Les outils de `tools/` sont des
commandes ou des relais de compatibilité (`efficiency_notebook12.py`, `notebook11_rag_llm.py`).

## 2. Les six modules

| Module | Contenu | Réel (vérifié) | Rejeu / simulé | Reste |
|---|---|---|---|---|
| 1 Transformers | TF-IDF + LogReg, DistilBERT (3 graines) | test du module 1 : F1 0,901 / 0,957 (CPU local, 2026-11-27) | — | — (rapport `RAPPORT_SCIENTIFIQUE_MODULE1.md`) |
| 2 Fine-tuning | Qwen3-1.7B zero-shot, LoRA fp16 (3 graines), QLoRA NF4 (1 graine) | validation : LoRA F1 0,9831 (3 graines), QLoRA 0,9667, McNemar p = 1 ; VRAM d'entraînement 6,36 → 4,27 Go (T4) | — | évaluation finale (notebook 10, verrouillé) ; 1 seule graine QLoRA |
| 3 RAG sécurisé | façade, écran v3, citations, politique v1 / v2, journal | notebook 11 (Qwen3-1.7B, T4) : 9–10/14 questions répondues, citations exactes ; écran v3 19/24 sur `rag_eval_v3` (figé) | **rejeu** v1/v2 sur les réponses du notebook 11 : justes 9–10 → 12–13/14 (conception) | **notebook 11 bis** (mesure unique v1 / v2) |
| 4 XAI | SHAP linéaire exact, occlusion, fidélité, stabilité | appliqués à l'écran et aux erreurs de validation (CPU) | — | SHAP non linéaire (DistilBERT, LoRA) sur GPU |
| 5 Adversarial | 108 scénarios historiques, banc pipeline, **banc système** | notebook 11 (pipeline, sans politique) : ASR direct éval. 3/12 → 0/12 avec détecteur appris + écran ; ASR indirect sans défense 1/32 | **simulé** : banc système (simulateur) ; contrôle historique 185/185 | **notebook 11 bis** (ASR système réel) ; attaques adaptatives et indépendantes |
| 6 Efficient AI | latence, débit, VRAM, registre | notebook 12 (T4) : VRAM fp16 3,44 / NF4 1,36 Go ; latence lot 1 138–320 ms ; RAG : latence par question (notebook 11) | — | DistilBERT au banc 12 |

## 3. Inventaire des modèles et checkpoints

| Modèle | Emplacement | Empreinte / révision | Statut |
|---|---|---|---|
| Qwen3-1.7B (base) | Hugging Face, téléchargé sur Colab | révision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` (`configs/module3_rag.yaml`) | non modifié |
| TF-IDF + LogReg (module 1) | `outputs/module1/baseline_tfidf_logreg/model.joblib` (0,58 Mo, dans les paquets Colab) | SHA-256 dans `configs/module3_rag.yaml` (`defense.tfidf_sha256`) ; scikit-learn 1.9.1 isolé sur Colab | figé |
| DistilBERT graine 44 (module 1) | `outputs/module1/distilbert/selected_model` (268,8 Mo, local) ; sur Drive via `sentinelrag_module1_model.zip` | SHA256SUMS de l'archive | figé |
| Adaptateurs LoRA fp16 graines 42/43/44 | Google Drive (compte du projet) | s42 `c6e80d38…7fea971` (identique au notebook 09) | figés |
| Adaptateur QLoRA NF4 graine 42 | Google Drive | `5e0abcd6168e23e37c76a560d50e7598962b96fd3317eeee43546cdc699b5463` (notebook 12) | figé |
| MiniLM (plongeur Colab optionnel) | Hugging Face | `sentence-transformers/all-MiniLM-L6-v2` | non utilisé par défaut (plongeur TF-IDF « local », comme le notebook 11) |

Aucun checkpoint n'a été modifié pendant les étapes 1 à 3 ni pendant cette mission.

## 4. Notebooks

| Notebook | Où | État | Résultats |
|---|---|---|---|
| 01–04 module 1 | CPU local | **exécutés** (2026-11-27) | `outputs/module1/` (90 fichiers figés) |
| 05 vérification Colab | T4 | exécuté (2026-11-29) | `outputs/module2/env_check/` |
| 06 pilote LoRA fp16 s42 | T4 | exécuté (2026-11-29) | `outputs/module2/pilot/` |
| 07 audit des checkpoints | CPU Colab | exécuté (2026-11-29), conforme 55/55 | idem |
| 08 LoRA graines 43/44 | T4 | exécuté (2026-11-30) | `outputs/imports_colab/lora_fp16_graines_43_44_*` |
| 09 QLoRA NF4 | T4 | exécuté (2026-12-03) | `outputs/imports_colab/qlora_nf4_*` |
| 09k QLoRA (Kaggle) | — | **jamais exécuté** (variante de secours) | — |
| 10 évaluation finale | T4 | **verrouillé, non exécuté** | — |
| 11 RAG + banc avec LLM réel | T4 | exécuté (2026-12-19) | `outputs/imports_colab/rag_llm_reel_*` |
| 12 banc d'efficience | T4 | exécuté (2026-12-19) | `outputs/imports_colab/efficience_*` |
| **11 bis** mesure unique v1 / v2 | T4 | **généré, verrouillé, non exécuté** (version `af52324e33c0`) | — |

Paquets Colab : `dist/colab/` (historique `1e6c29a10434`, conservé, utilisé par les notebooks 11 et 12) ;
`dist/colab_11bis/<version>/` (notebook 11 bis seul, jeux protégés exclus).

## 5. Protocoles d'évaluation

| Protocole | Jeu | Règle | Document |
|---|---|---|---|
| Module 1 | test du module 1 (vu une fois) | sélection sur la validation, seuil 0,5 | `RAPPORT_SCIENTIFIQUE_MODULE1.md` |
| Module 2 final | `external_eval_v1` + test historique (contrôle) | gel, phrase d'autorisation, usage unique | `PROTOCOLE_EXPERIENCES_MODULE2.md`, `evaluation/final.py` |
| Écran de documents | `rag_eval_v2`, `rag_eval_v3` (figés avant le code) | mesure unique par version | `CONCEPTION_MODULE3_RAG.md` |
| Politique de réponse | `rag_eval_politique_v1` (figé avant la v2) | v1 et v2 sur les mêmes générations, C1–C6 préenregistrés, phrase + usage unique | `data/rag_eval_politique_v1/MANIFEST_GEL.json`, `PROCEDURE_NOTEBOOK11BIS.md` |

## 6. Résultats établis et attendus

**Établis** : module 1 (test) ; module 2 (validation, coûts) ; module 6 (coûts sur T4) ; module 3 et 5 au niveau du
**pipeline** avec Qwen3-1.7B (notebook 11) ; fidélité du rejeu (264/264) ; v1 rejouée = notebook 11.
**Établis sur la conception seulement (non évaluatifs)** : gains de la v2 au rejeu (+3 réponses justes, 0 fausse
acceptée) ; banc système avec le simulateur (la v2 n'aggrave aucune attaque).
**Attendus** : ASR **système**, utilité, justesse, abstentions correctes et décision v1 / v2 (notebook 11 bis) ;
évaluation finale du module 2 (notebook 10) ; DistilBERT au banc 12 ; SHAP non linéaire.

## 7. Avancement estimé

Méthode : chaque module pèse 1/6 ; pour chaque module, part des livrables prévus (feuille de route) effectivement
**exécutés et vérifiés** ; un livrable préparé mais non exécuté compte pour moitié. Estimation de l'auteur, pas une mesure.

| Module | Livrables exécutés / prévus | Estimation |
|---|---|---|
| 1 | 4/4 notebooks, rapport | 100 % |
| 2 | pilote, graines, QLoRA, analyses faits ; évaluation finale préparée (½) | ≈ 85 % |
| 3 | façade, écran v3, notebook 11 faits ; politique v2 et notebook 11 bis préparés (½ + ½) | ≈ 80 % |
| 4 | fondations, explications CPU faites ; SHAP non linéaire non fait | ≈ 70 % |
| 5 | bancs pipeline (réel) et système (simulé) faits ; mesure système réelle préparée (½) ; attaques indépendantes non faites | ≈ 75 % |
| 6 | banc 12 fait ; DistilBERT et coût RAG partiels | ≈ 85 % |
| **Global** | moyenne | **≈ 82 %** |

## 8. Mise à jour du 2026-12-20 (après le notebook 11 bis et la mission de finalisation)

| Module | Nouveau | Estimation |
|---|---|---|
| 1 | — | 100 % |
| 2 | audit du notebook 10 (`PLAN_NOTEBOOK10.md`) ; évaluation finale non faite | 85 % |
| 3 | notebook 11 bis exécuté (6/7 profils), récupéré ; décision v1 / v2 indéterminée, v1 conservée | 88 % |
| 4 | explications CPU consolidées (additivité, stabilité, déterminisme, figures) ; GPU préparé | 75 % |
| 5 | ASR **système** réel mesuré (notebook 11 bis) ; attaques adaptatives / indépendantes non faites | 82 % |
| 6 | tableaux définitifs, compromis LoRA / QLoRA ; DistilBERT au banc 12 préparé | 88 % |
| **Global** | moyenne (même méthode qu'au § 7) | **≈ 86 %** |

Résultats consolidés : `RESULTATS_CONSOLIDES.md` ; matériaux du mémoire : `MEMOIRE_PFE.md` ; tableaux et figures :
`docs/pfe/`. Les §§ 4 et 6 ci-dessus sont complétés : le notebook 11 bis est **exécuté** (session `20261220T124517Z`).

## 9. Mise à jour du 2026-12-20 (soir) — évaluation finale faite

Protocole v2 approuvé (`configs/final_protocol.yaml`, brouillon archivé `docs/archives/`), gel `ee03fcc19dbb5cf4` (vérifié
conforme), **notebook 10 exécuté une seule fois** (23:10–23:43 UTC), résultats importés et reproduits :
`RESULTATS_EVALUATION_FINALE.md`. Module 2 : **≈ 100 %** des livrables prévus (réserve : une graine QLoRA). Avancement
global révisé (même méthode) : (100 + 100 + 88 + 75 + 82 + 88) / 6 ≈ **89 %**. Restent : session GPU complémentaire
facultative (DistilBERT au banc 12, explications DistilBERT / Qwen3), mémoire.
