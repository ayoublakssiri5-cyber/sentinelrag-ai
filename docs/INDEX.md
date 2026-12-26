# Index des documents — SentinelRAG AI (2026-12-21)

> Ce dossier contient 50 documents (dont cet index) et 4 sous-dossiers accumulés pendant le projet. **Commencer par la section 1.**
> Aucun document n'a été supprimé : les documents historiques sont gardés pour la traçabilité, mais leurs états
> d'avancement datés (« non exécuté », « verrouillé », « à approuver ») peuvent être **périmés** ; la référence est la
> section 1.

État au 2026-12-21 : toutes les expériences prévues sont faites, dont l'**évaluation finale unique** du module 2
(gel `ee03fcc19dbb5cf4`). Politique de réponse : **v1 par défaut** ; la v2 est **non adoptée** (mesure unique du notebook
11 bis, décision **indéterminée** : critère C2 non vérifiable). Reste : mémoire et soutenance.

## 1. Documents de référence (à lire d'abord)

| Document | Contenu |
|---|---|
| [`../README.md`](../README.md) | présentation, état des six modules, lancement |
| [`DOSSIER_TECHNIQUE.md`](DOSSIER_TECHNIQUE.md) | architecture, six modules, inventaires des modèles et notebooks, avancement |
| [`RESULTATS_EVALUATION_FINALE.md`](RESULTATS_EVALUATION_FINALE.md) | **résultat principal** du module 2 : LoRA vs DistilBERT, IC95, interprétation, limites |
| [`RESULTATS_CONSOLIDES.md`](RESULTATS_CONSOLIDES.md) | modules 3 à 6 : sécurité du RAG, explications, efficience |
| [`MEMOIRE_PFE.md`](MEMOIRE_PFE.md) | matériaux du mémoire : contributions, méthodologie, tableau des expériences, discussion |
| [`LIMITATIONS_SCIENTIFIQUES.md`](LIMITATIONS_SCIENTIFIQUES.md) | menaces à la validité |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`API.md`](API.md) | architecture technique ; API de la démo et de la façade RAG |
| [`DEMO_WEB.md`](DEMO_WEB.md) | lancer et présenter la démonstration (scénario de 5 minutes) |
| [`JOURNAL_EXPERIENCES.md`](JOURNAL_EXPERIENCES.md) | journal chronologique de toutes les exécutions (ajout seulement) |
| [`pfe/`](pfe/) | tableaux LaTeX (`tableaux.tex`, `evaluation_finale.tex`), versions Markdown, figures et captures de la démo |

## 2. Résultats par expérience (réels)

| Document | Expérience |
|---|---|
| [`RAPPORT_SCIENTIFIQUE_MODULE1.md`](RAPPORT_SCIENTIFIQUE_MODULE1.md) · [`dataset_card_module1.md`](dataset_card_module1.md) | module 1 : TF-IDF et DistilBERT (notebooks 01–04) ; fiche du dataset |
| [`RAPPORT_ANALYSES_MODULE2_VALIDATION.md`](RAPPORT_ANALYSES_MODULE2_VALIDATION.md) | pilote LoRA fp16 (notebooks 06–07), analyses de validation |
| [`RESULTATS_NOTEBOOK08_GRAINES.md`](RESULTATS_NOTEBOOK08_GRAINES.md) | LoRA fp16, graines 43 et 44 |
| [`RESULTATS_NOTEBOOK09_QLORA.md`](RESULTATS_NOTEBOOK09_QLORA.md) | QLoRA NF4 contre LoRA fp16 |
| [`RESULTATS_EVALUATION_FINALE.md`](RESULTATS_EVALUATION_FINALE.md) | notebook 10 : évaluation finale unique |
| [`RESULTATS_NOTEBOOK11_RAG_LLM.md`](RESULTATS_NOTEBOOK11_RAG_LLM.md) | notebook 11 : RAG avec LLM réel, banc adversarial |
| [`RECUPERATION_NOTEBOOK11BIS.md`](RECUPERATION_NOTEBOOK11BIS.md) | notebook 11 bis : politique v1 / v2 (6 profils sur 7, décision indéterminée) |
| [`RESULTATS_NOTEBOOK12_EFFICIENCE.md`](RESULTATS_NOTEBOOK12_EFFICIENCE.md) | notebook 12 : latence, débit, VRAM fp16 / NF4 |

## 3. Conception et protocoles

| Document | Contenu |
|---|---|
| [`CONCEPTION_MODULE2.md`](CONCEPTION_MODULE2.md) · [`PROTOCOLE_EXPERIENCES_MODULE2.md`](PROTOCOLE_EXPERIENCES_MODULE2.md) | conception du module 2 ; protocole des expériences (état daté du 2026-11-30) |
| [`CONCEPTION_MODULE3_RAG.md`](CONCEPTION_MODULE3_RAG.md) | RAG sécurisé, écran de documents v1 → v3 |
| [`CONCEPTION_MODULES_4_5_6.md`](CONCEPTION_MODULES_4_5_6.md) | XAI, adversarial, efficience : fondations |
| [`POLITIQUE_REPONSE_V2.md`](POLITIQUE_REPONSE_V2.md) | conception de la politique v2 (**non adoptée** ; v1 par défaut) |
| [`BANC_SYSTEME.md`](BANC_SYSTEME.md) | banc du système complet (succès du pipeline vs succès du système) |
| [`CORRECTIF_SKLEARN_TFIDF.md`](CORRECTIF_SKLEARN_TFIDF.md) | TF-IDF isolé (scikit-learn 1.9.1) pour Colab |
| [`PFE_SENTINELRAG.md`](PFE_SENTINELRAG.md) | dossier de présentation initial du projet |
| [`PROPOSITION_final_protocol_v2.yaml`](PROPOSITION_final_protocol_v2.yaml) | protocole final **approuvé**, recopié dans `configs/final_protocol.yaml` puis gelé (`ee03fcc19dbb5cf4`) |
| [`PROPOSITION_final_protocol.yaml`](PROPOSITION_final_protocol.yaml) · [`archives/`](archives/) | première proposition (**remplacée** par la v2) ; brouillon archivé du protocole |
| [`annotations/`](annotations/) | annotation manuelle de la langue du test du module 1 |

## 4. Procédures Colab (exécutées ; gardées pour la reproductibilité)

[`ORDRE_EXECUTION_COLAB.md`](ORDRE_EXECUTION_COLAB.md) ·
[`PROCEDURE_COLAB_MODULE2.md`](PROCEDURE_COLAB_MODULE2.md) (notebook 05) ·
[`PROCEDURE_PILOTE_MODULE2.md`](PROCEDURE_PILOTE_MODULE2.md) (06) ·
[`PROCEDURE_AUDIT_MODULE2.md`](PROCEDURE_AUDIT_MODULE2.md) (07) ·
[`PROCEDURE_NOTEBOOK09.md`](PROCEDURE_NOTEBOOK09.md) (09) ·
[`PROCEDURE_KAGGLE.md`](PROCEDURE_KAGGLE.md) (09k, variante Kaggle) ·
[`PLAN_NOTEBOOK10.md`](PLAN_NOTEBOOK10.md), [`CHECKLIST_COLAB_NOTEBOOK10.md`](CHECKLIST_COLAB_NOTEBOOK10.md),
[`IMPORT_DRIVE_NB10.md`](IMPORT_DRIVE_NB10.md), [`PHASE_A_GEL_NOTEBOOK10.md`](PHASE_A_GEL_NOTEBOOK10.md) (10) ·
[`PROCEDURE_NOTEBOOK11BIS.md`](PROCEDURE_NOTEBOOK11BIS.md) (11 bis).

Procédure **préparée, non exécutée** (facultative) : [`PROCEDURE_XAI_GPU.md`](PROCEDURE_XAI_GPU.md) — explications de
DistilBERT et Qwen3 sur GPU.

## 5. Suivi et historique (états datés, remplacés par la section 1)

[`ETAT_DU_PROJET.md`](ETAT_DU_PROJET.md) · [`ROADMAP_FINALISATION.md`](ROADMAP_FINALISATION.md) ·
[`CHECKLIST_EVALUATION_FINALE.md`](CHECKLIST_EVALUATION_FINALE.md) · [`GUIDE_REPRISE.md`](GUIDE_REPRISE.md) ·
[`RAPPORT_AVANCEMENT_MODULE1.md`](RAPPORT_AVANCEMENT_MODULE1.md) · [`ANALYSE_COLAB_20261129.md`](ANALYSE_COLAB_20261129.md) ·
[`PLAN_MODULE2_APRES_PILOTE.md`](PLAN_MODULE2_APRES_PILOTE.md) · [`BILAN_AVANCEMENT_20261130.md`](BILAN_AVANCEMENT_20261130.md) ·
[`BILAN_REPRISE_20261202.md`](BILAN_REPRISE_20261202.md) · [`BILAN_SESSION_AUTONOME_20261202.md`](BILAN_SESSION_AUTONOME_20261202.md).

Ces documents décrivent l'état du projet à leur date ; leurs mentions « non exécuté » ou « verrouillé » ne sont plus à jour.
Quelques chemins qu'ils citent (`outputs/…` restés sur Google Drive) n'existent pas en local : `tools/check_project.py`
les signale en avertissement.
