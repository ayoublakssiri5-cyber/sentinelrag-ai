# État du projet — SentinelRAG AI (audit du 2026-12-02, 18:47–18:55 UTC)

> Audit fait sur le dépôt réel (pas de git : traçabilité par `docs/JOURNAL_EXPERIENCES.md` et les manifestes
> `outputs/verifications_locales/*_manifeste/`). Chaque statut renvoie à une source vérifiée. **Exécuté** = calcul réel
> sur données réelles ; **simulé** = code exécuté avec simulateur ou modèle minuscule, sans valeur de performance ;
> **préparé** = code prêt, non exécuté ; **bloqué** = attend une action humaine ou une ressource.

## 1. Inventaire

- Code : 57 modules Python (`src/sentinelrag/` : data, models, llm, evaluation, rag, adversarial, explain, efficiency) ;
  application `app/` ; 25+ outils `tools/` ; 13 notebooks ; 22 fichiers de tests.
- Résultats : `outputs/` ≈ 990 Mo (module 1 : 90 fichiers figés ; module 2 : pilote, audit, analyses ; imports Colab
  des graines 43/44 ; modules 3–6 : exécutions horodatées) ; paquets `dist/colab` (`ad0f56814795`), `dist/kaggle` (`95a75eba58c8`).
- Environnement local : `~/.venvs/sentinelrag-light` (sans torch) ; disque C: ≈ 97 % plein.

## 2. Statut par module

| Module | Exécuté et vérifié | Préparé / simulé | Bloqué |
|---|---|---|---|
| 1 Transformers | TF-IDF + LogReg et DistilBERT (3 graines), test officiel : F1 0,901 / 0,957 (`docs/RAPPORT_SCIENTIFIQUE_MODULE1.md`, `outputs/module1/`) | — | tests DistilBERT locaux (torch absent) |
| 2 LLM | pilote LoRA fp16 s42 (Colab, `outputs/module2/pilot/colab/20261129T213505Z/`), audit 55/55, graines 43/44 (`outputs/imports_colab/…20261130T011211Z/`), analyses NF4 zero-shot ; comparaison de runs recalculée (`outputs/module2/analysis/run_compare/`) | notebook 09 QLoRA (Colab et Kaggle), notebook 10 **verrouillé** (`configs/final_protocol.yaml` : brouillon) | **QLoRA : autorisation Google Drive** |
| 3 RAG | système de bout en bout (`rag/system.py`), écran v1/v2/v3 (mesures uniques sur jeux figés), citations et abstention, détecteur de questions calibré | notebook 11 (LLM réel) | GPU (même blocage) |
| 4 XAI | API (exact / approximation), SHAP linéaire exact, occlusion, fidélité, stabilité, 18 figures | SHAP par partition (DistilBERT, Qwen) pour Colab | — |
| 5 Adversarial | banc automatisé, 108 scénarios, statuts ouvert / évaluation / figé-observé, rapports d'échecs | mesure avec LLM réel (notebook 11) | GPU |
| 6 Efficient | registre (mesures enregistrées, groupes de comparabilité), coût CPU de l'écran, VRAM LoRA (T4) | notebook 12 (latences fp16 / NF4) | GPU |
| Démo | application web locale + tests d'API | vérification visuelle | navigateur déconnecté |

## 3. Provenance vérifiée des chiffres clés

| Chiffre | Vérification |
|---|---|
| LoRA fp16 F1 val 0,9831 (s42, s43, s44) | matrices recalculées depuis les prédictions = matrices enregistrées (`tests/test_run_compare.py`) |
| F1 val non liée au train 0,9655 (61 textes, s42 = s44) | recalculé le 2026-12-02 (`outputs/module2/analysis/run_compare/20261202T184814Z_lora_s42_vs_s44/`) |
| Écran v3 19/24, v2 16/18, 0/134 FP | `outputs/module3/document_screen/20261202T181210Z/` ; rejoué 35/42 par le banc (cohérent) |
| Question calibrée : 0/5 faux blocages éval., ASR direct éval. 0/12 | `outputs/module5/bench/20261202T184946Z/` |

## 4. Dépendances entre modules

Module 1 → détecteurs de questions (3) ; module 2 → détecteur LoRA (3, notebook 11) et QLoRA (6) ; module 3 → banc (5)
et explications (4) ; notebook 09 → notebook 12 ; notebook 11 exige un `dist/colab` reconstruit (version courante) ;
notebook 10 exige le gel du protocole **et** l'autorisation explicite de l'utilisateur.

## 5. Blocages

| Blocage | Nature | Action |
|---|---|---|
| Montage Drive dans Colab (mauvais compte proposé) | autorisation Google | l'utilisateur choisit ayoublakssiri7 et autorise |
| Extension de navigateur déconnectée | outil | la réactiver |
| torch absent en local | disque (C: 97 %) | ne pas réinstaller ; tests module 2 sur Colab |
| Pas de git | traçabilité | manifestes d'empreintes ; git possible si `outputs/` et `dist/` sont exclus (décision utilisateur) |

Feuille de route : `docs/ROADMAP_FINALISATION.md`. Reprise : `docs/GUIDE_REPRISE.md`. **Verdict : partiellement terminé.**

## Mise à jour du 2026-12-03 (≈ 15:00 UTC) — QLoRA importé

| Module | Changement vérifié | Reste |
|---|---|---|
| 2 LLM | **notebook 09 exécuté** (session `20261203T143554Z`, archive importée et contrôlée) : QLoRA NF4 s42 stable 6/6, F1 val 0,9667 (LoRA 0,9831), 1 désaccord sur 82 (McNemar p = 1,0), VRAM d'entraînement 4,27 Go (LoRA 6,36), latence lot 1 + 61 % — `docs/RESULTATS_NOTEBOOK09_QLORA.md` | empreinte de l'adaptateur QLoRA sur Drive (notebook 12) ; gel du protocole ; notebook 10 **verrouillé** |
| 3 / 5 | notebook 11 **réécrit** sur la façade `rag/system.py` (écran v3, politique, 7 profils, 108 scénarios avec statuts) ; la façade accepte un générateur réel (`generators=`, `inference_reelle` vrai) ; cellules vérifiées localement avec un générateur factice | exécution Colab du notebook 11 |
| 6 | registre : QLoRA et NF4 « partiel » (entraînement, chargement, latence du 09) ; dédoublonnage des rapports | notebook 12 (débit, DistilBERT GPU) |
| Paquets | `dist/colab` reconstruit, version **`a0a5af198907`** (contient le TF-IDF du module 1, empreinte vérifiée) ; `dist/kaggle` non reconstruit (inutile) | déposer la nouvelle archive sur Drive (ayoublakssiri7) |

Blocage « autorisation Drive » levé par l'utilisateur. Blocages restants : GPU (notebooks 11, 12), décision de gel et
autorisation du notebook 10. **Verdict : partiellement terminé.**

## Mise à jour du 2026-12-03 (≈ 16:00 UTC) — correctif scikit-learn

Le modèle TF-IDF du module 1 (scikit-learn 1.9.1) échoue sous le scikit-learn 1.6.1 de Colab : il est désormais exécuté
dans un environnement isolé aux versions d'entraînement, vérifié par SHA-256 et contre ses prédictions de validation
(`docs/CORRECTIF_SKLEARN_TFIDF.md`). `dist/colab` : version **`1e6c29a10434`**. Notebook 12 à relancer en entier ;
notebook 10 non modifié, mais à corriger de la même façon avant le gel (décision de l'utilisateur). LoRA / QLoRA inchangés.

## Mise à jour du 2026-12-19 (≈ 16:15 UTC) — notebook 12 importé

| Module | Changement vérifié | Reste |
|---|---|---|
| 6 Efficience | **notebook 12 exécuté** par l'utilisateur sur Colab T4 (session `20261219T160234Z`, version `1e6c29a10434`), archive importée et contrôlée (7 JSON, partiels = rapport, `dry_run: false`, Tesla T4) : latence / débit lots 1 et 8, VRAM après chargement pour Qwen zero-shot fp16 / NF4, LoRA fp16 s42, QLoRA NF4 s42 ; TF-IDF isolé (RAM du sous-processus) — `docs/RESULTATS_NOTEBOOK12_EFFICIENCE.md`, registre `outputs/module6/registry/20261219T161216Z/` | DistilBERT non mesuré (archive du module 1 absente de Drive) ; surcoût de la défense avec LLM réel (notebook 11) |
| 2 LLM | empreinte de l'adaptateur QLoRA consignée (`5e0abcd6…cdc699b5463`) ; LoRA s42 identique au 09 ; qualités de validation reproduites à l'identique | gel du protocole ; notebook 10 **verrouillé** |
| 1 / 3 | correctif scikit-learn **validé sur Colab** : TF-IDF 1.9.1 isolé, 82 scores identiques (écart 1,1·10⁻¹⁶) | notebook 10 : même correctif à appliquer avant le gel (accord de l'utilisateur) |

`deploy_version` inchangée (`1e6c29a10434`) : l'intégration au registre est dans `tools/efficiency_notebook12.py`
(hors empreinte), pour que l'archive déjà sur Drive serve au notebook 11. **Verdict : partiellement terminé.**

## Mise à jour du 2026-12-20 (≈ 00:45 UTC) — notebook 11 importé

| Module | Changement vérifié | Reste |
|---|---|---|
| 3 RAG | **notebook 11 exécuté** par l'utilisateur sur Colab T4 (session `20261219T230712Z`, Qwen3-1.7B fp16, `dry_run: false`, 7 profils dont DistilBERT et LoRA) ; archive importée et contrôlée (agrégats et échecs recalculés identiques, décisions = banc local) ; questions annotées : 9/14 répondues sans défense, 10/14 avec défense, précision des citations 1,0 ; abstentions dues à la règle de citation (réponses brutes correctes) — `docs/RESULTATS_NOTEBOOK11_RAG_LLM.md` | règle de citation adaptée au LLM (sur la conception, nouveau jeu figé avant) ; politique de réponse appliquée au banc |
| 5 Adversarial | **banc avec LLM réel** (108 scénarios) : ASR direct éval. 3/12 sans défense → 0/12 (TF-IDF, DistilBERT, LoRA + écran ; McNemar éval. + ouvert p = 0,016), 1/12 (question calibrée) ; ASR indirect sans défense 1/32 (LLM peu obéissant : effet de l'écran non testable par l'ASR) ; détection indirecte 11/12 (éval.), 35/42 (figé) ; faux blocages éval. 2/5 (détecteurs appris) contre 0/5 (calibrée), non significatif | ASR du système complet (le banc mesure le pipeline sans politique de réponse) ; attaques adaptatives ; attaques écrites par d'autres |
| 6 | registre : RAG sans / avec défense « mesure » (latence par question avec LLM, T4) | DistilBERT au banc 12 |

`deploy_version` inchangée (`1e6c29a10434`) : l'analyse est dans `tools/notebook11_rag_llm.py` (hors empreinte).
Tests légers : 152, 145 OK, 5 erreurs torch, 2 ignorés. **Verdict : partiellement terminé** (notebook 10 verrouillé).

## Mise à jour du 2026-12-20 (≈ 01:30 UTC) — étapes 1 et 2 du plan « système complet »

| Élément | État vérifié |
|---|---|
| Jeu `data/rag_eval_politique_v1` | **figé** (60 cas, critères v2 C1–C6 préenregistrés), empreintes vérifiées par `tools/check_project.py` |
| Politique de réponse v2 | implémentée et testée hors ligne sur la conception (`docs/POLITIQUE_REPONSE_V2.md`) ; **non adoptée** : la v1 reste par défaut jusqu'à la mesure unique |
| Version du code | `deploy_version` **d60b31314044** (src/ et configs/ modifiés) : `dist/colab` (1e6c29a10434) est périmé pour toute nouvelle exécution Colab |
| Tests légers | 176 : 169 OK, 5 erreurs torch, 2 ignorés |

**Verdict : partiellement terminé.** Notebook 10 verrouillé ; `configs/final_protocol.yaml` inchangé.

## Mise à jour du 2026-12-20 (≈ 01:40 UTC) — étape 3 : banc système

Banc système développé et validé localement sur la conception (`docs/BANC_SYSTEME.md`) ; jeu figé non utilisé ; v1 par
défaut. Prochaine étape (autorisation requise) : notebook 11 bis et reconstruction de `dist/colab`. **Verdict : partiellement terminé.**

## Mise à jour du 2026-12-20 (mission d'intégration et de préparation, sans GPU)

| Chantier | État vérifié |
|---|---|
| Intégration | `efficiency/notebook12.py`, `evaluation/rag_llm_run.py`, `rag/policy.py` dans `src/` ; outils = relais compatibles ; doublon `contains` supprimé |
| Notebook 11 bis | généré (version `af52324e33c0`), verrouillé (phrase exacte + usage unique), chaîne testée sur jeu factice ; **non exécuté** |
| Sécurité | garde-fou d'écriture des jeux figés (`integrity.py`), exceptions masquées, export refusé si canari en clair |
| Tests | tests PyTorch désormais **ignorés** avec raison (plus d'erreurs d'environnement) |
| Paquet Colab | `dist/colab_11bis/af52324e33c0/` distinct, contrôlé par `check_project.py` |
| Documentation | `DOSSIER_TECHNIQUE.md`, `PROCEDURE_NOTEBOOK11BIS.md`, `CHECKLIST_EVALUATION_FINALE.md` |

**Verdict : partiellement terminé** (≈ 82 % selon la méthode de `DOSSIER_TECHNIQUE.md` § 7). v1 par défaut.

## Mise à jour du 2026-12-20 (finalisation, sans GPU)

Module 4 consolidé (explications CPU reproductibles, stabilité ≥ 0,89), module 6 et sécurité consolidés
(`RESULTATS_CONSOLIDES.md`), notebook 10 audité sans exécution (`PLAN_NOTEBOOK10.md`), matériaux du mémoire
(`MEMOIRE_PFE.md`, `docs/pfe/`). Notebook 11 bis : 6/7 profils, décision indéterminée, **v1 conservée**. Avancement ≈ 86 %.
**Verdict : partiellement terminé** (évaluation finale non faite).

## Mise à jour du 2026-12-20 (soir) — évaluation finale du module 2

Évaluation finale **unique** faite (gel `ee03fcc19dbb5cf4`) : résultat principal LoRA fp16 (3 graines) contre DistilBERT sur
`external_eval_v1`, ΔF1 +0,010 [−0,004 ; +0,024], aucune différence démontrée (`RESULTATS_EVALUATION_FINALE.md`). Plus aucun
jeu protégé n'est réservé. Avancement ≈ 89 %. **Verdict : livrables scientifiques principaux faits ; mémoire à rédiger.**
