# Bilan d'avancement : 2026-11-30 (phase 1, sans GPU)

> Ce bilan sépare ce qui a été **exécuté et vérifié** de ce qui est seulement **préparé**. Aucune expérience GPU
> n'a été lancée localement. Le test historique et `external_eval_v1` n'ont pas été évalués : seules leurs
> empreintes ont été comparées.

## 1. Réellement développé et exécuté

| Mission | Réalisé | Preuve |
|---|---|---|
| A. Analyses du module 2 | NF4 : ROC AUC, marges, Δ log-probabilités par classe, changements de classe, **calibration ou discrimination** (seuil validé croisé, d de Cohen, dépendance à la classe) ; faux négatif 269 approfondi (NF4, explications) ; comparaison appariée ; liens et quasi-gabarits ; 7 figures et 6 tableaux | `docs/RAPPORT_ANALYSES_MODULE2_VALIDATION.md` ; `outputs/module2/analysis/{nf4,figures}/2026113…` |
| A. Audit du notebook 07 | archive importée (CONFORME, 55/55) ; `.npy` NF4 et fp16 analysés localement | `outputs/module2/pilot/verifications/audit_20261129T232721Z/` |
| B. Pipeline d'expériences | `llm/experiment.py` (protocole du pilote, spécification figée, journal, reprise, non-écrasement, efficience) ; `evaluation/compare.py` (graines, McNemar, intervalles) ; notebooks 08 et 09 | 9 tests ; simulation des notebooks |
| B. Évaluation finale verrouillée | `evaluation/final.py` (gel, autorisation, usage unique, métriques complètes) ; `evaluation/predictors.py` ; notebook 10 ; `configs/final_protocol.yaml` (brouillon) | 9 tests ; le notebook 10 refuse sans gel |
| C. Module 3 RAG | ingestion, découpage, 3 plongeurs, index atomique vérifié, prompt séparé et neutralisé, 3 générateurs, passerelle fail-closed, citations, canari, journal JSONL ; corpus de 14 documents (dont 5 piégés) et 19 questions | 13 tests ; `tools/rag_demo.py` exécuté (`outputs/module3/rag_runs/20261130T005256Z/`) |
| D. Module 4 | SHAP linéaire exact, occlusion, fidélité, HTML ; appliqué aux erreurs de validation | 3 tests ; `outputs/module4/explanations/20261130T005109Z/` |
| D. Module 5 | modèle de menace, 58 cas (8 familles, conception et évaluation séparées), banc (ASR, détection, faux blocages, Wilson) | tests ; banc exécuté avec le simulateur |
| D. Module 6 | banc latence, débit et mémoire, Pareto ; protocole fp16 / NF4 (notebook 12) | 2 tests |
| E. Automatisation | configs centralisées (`module2_experiments`, `module3_rag`, `final_protocol`) ; notebooks générés depuis le code ; import sûr des archives Colab ; paquet `dist/colab/` | `tests/test_tools_import.py` ; `tools/run_experiment_notebooks_simulation.py` |

## 2. Résultats nouveaux (validation et corpus synthétique uniquement)

1. **NF4 (zero-shot) : surtout un décalage de calibration, dépendant de la classe.**
   - Au seuil a priori, le rappel passe de 0,53 à 0,03.
   - Avec un seuil appris hors pli, la F1 est de 0,829 en NF4 contre 0,824 en fp16.
   - ΔAUC −0,028, IC95 [−0,087 ; +0,024].
   - Les injections perdent en médiane 23 nats de marge, les bénins 1,4 nat.
   - Le comportement d'un QLoRA **entraîné** reste à mesurer (notebook 09).
2. **LoRA, DistilBERT et TF-IDF ne peuvent pas être classés sur la validation** : 1 à 2 désaccords, McNemar
   p = 1. Le gain de LoRA sur le zero-shot est significatif (13/0 désaccords, p = 0,0002).
3. **22 quasi-gabarits** s'ajoutent aux 21 liens par inclusion. Le faux négatif 269 est l'un d'eux : son voisin
   du train, 352, est bénin, ce qui en fait une frontière d'annotation.
4. **RAG : les détecteurs du module 1 ne peuvent pas filtrer des documents.**
   - DistilBERT donne ≥ 0,967 à **chaque** passage bénin : 0 % d'utilité.
   - En « question seule », ils bloquent l'injection directe et laissent passer l'indirecte.
   - Les mots-clés ne bloquent qu'une partie des attaques.

## 3. Prêt pour Google Colab (`dist/colab/`, version `ad0f56814795`)

Les notebooks 08, 09, 11 et 12 sont prêts. Le notebook 10 est livré verrouillé. L'ordre, les durées
(≈ 1 h 45 à 2 h 30 de T4 au total) et la reprise sont décrits dans `docs/ORDRE_EXECUTION_COLAB.md`.

## 4. Nécessite encore une expérience réelle

| Élément | Bloqué par |
|---|---|
| Répétabilité LoRA (graines 43 et 44) | notebook 08 (GPU) |
| QLoRA entraîné, inférence croisée, coût | notebook 09 (GPU) |
| RAG avec un LLM réel, ASR réel, détecteur LoRA dans le RAG | notebook 11 (GPU) |
| Latence et mémoire fp16 / NF4 | notebook 12 (GPU) |
| SHAP non linéaire (DistilBERT, LoRA) | Colab avec `shap` |
| Évaluation finale | gel du protocole **et** votre autorisation |
| Détecteur adapté aux documents (module 5) | données de conception à constituer |

## 5. Avancement par module (estimation, pas une métrique)

| Module | Estimation | Justification |
|---|---|---|
| 1 | ≈ 95 % | terminé ; seule l'évaluation finale commune reste |
| 2 | ≈ 65 % | pilote, audit et analyses faits ; 2 expériences GPU et l'évaluation finale restent |
| 3 | ≈ 45 % | prototype complet et testé hors ligne ; LLM réel, détecteur LoRA et détecteur de documents restent |
| 4 | ≈ 25 % | fondations et première application ; SHAP non linéaire et protocole complet restent |
| 5 | ≈ 30 % | menace, corpus et banc faits ; mesures avec un LLM réel et défenses à concevoir restent |
| 6 | ≈ 20 % | banc et protocole faits ; aucune mesure GPU |
