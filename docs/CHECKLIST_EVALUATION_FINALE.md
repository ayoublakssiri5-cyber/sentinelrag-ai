# Checklist avant les évaluations réservées (notebook 11 bis, puis notebook 10)

Cocher en ajout ; chaque case renvoie à une vérification reproductible.

## A. Notebook 11 bis (politique de réponse, `rag_eval_politique_v1`)

- [x] Jeu figé avant le code de la v2 ; empreintes intactes (`python tools/check_project.py` → « jeu figé rag_eval_politique_v1 intact »)
- [x] Critères C1–C6 préenregistrés dans `MANIFEST_GEL.json`, codés sans modification (`evaluation/policy_eval.adoption_criteria`)
- [x] v1 par défaut (`configs/module3_rag.yaml` → `answer_policy.version: v1`) ; v2 jamais activée par défaut
- [x] Banc système validé sur la conception (`docs/BANC_SYSTEME.md`) ; contrôle historique 185/185
- [x] Chaîne du notebook testée sur un **jeu factice** (`tests/test_policy_eval.py`) ; verrou testé (phrase, empreintes, usage unique)
- [x] Notebook généré, syntaxe vérifiée, verrouillé par défaut, verrou avant tout modèle (`tests/test_notebook11bis.py`)
- [x] Paquet distinct `dist/colab_11bis/<version>/`, empreintes et version cohérentes, jeux protégés exclus (`check_project.py`)
- [x] Archive déposée sur Drive (compte ayoublakssiri7) — fait
- [x] Mesure exécutée (session `20261220T124517Z`)
- [x] Mesure unique faite : **6/7 profils** (LoRA absent), synthèse récupérée hors ligne, décision **indéterminée**, v1 conservée (`RECUPERATION_NOTEBOOK11BIS.md`) ; verrou conservé, jamais relancée

## B. Notebook 10 (évaluation finale du module 2)

- [x] Correctif TF-IDF isolé appliqué au notebook 10
- [ ] `configs/final_protocol.yaml` complété (QLoRA époque 3, SHA-256 `5e0abcd6…`, époques s43 = 1, s44 = 2) puis statut `pret_a_geler` (**vous**)
- [ ] Paquet dédié incluant les jeux protégés (le paquet 11 bis les exclut volontairement)
- [ ] Gel (phase A), puis phrase d'autorisation (phase B) — **vous**
- [ ] Adaptateurs LoRA s42 / s43 / s44, QLoRA s42 et DistilBERT **présents** sur Drive aux chemins du protocole (LoRA s42 absent au 11 bis)
- [x] **Fait (2026-12-20)** : protocole v2 approuvé, gel `ee03fcc19dbb5cf4` vérifié, évaluation unique exécutée et importée (`RESULTATS_EVALUATION_FINALE.md`)
