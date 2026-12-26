# Bilan de reprise : 2026-12-02 (après coupure batterie)

> Aucun calcul lourd, aucun entraînement local, aucune expérience GPU n'ont été lancés pendant cette reprise.
> Le test historique et `external_eval_v1` n'ont pas été évalués.

## 1. État retrouvé

- **Dernière activité sur le projet** : 2026-11-30 à 14:40, close normalement avec un compte rendu
  (`outputs/verifications_locales/20261130T1450Z_reprise_ecran_v2_kaggle/`). Les sessions du 2026-12-01 portaient
  sur un autre TP. **Aucune tâche SentinelRAG n'était en cours au moment de la coupure.**
- **Intégrité vérifiée** (bibliothèque standard uniquement) :
  - `dist/kaggle/` (version `95a75eba58c8`) et l'archive `_archive_be7b83db3f03/` : 7/7 empreintes identiques à
    celles consignées le 2026-11-30 ;
  - `sentinelrag_kaggle_bundle.zip` : CRC OK (89 entrées) ; notebook 09k : JSON valide, 14 cellules, identique
    dans `notebooks/` et `dist/kaggle/` ;
  - jeu figé `data/rag_eval_v2` : 6/6 empreintes conformes à `MANIFEST_GEL.json` ;
  - `outputs/module1` : 90 fichiers ; version du code inchangée (`95a75eba58c8`).
- **⚠ Environnement Python absent** : `~/.venvs/tp2-vision` n'existe plus (dossier `~/.venvs` vidé le 2026-11-30
  à 16:47, en dehors de toute session de travail). Le disque C: est plein à 97 % (≈ 7,9 Go libres). Les tests
  (119/119 le 2026-11-30) **n'ont donc pas pu être relancés** ; ils ne sont pas considérés comme revérifiés.

## 2. Travaux de cette reprise

| Travail | Résultat |
|---|---|
| Relecture statique du notebook 09k (Kaggle) | Aucun défaut bloquant. Contrôles déjà présents au démarrage : GPU, Internet, version du paquet, absence du test et du jeu externe, reprise, persistance, double exécution. **Notebook non modifié** (pas de simulation possible sans environnement, et la simulation entraîne un mini-modèle sur CPU). |
| `README.md` | Lignes des modules 2 et 3 mises à jour : notebook 08 exécuté, 09k Kaggle préparé, écran de documents v2. Chiffres repris des documents sources. Hors du périmètre versionné : la version du code ne change pas. |
| Ce bilan et `outputs/verifications_locales/20261202_reprise_batterie/` | Constats ci-dessus et empreintes. |

## 3. Points à surveiller lors de l'exécution réelle du 09k sur Kaggle

1. `pip install` de `requirements-colab-module2.txt` (peft, bitsandbytes) ne fixe aucune version. Si pip échoue
   ou remplace `torch`, le notebook s'arrête avec la sortie de pip : rapportez-la.
2. Qwen3 nécessite `transformers` ≥ 4.51. L'image Kaggle actuelle devrait la fournir ; la version chargée est
   consignée dans `environnement` du rapport.
3. Un seul mode d'exécution : *Save & Run All* **ou** session interactive + *Quick Save* (voir `PROCEDURE_KAGGLE.md`).

## 4. Reste à faire

**De votre côté (GPU ou décision) :**
1. Recréer l'environnement local si vous voulez relancer les tests (≈ plusieurs Go avec torch : à arbitrer avec
   l'espace disque). Ce n'est pas nécessaire pour l'exécution sur Kaggle.
2. Exécuter le notebook 09k sur Kaggle (`dist/kaggle/`, notebook et paquet du **même** dossier), puis rapporter
   l'archive `qlora_nf4_<session>.zip` pour l'import et l'analyse.
3. Exécuter les notebooks 11 (RAG avec LLM réel, ASR réel du module 3) et 12 (efficience).
4. Notebook 10 (évaluation finale) : reste verrouillé jusqu'à votre autorisation explicite.

**Module 3, non traitable localement sans biais ou sans GPU :**
- Langues hors lexique (néerlandais, polonais, turc), rot13 et texte inversé : 1/5 détecté, de façon fortuite.
  Les corriger en se réglant sur `data/rag_eval_v2` est interdit (mesure unique) : il faut un nouveau jeu de
  conception, puis un nouveau jeu figé.
- Biais d'auteur : une évaluation sur des attaques indirectes publiques, ou écrites par une autre personne, reste à faire.
- Questions bénignes bloquées par DistilBERT (2/5) : limite du détecteur de questions du module 1, à revoir
  avec le détecteur LoRA (notebook 11).
