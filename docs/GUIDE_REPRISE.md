# Guide de reprise — SentinelRAG AI (pour une nouvelle session de travail)

> Dernière mise à jour : 2026-12-03 ≈ 15:00 UTC (QLoRA importé). Lire dans l'ordre, puis reprendre au § 4.

## 1. Lire d'abord

1. `docs/ETAT_DU_PROJET.md` (statut vérifié par module) ; 2. `docs/ROADMAP_FINALISATION.md` (tâches priorisées) ;
3. `docs/LIMITATIONS_SCIENTIFIQUES.md` ; 4. fin de `docs/JOURNAL_EXPERIENCES.md` ; 5. `docs/BILAN_SESSION_AUTONOME_20261202.md`.

## 2. Règles non négociables

Ne pas modifier les splits ni les jeux figés (`data/rag_eval_v2`, `data/rag_eval_v3`) ; ne jamais lire le test historique
ni `external_eval_v1` pour régler ; **ne pas ouvrir ni exécuter le notebook 10 sans autorisation explicite** ; ne rien
supprimer (archiver `_archive_…` + `LISEZMOI.txt`) ; aucun entraînement local ; pas de torch local (disque plein).

## 3. Environnement et vérifications (2 min)

```bash
cd C:\Users\ayoub\sentinelrag-ai
set PY=%USERPROFILE%\.venvs\sentinelrag-light\Scripts\python.exe
%PY% tools\check_project.py            # 0 erreur attendue
%PY% -m unittest discover -s tests     # sans torch : erreurs attendues seulement pour torch/peft (module 2, DistilBERT)
python tools\snapshot_manifest.py      # manifeste + différences depuis le précédent
```

## 4. Où reprendre

1. **QLoRA : fait** (2026-12-03, `docs/RESULTATS_NOTEBOOK09_QLORA.md`) ; ne pas relancer le 09.
2. **Notebook 12 : fait** (2026-12-19, `docs/RESULTATS_NOTEBOOK12_EFFICIENCE.md`) ; ne pas le relancer (sauf DistilBERT seul).
   **Notebook 11 (P0)** : demander à l'utilisateur s'il a déposé `dist/colab/sentinelrag_colab_upload.zip`
   (version `1e6c29a10434`) dans Mon Drive du compte **ayoublakssiri7** (`?authuser=6` dans Colab ; `authuser=<e-mail>`
   ne marche pas). Archives rapportées : `tools/import_colab_archive.py`, puis `tools/efficiency_report.py`.
   Si le code change (`src/`, `configs/`), régénérer les notebooks (`tools/build_notebooks_module2.py`, nbformat est
   installé dans le venv léger) **et** l'archive (`tools/build_colab_upload.py`), sinon la 1re cellule refuse.
2. Sinon, tâches locales P1/P2 de la feuille de route (démo visuelle, écran v4 avec **nouveau jeu figé d'abord**).

## 5. Repères techniques

- Façade RAG : `src/sentinelrag/rag/system.py` (profils, `availability`, `ask`, `evaluate_questions`).
- Démo : `python app/server.py` (127.0.0.1:8765) ; doc : `docs/DEMO_WEB.md`, API : `docs/API.md`.
- Banc : `tools/adversarial_bench.py` ; explications : `tools/explain_document_screen.py` ; efficience : `tools/efficiency_report.py`.
- Version du code : `python tools/deploy_version.py` (change à chaque modification de `src/` ou `configs/`) ; paquets
  `dist/colab` (`1e6c29a10434`, 2026-12-03) et `dist/kaggle` (`95a75eba58c8`, non reconstruit : plus nécessaire).

## Mise à jour du 2026-12-20

Notebook 11 **fait** (session `20261219T230712Z`, `docs/RESULTATS_NOTEBOOK11_RAG_LLM.md`) ; ne pas le relancer. Analyse :
`python tools/notebook11_rag_llm.py` ; registre : `python tools/efficiency_report.py`. Plus aucun notebook GPU en attente
sauf DistilBERT seul au 12 (facultatif) ; prochaines tâches : `docs/ROADMAP_FINALISATION.md` (mise à jour du 2026-12-20) ;
le notebook 10 reste **verrouillé** (gel + autorisation explicite).

**Règle ajoutée le 2026-12-20** : `data/rag_eval_politique_v1` est **figé** (lecture seule par procédure, empreintes vérifiées par
`tools/check_project.py`) ; il ne sert qu'à la mesure unique de la politique v1 / v2 selon les critères de son `MANIFEST_GEL.json`.
Ne jamais l'utiliser pour concevoir la v2 ; ne pas y exécuter l'écran, les détecteurs ni un générateur avant la mesure autorisée.

## Procédure de reprise à jour (2026-12-20, version du code `af52324e33c0`)

1. Lire `docs/DOSSIER_TECHNIQUE.md` (architecture, modules, inventaires, résultats réels / rejoués / simulés), puis
   `docs/CHECKLIST_EVALUATION_FINALE.md`.
2. Vérifier : `python tools/check_project.py` (0 erreur ; jeux figés intacts ; paquets 11 bis cohérents) et
   `python -m unittest discover -s tests` (les tests PyTorch sont **ignorés** avec la raison « torch absent », ce ne sont
   pas des échecs).
3. Prochaine action : exécution de contrôle puis, sur décision explicite, mesure unique du notebook 11 bis
   (`docs/PROCEDURE_NOTEBOOK11BIS.md`). Ensuite : import de l'archive, analyse, décision selon C1–C6.
4. Interdits permanents : lire les cas de `data/rag_eval_politique_v1` (la vérification par défaut de
   `tools/verify_rag_eval_politique.py` ne contrôle que les empreintes ; `--validite` relit les cas : accord requis),
   les jeux protégés, exécuter le notebook 10, activer la v2 par défaut, modifier C1–C6.
