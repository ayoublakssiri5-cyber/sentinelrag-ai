# Notebook 10 — validation du protocole et gel (phase A) : procédure préparée, non exécutée

> Aucun verrou n'est désactivé. La phase A **n'évalue rien** : elle enregistre le protocole et les SHA-256 de tous les
> artefacts dans `outputs/module2/final_eval/gel_<id>.json`. Pour cela, `freeze()` lit les octets des fichiers déclarés
> afin de les **hacher**, y compris les deux jeux finaux ; leur contenu n'est ni évalué, ni affiché, ni utilisé. La phase B
> (évaluation) exige ensuite une phrase d'autorisation distincte.

## État constaté (2026-12-20)

La session de contrôle s'est arrêtée sur « aucun protocole gelé » (cellule 4). La cellule 2 (pré-contrôle) lève
« VERROUILLÉ : artefact manquant… » au moindre écart ; *Tout exécuter* s'arrêtant à la première exception, elle est donc
**passée** : LoRA s42 / s43 / s44, QLoRA s42 (empreintes `adapter_model.safetensors`), DistilBERT, TF-IDF conformes, jeux
finaux présents. (Sortie textuelle du pré-contrôle à conserver si disponible.)

## Étapes

| # | Qui | Action | Contrôle |
|---|---|---|---|
| 1 | **vous** | Approuver explicitement `docs/PROPOSITION_final_protocol.yaml` (différences avec le brouillon : artefacts seulement) | — |
| 2 | vous (ou moi sur autorisation explicite de cette seule copie) | Recopier la proposition dans `configs/final_protocol.yaml` avec `status: pret_a_geler` | `tests/test_notebook10_prep.py` adapté ; seules les différences annoncées |
| 3 | moi | Régénérer le notebook 10 et construire le paquet : `python tools/build_package_nb10.py --sans-adaptateurs` → `sentinelrag_colab_upload_nb10_<version>.zip` (nom versionné : rien n'est remplacé sur Drive) | empreintes, `check_project.py` |
| 4 | vous | Déposer ce ZIP à la racine de « Mon Drive » (même compte), importer le notebook, **`GELER_PROTOCOLE = True`**, `AUTORISATION = ""` (vide), *Tout exécuter* | pré-contrôle OK → « protocole gelé : <id> » + phrase affichée → arrêt au verrou (autorisation absente) |
| 5 | vous → moi | Transmettre `outputs/module2/final_eval/gel_<id>.json` | `python tools/verify_freeze_record.py gel_<id>.json` : protocole = local, statut, artefacts déclarés, jeux finaux = empreintes locales (`573a6c7c…`, `f84eb79d…`), TF-IDF, DistilBERT, 4 adaptateurs, identifiant et phrase cohérents |
| 6 | **vous** | Décision sur la phase B (évaluation unique) — **autorisation distincte**, hors de cette procédure | — |

## Points de vigilance

- Le compte Google monté doit être celui qui contient les adaptateurs (au notebook 11 bis, un autre dossier avait été
  monté). Le pré-contrôle le vérifie et bloque sinon.
- Ne pas relancer la phase A après un gel réussi : le fichier de gel est créé en mode exclusif (une deuxième tentative
  échoue sans effet).
- Toute modification du protocole ou d'un artefact après le gel invalide l'autorisation (vérifiée en phase B).
