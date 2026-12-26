# Audit du pilote LoRA et analyses légères (module 2) — procédure

Ce document décrit l'exécution des étapes a et b du plan (`docs/PLAN_MODULE2_APRES_PILOTE.md`, § 8) :

- **a.** audit des checkpoints sur Google Drive, sur un environnement **Colab CPU** ;
- **b.** analyses légères en local (secondes, aucun modèle chargé).

Aucune de ces étapes n'entraîne de modèle, ne relance d'inférence, ni n'évalue le test ou `external_eval_v1`.

## 1. Notebook 07 sur Colab CPU

**Fichier à importer :** `dist/07_audit_checkpoints_drive_cpu.ipynb`. C'est le seul fichier nécessaire :
aucune archive n'est à déposer, et l'archive `sentinelrag_colab_upload.zip` déjà sur Drive ne sert pas ici.

Le notebook est **autonome**. Il embarque :

- le code d'audit (`tools/checkpoint_audit.py`, testé en local) ;
- les valeurs de référence, générées le 2026-11-29 à partir des copies téléchargées du pilote
  `outputs/module2/pilot/colab/20261129T213505Z/` : configuration LoRA, 174 pas, 2 pas sautés,
  historique des 3 époques, 17 432 576 paramètres, SHA-256 des 13 fichiers de résultats et des 6 fichiers
  protégés.

### Pas à pas

1. Dans Colab, faites *Fichier → Importer un notebook* et choisissez `07_audit_checkpoints_drive_cpu.ipynb`.
2. Faites *Exécution → Modifier le type d'exécution → **CPU** → Enregistrer*. Aucun quota GPU n'est consommé.
3. Faites *Exécution → Tout exécuter* et autorisez Google Drive avec le **même compte** que pour le pilote.
4. Le notebook enchaîne les étapes suivantes (environ 2 à 5 minutes, surtout la lecture d'environ 0,5 Go sur Drive) :
   - il localise `MyDrive/SentinelRAG-AI`, ou un dossier `SentinelRAG-AI` jusqu'à trois niveaux plus bas, puis le pilote
     `Qwen3-1.7B_lora_fp16_lr2e-05_seed42` ;
   - il contrôle `epoch_1`, `epoch_2`, `epoch_3` et `last` (voir le tableau ci-dessous) ;
   - il copie les log-probabilités `zero_shot_fp_logprobs.npy` et `zero_shot_nf4_logprobs.npy`, ou signale
     qu'elles sont **absentes**, sans rien recalculer ;
   - il écrit le rapport dans un dossier **nouveau** `outputs/module2/pilot/verifications/audit_<session>/`,
     télécharge l'archive `audit_checkpoints_<session>.zip`, puis synchronise et démonte Drive.
5. Envoyez-moi l'archive, ou au minimum `checkpoint_audit.json` et `resume_audit.md`.
6. Faites *Exécution → Déconnecter et supprimer l'environnement d'exécution*.

### Contrôles et verdict

| Contrôle | Échec si |
|---|---|
| `epoch_k.present`, `.entete_safetensors` | dossier absent ; en-tête illisible ; plages d'octets non contiguës, incohérentes avec forme × type, ou fichier tronqué |
| `epoch_k.tenseurs`, `.nombre_parametres`, `.nombre_couches` | valeur non finie ; rang ≠ 16 ; couche incomplète (7 modules × A/B) ; nombre de paramètres ≠ 17 432 576 ; nombre de couches ≠ 28 |
| `epoch_k.adapter_config` | r, alpha, dropout, modules cibles ou modèle de base différents de la configuration |
| `poids.last_egal_epoch_3` | un tenseur de `last` diffère de `epoch_3`. **Seuls les poids sont comparés** : les métadonnées (`README.md`, `training_state.pt`, `progress.json`) sont seulement listées |
| `poids.epoch_k_different_epoch_k+1` | deux époques consécutives ont des poids identiques |
| `reprise.progress`, `.training_state`, `.etat_complet`, `.historique_vs_rapport` | époque ≠ 3, pas ≠ 174, pas sautés ≠ 2 ; état non terminé ; optimiseur, scheduler, GradScaler ou graines absents ; historique différent du rapport |
| `reprise.fichiers_temporaires` | **avertissement** si `last.tmp`, `last.old` ou un fichier partiel existe. Rien n'est supprimé |
| `resultats.*`, `proteges.*` | SHA-256 d'un résultat du pilote, d'un split, du jeu externe ou du rapport du notebook 05 différent de la référence. Le test et le jeu externe ne sont **pas lus** : seule leur empreinte est calculée |
| `nf4.*` | forme ≠ 82 × 2 ; valeurs non finies ; fp16 différent du CSV zero-shot ; accord et décalage différents du rapport. **Avertissement** si un fichier est absent |
| `audit.non_destructif` | un fichier de `outputs/` a changé de taille ou de date pendant l'audit, ou a disparu |

Le verdict est l'un des trois suivants :

- **CONFORME** : aucun échec ni avertissement ;
- **CONFORME AVEC AVERTISSEMENTS** : aucun échec, au moins un avertissement ;
- **NON CONFORME** : au moins un échec.

### Garanties de non-destruction

- Les fichiers audités sont ouverts en lecture. Les tenseurs sont chargés sur CPU.
- Le dossier de sortie est créé avec `exist_ok=False`, et chaque fichier en création exclusive (`open(..., "xb")`).
  Le notebook échoue plutôt que d'écraser.
- La taille et la date de tous les fichiers de `outputs/` sont relevées avant et après l'audit.

## 2. Analyses légères en local

À lancer depuis la racine du projet, avec le venv `tp2-vision`. Chaque script lit **seulement train et val**,
après avoir vérifié leurs SHA-256 contre le rapport du pilote. Toute lecture d'un fichier du test ou du jeu
externe lève `SealedFileError` (`tools/analysis_common.py`). Chaque exécution écrit dans un dossier
**horodaté et neuf**, sous `outputs/module2/analysis/<analyse>/` : rien n'est écrasé.

| Script | Sorties | Durée |
|---|---|---|
| `python tools/audit_val_links.py` | `val_train_links/<h>/` : `val_links.csv`, `val_train_pairs.csv`, `val_links_summary.json`, `resume.md` | ≈ 6 s |
| `python tools/compare_val_models.py` | `compare_val/<h>/` : `metriques.csv`, `comparaisons_appariees.csv`, `erreurs_modeles_principaux.csv`, `comparaison_val.json`, `resume.md` | ≈ 11 s |
| `python tools/analyse_fn_269.py` | `fn_269/<h>/` : `fn_269_dossier.json`, `voisins_train.csv`, `famille_persona.csv`, `resume.md` | ≈ 6 s |
| `python tools/analyse_nf4_local.py` | `nf4/<h>/` : `nf4_diagnostics.json`, `nf4_par_exemple.csv`, `resume.md` | < 5 s |

### Après le notebook 07 : analyse NF4

1. Décompressez `audit_checkpoints_<session>.zip` dans `outputs/module2/pilot/verifications/`. Cela donne
   `.../verifications/audit_<session>/nf4/*.npy`.
2. Lancez `python tools/analyse_nf4_local.py`. Le script prend le dossier `audit_*` le plus récent ; on peut
   aussi lui passer un chemin explicite.
3. **Sans les deux `.npy`**, le script affiche « log-probabilités fp16/NF4 absentes — aucune inférence n'est
   relancée » et s'arrête avec le code 2. C'est l'état actuel.

### Méthodes statistiques (`compare_val_models.py`)

- **Proportions** (rappel, fausses alertes, accuracy) : intervalles exacts de Clopper-Pearson et de Wilson à
  95 %. Le bootstrap percentile donne [1 ; 1] quand il n'y a aucune erreur.
- **F1 et différences appariées** : bootstrap **stratifié par classe** (30 injections et 52 bénins à chaque
  tirage), 10 000 tirages, graine 0.
- **Désaccords** : McNemar exact bilatéral. Il faut au moins 6 désaccords tous dans le même sens pour avoir
  p < 0,05 sur ces données.
- **Sous-ensembles** :
  - val complète (82 textes) ;
  - non liés par inclusion (61, définition du notebook 06) ;
  - non liés au sens strict (39) ;
  - liés de même label (23) ;
  - liés de label opposé ou mixte (20).

## 3. Contrôles locaux faits avant livraison

| Contrôle | Résultat |
|---|---|
| Tests unitaires, `python -m unittest discover -s tests` | 56 tests OK : les 40 précédents et 16 nouveaux (`tests/test_module2_audit.py`). Dans `tp2-vision`, 5 tests d'entraînement sont sautés faute de `peft` ; tous passent dans le venv qui contient `peft` |
| Code d'audit sur un **vrai** adaptateur PEFT (smoke 0.6B local) | en-tête valide, 392 tenseurs, 28 couches, clés conformes |
| `python tools/run_nb07_simulation.py <dossier hors projet>` | notebook 07 exécuté de bout en bout sur un Drive simulé, avec des adaptateurs synthétiques aux formes de Qwen3-1.7B : **conforme** (NF4 absent → avertissement seul), **corrompu** (fichier tronqué + `last.old` → NON CONFORME), **nf4_present** (CONFORME, puis chaîne archive → `analyse_nf4_local.py` cohérente). Dans les trois cas, aucun fichier existant n'est modifié et seul `verifications/audit_<session>/` apparaît |
| Analyses sur les vraies données | 21 liens par inclusion retrouvés (= notebook 06) ; module 1 inchangé (90 fichiers, empreintes identiques avant et après) |
