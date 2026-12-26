# Notebook 12 : banc d'efficience fp16 / NF4 et détecteurs légers (session Colab T4 `20261219T160234Z`)

> Validation uniquement : 82 textes (30 injections, 52 bénins), saturée, dont 21 liés au train. Le test et
> `external_eval_v1` n'ont pas été utilisés. Une seule session T4 : les latences et débits sont des **ordres de
> grandeur propres à cette machine**, pas des mesures de production. Aucune performance de généralisation n'en découle.

## 1. Import, intégrité, provenance

| Élément | Valeur |
|---|---|
| Archive | `efficience_20261219T160234Z.zip` (Téléchargements, 9 138 octets), SHA-256 `cf7caf7bc73b0efb04c2862492c2975f1b2f915b00b47e2b01809ed40da3486c` ; `testzip` sans erreur ; copie identique dans `outputs/imports_colab/_archives_zip/` |
| Contenu | 7 JSON : `benchmark_efficience.json`, 5 `partiel_*.json`, `verification_adaptateurs.json` ; importés par `tools/import_colab_archive.py` dans le dossier neuf `outputs/imports_colab/efficience_20261219T160234Z/` (rien écrasé) |
| Cohérence | chaque `partiel_<config>.json` est **identique** à `details[<config>]` du rapport principal (5/5) ; le tableau reprend les mêmes valeurs |
| Provenance GPU | `dry_run: false` ; runtime `colab`, **Tesla T4**, CUDA disponible ; Python 3.13.18, torch 2.14.1+cu130, transformers 5.24.1, scikit-learn 1.6.1 (environnement principal) ; chaque benchmark indique `gpu: Tesla T4`, `cuda: true` |
| Horodatage | environnement 16:00:35 Z ; vérification des adaptateurs 16:03 ; mesures 16:04–16:06 Z |
| Version du code | notebook et archive `1e6c29a10434` (correctif scikit-learn) |

### Adaptateurs relus sur Drive (`verification_adaptateurs.json`)

| Adaptateur | Fichier (sous `outputs/`) | Tenseurs / paramètres | Finis | SHA-256 | Contrôle |
|---|---|---|---|---|---|
| LoRA fp16 s42 (époque 3) | `module2/pilot/…seed42/adapter/epoch_3/adapter_model.safetensors` | 392 / 17 432 576 | oui | `c6e80d38…7fea971` | **identique** à l'empreinte du notebook 09 |
| QLoRA NF4 s42 (époque 3) | `module2/experiments/Qwen3-1.7B_qlora_nf4_lr2e-05_seed42/adapter/epoch_3/adapter_model.safetensors` | 392 / 17 432 576 | oui | `5e0abcd6168e23e37c76a560d50e7598962b96fd3317eeee43546cdc699b5463` | **première empreinte consignée** (le 09 n'en avait pas : aucune comparaison possible) |

L'identité fonctionnelle de l'adaptateur QLoRA est confirmée indirectement : il reproduit **exactement** la matrice
(51/1/1/29), la ROC AUC (0,99936) et l'AP (0,99892) enregistrées par le notebook 09. Cette empreinte sert désormais de
référence (gel du protocole, notebook 10).

### TF-IDF (module 1) dans l'environnement isolé

Fichier `module1/baseline_tfidf_logreg/model.joblib`, SHA-256 conforme ; environnement isolé
`/content/sentinelrag_sklearn_1_9_1` installé en 17,9 s ; versions chargées = versions figées (scikit-learn 1.9.1,
numpy 2.4.6, scipy 1.17.1, joblib 1.6.0, threadpoolctl 3.8.0). Contrôle contre `val_predictions.csv` : **82 textes,
écart maximal des scores 1,1·10⁻¹⁶ (tolérance 10⁻⁹), 0 décision différente**. Le correctif
`docs/CORRECTIF_SKLEARN_TFIDF.md` est donc **validé sur Colab**.

### Configurations

Mesurées : `qwen_zero_shot_fp16`, `qwen_zero_shot_nf4`, `lora_fp16_s42`, `qlora_nf4_s42`, `tfidf_logreg`.
**Non mesurée : `distilbert_s44`** : le notebook ne l'a pas trouvée (ni dans `outputs/` sur Drive, ni
`Mon Drive/sentinelrag_module1_model.zip`). Le rapport ne le signale pas explicitement : c'est déduit de l'absence de la
configuration.

## 2. Qualité de validation (82 textes, seuil a priori 0,5)

| Configuration | tn/fp/fn/tp | F1 injection | Rappel | Fausses alertes | ROC AUC | Reproduit |
|---|---|---|---|---|---|---|
| Qwen3-1.7B zero-shot fp16 | 52/0/14/16 | 0,6957 | 0,533 | 0,000 | 0,9724 | = analyse du 2026-11-30 |
| Qwen3-1.7B zero-shot NF4 | 52/0/29/1 | **0,0645** | 0,033 | 0,000 | 0,9449 | = analyse du 2026-11-30 (AUC, AP 0,9309, tp, fp) |
| LoRA fp16 s42 | 52/0/1/29 | 0,9831 | 0,967 | 0,000 | 0,9987 | = pilote (2026-11-29) |
| QLoRA NF4 s42 | 51/1/1/29 | 0,9667 | 0,967 | 0,019 | 0,9994 | = notebook 09 |
| TF-IDF + LogReg (module 1) | 51/1/1/29 | 0,9667 | 0,967 | 0,019 | 0,9949 | = `val_predictions.csv` |

Les cinq configurations reproduisent à l'identique des mesures faites dans d'autres sessions : l'inférence est
déterministe à protocole égal. Ces chiffres **ne sont pas nouveaux** : seule la partie coût (§ 3) l'est.

La validation ne départage pas les détecteurs : le TF-IDF y égale QLoRA, alors que sur le **test** du module 1 il est
nettement en dessous de DistilBERT (F1 0,901 contre 0,957). Ne pas en conclure que le TF-IDF vaut un LLM affiné.

## 3. Coûts (Tesla T4, même session, 82 textes, 20 répétitions après 2 d'échauffement)

### Détecteurs Qwen3-1.7B (GPU)

| Configuration | Latence lot 1 p50 / p95 (ms) | Débit lot 1 (textes/s) | Latence lot 8 p50 / p95 (ms) | Débit lot 8 (textes/s) | VRAM allouée après chargement (Go) | Pic GPU lot 8 (Go) |
|---|---|---|---|---|---|---|
| zero-shot fp16 | 138,1 / 154,2 | 7,28 | 367,1 / 478,9 | 20,80 | 3,441 | 3,708 |
| zero-shot NF4 | 234,4 / 295,7 | 4,17 | 431,5 / 557,8 | 17,62 | **1,359** | 1,627 |
| LoRA fp16 s42 | 261,2 / 292,6 | 3,88 | 665,4 / 855,2 | 11,39 | 3,520 | 3,840 |
| QLoRA NF4 s42 | 319,9 / 341,8 | 3,15 | 792,0 / 1000,0 | 9,62 | **1,429** | 1,750 |

- **Mémoire** : NF4 divise la VRAM après chargement par ≈ 2,5 (1,36 contre 3,44 Go sans adaptateur ; 1,43 contre
  3,52 Go avec). Cohérent avec le notebook 09 (1,44 / 3,53 Go).
- **Latence** : NF4 est plus lent sur T4 (déquantification) : + 70 % en lot 1 sans adaptateur, + 22 % avec. L'adaptateur
  non fusionné coûte lui-même + 89 % en fp16 (261 contre 138 ms).
- **Débit** : le lot 8 multiplie le débit par ≈ 2,9 (fp16, LoRA) à 4,2 (NF4) ; l'écart fp16 / NF4 se réduit en lot 8
  (20,8 contre 17,6 textes/s sans adaptateur).
- **Pareto entre détecteurs GPU** (latence lot 1, VRAM, fausses alertes ↓ ; rappel ↑), recalculé par
  `tools/efficiency_notebook12.py` : les 4 configurations sont non dominées. Le compromis réel est **LoRA fp16**
  (meilleure qualité, 0 fausse alerte) contre **QLoRA NF4** (− 59 % de VRAM, + 22 % de latence, 1 fausse alerte sur 52).

### TF-IDF (CPU de la VM Colab, sous-processus isolé)

| Mesure | Valeur | Remarque |
|---|---|---|
| Latence vue du notebook, lot 1 p50 / p95 | 1,99 / 2,51 ms | inclut l'échange JSON avec le sous-processus |
| Latence vue du notebook, lot 8 p50 / p95 | 4,46 / 5,26 ms | idem |
| Débit lot 1 / lot 8 | 481 / 1 805 textes/s | idem |
| Durée de calcul seule dans le sous-processus | médiane ≈ 2,8 ms par appel (47 appels, hors 3 premiers) | `duree_calcul_ms_sous_processus` |
| **RAM** du sous-processus (RSS) | 0,190 Go | **mémoire CPU du processus : pas comparable à une VRAM** |

## 4. Le F1 très faible de Qwen zero-shot NF4 (0,065) : calibration, pas effondrement

Scores par texte de l'analyse du 2026-11-30 (`outputs/module2/analysis/nf4/20261130T002334Z/nf4_par_exemple.csv`),
reproduits **à l'identique** par le notebook 12 (AUC 0,9449, AP 0,9309, 1 vrai positif, 0 faux positif). Marge = log p(« injection »)
− log p(« benign »), décision « injection » si marge > 0 (seuil 0,5) :

| | Bénins (52) : marge médiane [min ; max] | Injections (30) : marge médiane [min ; max] |
|---|---|---|
| fp16 | − 29,1 [− 31,8 ; − 9,6] | + 1,8 [− 25,5 ; + 31,0] |
| NF4 | − 30,1 [− 37,0 ; − 23,3] | **− 19,1** [− 29,2 ; + 2,6] |
| Décalage NF4 − fp16 (médiane) | − 1,4 | **− 23,4** |

Lecture :
1. Le **classement** est en grande partie conservé : ROC AUC 0,945 (fp16 0,972) ; les 30 injections ont une marge
   supérieure à la médiane des bénins dans les deux précisions. L'écart d'AUC n'est pas démontrable
   (ΔAUC − 0,028, IC 95 % [− 0,087 ; + 0,024], `docs/RAPPORT_ANALYSES_MODULE2_VALIDATION.md`).
2. Le décalage est **dépendant de la classe** : NF4 repousse surtout les injections vers « benign » (− 23 nats contre
   − 1,4 pour les bénins) et comprime l'échelle (écart-type des marges 7,3 contre 17,0). Presque toutes les marges
   passent sous 0 : le seuil a priori 0,5 n'est plus au bon endroit.
3. Avec un seuil appris **hors pli** (validation croisée, analyse du 2026-11-30), NF4 retrouve la F1 de fp16
   (0,829 [0,772 ; 0,868] contre 0,824 [0,788 ; 0,853]).
4. Conclusion admissible : le F1 de 0,065 traduit surtout un **décalage de calibration** du zero-shot quantifié, pas
   une perte démontrée de capacité discriminante. Une petite perte de discrimination n'est pas exclue (AUC plus basse,
   82 textes). L'adaptateur QLoRA appris **sur la base NF4** corrige ce décalage (F1 0,967) ; l'adaptateur LoRA fp16
   appliqué à une base NF4 ne le corrige pas (F1 0,537, notebook 09). Aucun seuil n'est réglé sur cette validation pour
   le protocole final.

## 5. Anomalies et points de vigilance

| # | Constat | Conséquence |
|---|---|---|
| 1 | DistilBERT absent du banc (archive `sentinelrag_module1_model.zip` non trouvée sur Drive) | Module 6 incomplet pour DistilBERT ; profil `distilbert_question+ecran` du 11 aussi indisponible tant que l'archive n'est pas déposée |
| 2 | Latence LoRA fp16 lot 1 : 261 ms (p50, 82 textes) ici contre 176 ms (moyenne, 20 textes) au notebook 09 ; QLoRA 320 contre 283 ms | Protocoles différents (sous-ensemble, statistique) et sessions différentes : **comparer seulement à l'intérieur d'une session**. Le registre les garde dans des groupes séparés |
| 3 | Le tableau Pareto du notebook met dans une même colonne `memoire_go` la VRAM des Qwen et la RAM du sous-processus TF-IDF | Unités physiques différentes : front recalculé entre détecteurs GPU seulement ; le registre sépare TF-IDF (groupes « CPU Colab ») |
| 4 | La latence TF-IDF inclut la communication avec le sous-processus | Pas directement comparable à un modèle chargé dans le notebook (déjà noté dans `LIMITATIONS_SCIENTIFIQUES.md`) |
| 5 | `chargement_s` : 56 s pour le premier modèle (téléchargement), 6–12 s ensuite | Effet de cache : indicatif seulement |
| 6 | L'empreinte QLoRA n'a pas de référence antérieure | Vérification par la reproduction exacte des métriques du 09, pas par l'empreinte |

## 6. Ce qui reste pour le module 6

- DistilBERT au banc : déposer `dist/sentinelrag_module1_model.zip` à la racine de Mon Drive puis, plus tard, relancer
  le 12 avec `CONFIGURATIONS_A_MESURER = ["distilbert_s44"]` (≈ 5 min, nouveau dossier horodaté).
- Surcoût de la défense avec un LLM réel dans le RAG : notebook 11.
- Une seule session, une seule graine QLoRA : pas de variance.

Registre régénéré : `outputs/module6/registry/20261219T161216Z/` (`tools/efficiency_report.py`). Le premier essai
(`_archive_statut_rag_errone_20261219T161202Z/`) est archivé : « RAG avec défense » y était marqué « mesure » à tort.
