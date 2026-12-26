# Notebook 08 : répétabilité LoRA fp16, graines 43 et 44 (session Colab T4 `20261130T011211Z`)

> Validation uniquement (82 textes, saturée, liée en partie au train). Le test et `external_eval_v1` n'ont pas
> été évalués. Ces résultats montrent la **stabilité de l'entraînement** d'une graine à l'autre ; ils ne
> prouvent ni une performance ni une robustesse en production.

## 1. Import et archivage

| Élément | Emplacement |
|---|---|
| Archive téléchargée (copie intacte) | `outputs/imports_colab/_archives_zip/lora_fp16_graines_43_44_20261130T011211Z.zip`, SHA-256 `d5df9e4f…a7b2bb` |
| Contenu extrait (18 fichiers, contrôlés) | `outputs/imports_colab/lora_fp16_graines_43_44_20261130T011211Z/experiments/` |
| Adaptateurs (poids) | **restés sur Drive**, jamais copiés ni modifiés : `MyDrive/SentinelRAG-AI/outputs/module2/experiments/<expérience>/adapter/` |

## 2. Résultats

| | Graine 42 (pilote) | Graine 43 | Graine 44 |
|---|---|---|---|
| Pas / pas sautés | 174 / 2 | 174 / 2 | 174 / 3 |
| Critères de stabilité | 6/6 | 6/6 | 6/6 |
| Époque retenue (F1 val, puis NLL val) | 3 | **1** | **2** |
| NLL de validation par époque | 0,065 / 0,066 / 0,056 | 0,068 / 0,100 / 0,077 | 0,104 / 0,054 / 0,067 |
| F1 injection val (époque retenue) | 0,9831 | 0,9831 | 0,9831 |
| Confusion | TP 29, FN 1, TN 52, FP 0 | idem | idem |
| Durée d'entraînement / pic de VRAM | 375 s / 6,36 Go | 362 s / 6,36 Go | 369 s / 6,37 Go |
| Abstentions en génération libre | 0 | 0 | 0 |

- **Décisions identiques sur les 82 textes** pour les 3 graines : accord 1,0, aucun désaccord, McNemar non
  calculable. La seule erreur commune est **269**, déjà analysé comme frontière d'annotation.
- Moyenne et écart-type de la F1 : 0,9831 ± 0,0000. Cet écart nul reflète la **saturation** de la validation
  (une erreur sur 82), pas une absence de variance du modèle. Les NLL de validation et les époques retenues
  diffèrent selon la graine.
- La F1 est identique aux trois époques pour chaque graine. La sélection est donc faite **par la NLL de
  validation**, comme la règle le prévoit. Le test n'intervient jamais.

## 3. Contradiction `learning_rate = 2e-5` / `training.learning_rate = 2e-4`

**Cause.** Dans `spec.json`, `spec.training` est une copie brute de la section `training:` de
`configs/module2_llm.yaml`. Elle contient des valeurs par défaut que ce fichier signale lui-même comme
« NON VALIDÉ » : lr 2e-4, lot 8 × 1. Ces champs ne sont **pas** utilisés : `ExperimentSpec.tcfg()` les
remplace par les valeurs du protocole avant l'appel à `train_adapter`, exactement comme le faisait le
notebook 06. Le lot est concerné aussi, pas seulement le learning rate.

| Paramètre | `spec.training` (non utilisé) | Effectif |
|---|---|---|
| learning rate | 2e-4 | **2e-5** |
| lot × accumulation | 8 × 1 | **4 × 2** |
| époques | 3 | 3 |

**Preuves tirées des journaux** :

- learning rate maximal journalisé = 2,0e-5 pour les graines 43 et 44 ;
- 174 pas = 3 × ⌈⌈464 / 4⌉ / 2⌉, nombre attendu **seulement** avec un lot de 4 et 2 accumulations.

**Correction**, sans modifier aucun résultat :

- une note `correction_metadonnees_entrainement.json` est **ajoutée** à chaque dossier : valeurs effectives,
  champs trompeurs, vérifications du journal. Elle est écrite par `tools/annotate_training_metadata.py`, en
  création exclusive :
  - en local, dans le dossier importé ;
  - sur Drive, par l'étape 0 du notebook 09 ;
- le rapport de comparaison du notebook 09 donne explicitement l'entraînement effectif.

`spec.json` n'est **pas** réécrit : son empreinte protège la reprise (`ProtocolMismatch`), et la modifier
casserait la traçabilité des graines 43 et 44. La structure de la spécification reste la même pour QLoRA,
afin que les specs LoRA et QLoRA ne diffèrent que par la précision.

## 4. Pour le protocole final (à faire au moment du gel, pas maintenant)

Il faudra ajouter dans `configs/final_protocol.yaml → models.lora_fp16.artifacts` les adaptateurs suivants :

- `module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed43/adapter/epoch_1` ;
- `module2/experiments/Qwen3-1.7B_lora_fp16_lr2e-05_seed44/adapter/epoch_2`.

Ce fichier n'est pas modifié maintenant : toute modification de `configs/` change la version du code et
obligerait à redéposer l'archive avant le notebook 09.
