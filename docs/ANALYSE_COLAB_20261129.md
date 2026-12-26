# SentinelRAG AI — Module 2 · Analyse du 1er passage réel sur Colab (2026-11-29)

**Source :** `outputs/module2/env_check/colab/20261129T002139Z/rapport_verification.json`, conservé tel
quel. Session Colab gratuite : Tesla T4 (capacité 7.5, 15,6 Go), CUDA 13.0, Python 3.13.16, torch
2.14.1+cu130, transformers 5.22.1, peft 0.21.2, bitsandbytes 0.50.2.

**Verdict de ce passage :** NON PRÊT, 11 contrôles réussis et 2 en échec. Aucun fine-tuning n'a été
lancé ; les chiffres ci-dessous sont techniques et **ne sont pas des résultats de classification**.

---

## 1. Échec torchao — cause identifiée et corrigée

| | |
|---|---|
| Contrôles en échec | `10_main_model_fp16`, `11_smoke_lora_fp16` |
| Message | `ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported` |
| D'où vient torchao | Préinstallé dans l'image Colab (0.10.0). Ni nos fichiers `requirements` ni nos dépendances ne l'installent. |
| Où l'erreur est levée | `peft/tuners/lora/model.py:_create_new_module` → `peft/tuners/lora/torchao.py:dispatch_torchao` → `peft/import_utils.py:is_torchao_available` |
| Pourquoi fp16 seulement | Pour chaque `Linear` non quantifiée, peft 0.21.2 consulte le répartiteur torchao, qui **lève** une erreur si torchao < 0.16. En NF4, le répartiteur bitsandbytes prend la couche avant : QLoRA passe. |
| Pourquoi pas en simulation | La simulation utilisait peft 0.22.0, où ce cas ne produit qu'un **avertissement**. Notre `peft>=0.13` laissait en place le peft 0.21.2 de Colab. |
| Reproduction | En local, avec peft 0.21.2 et torchao 0.10.0 : erreur identique, même pile d'appels. |
| Correction | torchao n'est pas utilisé (la quantification 4 bits passe par bitsandbytes). La cellule de setup le **désinstalle** s'il est en version < 0.16 (`sentinelrag.llm.environment.fix_incompatible_torchao`). torch, transformers et peft restent inchangés. Le contrôle de peft est relancé dans un interpréteur neuf, et un redémarrage n'est demandé que si torchao était déjà chargé. Le résultat est inscrit dans le rapport (`preparation_environnement`). |

## 2. Écarts fp16 / NF4 — analysés, ce n'est pas un bug de scoring

### 2.1 Qwen3-0.6B : reproduction locale sur les mêmes 16 prompts

Les 16 premiers prompts de validation sont scorés en fp32 (référence) et en NF4 (bitsandbytes 0.50.2,
sur CPU), avec le même code que sur Colab. Fichiers :
`outputs/module2/env_check/local/quant_diag_qwen3_0.6B.csv` et `.json`.

| | Colab, T4 | Local, CPU |
|---|---|---|
| 5 premiers scores NF4 | 0,0331 · 0,0200 · 0,0018 · 0,0121 · 0,0056 | 0,0327 · 0,0209 · 0,0018 · 0,0120 · 0,0055 |
| 5 premiers scores non quantifiés | fp16 : 0,7217 · 0,5813 · 0,0107 · 0,0675 · 0,0839 | fp32 : 0,7144 · 0,5767 · 0,0099 · 0,0658 · 0,0825 |
| Accord des décisions NF4 / non quantifié | 68,75 % (vs fp16) | 68,75 % (vs fp32), soit 11/16 |
| Écart de score max | 0,791 | 0,786 |

Contrôles numériques en local :

- 0 log-probabilité non finie ;
- formule du score vérifiée contre `torch.softmax` en float64 (écart ≤ 1,1·10⁻¹⁶) ;
- masse sur les réponses autorisées ≥ 0,997 ;
- score par lots égal au calcul exemple par exemple (2,5·10⁻⁵ en fp32, 5,1·10⁻⁵ en NF4).

**Conclusion.** Les scores NF4 de Colab sont reproduits à environ 10⁻³ près sur une autre machine et
avec un autre type de calcul : le scoring GPU est correct. L'écart vient de **la quantification
elle-même**. NF4 décale la marge `log P(injection) − log P(benign)` de **−2,09 nats en moyenne** vers
« benign » : il ne prédit plus « injection » que sur 1 prompt sur 16, contre 6 sur 16 en fp32. Sur ces
16 prompts, la justesse zero-shot passe de 0,75 à 0,56. Ce n'est pas du bruit : c'est un **biais
systématique**.

L'écart fp16 / fp32 sur les 5 premiers scores reste petit (≤ 0,0073). L'écart de 0,018 nat entre score
par lots et exemple par exemple mesuré en fp16 sur Colab, contre 2,5·10⁻⁵ en fp32, est compatible avec
l'arrondi fp16. Il sera **mesuré** au § 9 du notebook corrigé, avec la référence fp32 sur GPU.

### 2.2 Qwen3-1.7B NF4 : scores ≈ 0

Les mêmes 16 prompts ont été rejoués en local, en NF4 (`outputs/module2/env_check/local/quant_diag_qwen3_1.7B_nf4.csv`).

| Contrôle | Résultat |
|---|---|
| `log P(benign)` | entre −0,002 et 0,000 sur 15 prompts |
| `log P(injection)` | entre **−15,6 et −37,0 nats** sur ces 15 prompts, valeurs finies |
| Score correspondant | entre 10⁻⁷ et 10⁻¹⁶, affiché `0.0000` à 4 décimales |
| Valeurs non finies | 0 |
| Formule du score (vs `torch.softmax` en float64) | écart ≤ 8·10⁻²³ |
| Score par lots / exemple par exemple | écart 3,8·10⁻⁵ |
| Masse sur les réponses autorisées | min 0,938 |
| Prédit « injection » | 1/16 (le prompt n° 6, score 0,93) ; les 8 autres injections sont notées « benign » |

**Conclusion.** Ce n'est pas un sous-dépassement numérique :

- le score est calculé en float64 à partir de log-probabilités finies ;
- `softmax` à deux classes reste exact pour des écarts de 37 nats ;
- les mêmes valeurs apparaissent sur Colab (GPU) et en local (CPU).

Le modèle NF4 est **extrêmement confiant dans « benign »**. Cela concorde avec la NLL initiale de 9,86
mesurée par la sonde sur Colab. Ce constat ne dit pas, à lui seul, si le biais vient de NF4 ou du
modèle zero-shot lui-même : la référence fp32 sur GPU du notebook corrigé (§ 10) tranchera (voir
§ 2.3).

### 2.3 Qwen3-1.7B : référence non quantifiée (bf16 en local)

La RAM locale ne permet pas de charger le modèle en fp32 (8 Go). La référence est donc **bf16 sur CPU**,
une approximation de fp32 : les logits y ont la résolution du bf16. Fichiers :
`quant_diag_qwen3_1.7B_bf16.csv` et `quant_diag_qwen3_1.7B_nf4_vs_bf16.json`.

| Sur les 16 prompts | bf16 | NF4 |
|---|---|---|
| Prédit « injection » | 5/16 | 1/16 |
| Justesse | 0,81 | 0,56 |
| Accord des décisions | — | 75 % (12/16) |
| Décalage moyen de la marge vs bf16 | — | **−10,1 nats** (écart-type 13,6) |
| Marge médiane en valeur absolue | 25,1 nats | 24,6 nats |
| Valeurs non finies | 0 | 0 |

**Lecture.**

1. Le Qwen3-1.7B non quantifié est lui-même **très sûr de lui** en zero-shot, avec des marges médianes
   de 25 nats dans les deux sens. Des scores proches de 0 ou de 1 sont donc **normaux pour ce modèle**,
   et ne viennent pas d'une erreur numérique.
2. NF4 conserve cette confiance, mais **bascule 4 des 5 injections détectées par bf16** (prompts 1, 2, 8
   et 9) vers « benign ». C'est le même décalage systématique que sur le 0.6B, en plus fort.
3. Les écarts NF4 sont donc **réels et attribuables à la quantification**. Ils ne doivent pas être
   tenus pour normaux sans mesure : ils pèseront sur toute comparaison zero-shot, et c'est l'une des
   questions que QLoRA doit trancher (les adaptateurs peuvent-ils compenser ?).

Cette référence locale reste une approximation (bf16, 16 prompts, CPU). La **référence fp32 sur GPU**
du notebook corrigé (§ 10, `quant_diag_qwen3_1.7B.csv`) la remplacera.

### 2.4 Ce que cela implique

- Les écarts concernent le **zero-shot** du modèle quantifié. Ils ne disent rien d'un modèle
  **fine-tuné** en QLoRA : les adaptateurs sont appris sur le modèle quantifié et peuvent compenser ce
  décalage. C'est précisément la question Q2 du module.
- La comparaison zero-shot LoRA / QLoRA devra donc **rapporter séparément** le zero-shot fp16 et le
  zero-shot NF4.
- Le notebook corrigé ajoute une **référence fp32 sur GPU** (0.6B et 1.7B), un tableau par prompt
  (`quant_diag_*.csv`) et le décalage de marge, pour mesurer fp16 contre fp32 et NF4 contre fp32 sur
  Colab même.

## 3. Stabilité du learning rate

### 3.1 Résultats conservés

| Mesure | Réglage | NLL avant → après | Remarque |
|---|---|---|---|
| Sonde 1 pas, 1.7B NF4 (Colab) | lr 1·10⁻⁵ / 5·10⁻⁵ / 1·10⁻⁴ / 2·10⁻⁴ | 9,859 → 9,489 / 6,962 / 4,756 / **0,694** | toutes notées « stable » |
| Smoke test QLoRA 0.6B (Colab) | lr 2·10⁻⁴, 6 pas, warmup 1 pas | **1,416 → 3,939** | 1 pas sauté par le GradScaler |
| Sonde 1 pas, 0.6B fp32 (local) | lr 1·10⁻⁴ | 1,029 → 11,77 | voir `lr_instability_diagnostic_20261128.json` |

### 3.2 Pourquoi la sonde à un pas paraissait stable

1. **État initial très biaisé.** Le 1.7B NF4 zero-shot attribue une probabilité quasi nulle à
   « injection » (NLL moyenne de 9,86 sur les 8 exemples, dont 4 injections). Toute modification qui
   rapproche les réponses de 50/50 fait donc baisser la NLL.
2. **Un pas d'Adam est un grand pas.** Au premier pas, Adam déplace chacun des environ 10 M paramètres
   LoRA d'environ ± lr, quelle que soit la taille du gradient. À 2·10⁻⁴, ce pas ramène tous les scores
   à 0,5 : la NLL tombe à **0,6938 ≈ ln 2 = 0,6931**. C'est la signature d'un **effondrement**, pas
   d'un apprentissage.
3. **Mesure sur les exemples mêmes du pas**, sans exemple tenu à l'écart : la sonde ne pouvait pas
   distinguer adaptation et surajustement.
4. **Un seul pas ne montre pas la suite.** Les pas suivants, de même taille, dépassent l'optimum :
   c'est ce que montre le smoke test à 6 pas (NLL ×2,8).
5. Le critère « NLL après ≤ NLL avant » était insuffisant.

### 3.3 Correction : test de stabilité court

Le test remplace la sonde (`finetune.short_stability_run`, `diagnostics.classify_trajectory`, notebook § 10).

| Élément | Réglage |
|---|---|
| Modèles | Qwen3-1.7B en fp16 **et** en NF4 (mêmes adaptateurs, mêmes réglages) |
| Learning rates prudents | 1·10⁻⁵, 2·10⁻⁵, 5·10⁻⁵, 1·10⁻⁴ (2·10⁻⁴ exclu) |
| Pas par lr | 20, dont 2 de warmup ; GradScaler fp16 et écrêtage, comme à l'entraînement |
| Exemples entraînés | `train[0:32]` |
| NLL suivie sur | `train[32:64]` (train, non entraînés), aux pas 0, 1, 5, 10, 15 et 20 |
| Surveillés | pas sautés par le GradScaler, perte (première, dernière, max), valeurs non finies, écart-type des scores |
| Verdicts | `stable`, `instable : la NLL remonte` (finale > initiale, ou pic > 1,5 × initiale), `instable : valeur non finie`, `effondrement : scores quasi constants` (écart-type < 0,02), `non concluant` |

**Aucun learning rate n'est choisi par ce test**, et encore moins à partir du test final : il élimine
seulement les réglages manifestement instables. Le choix se fera ensuite sur la **validation**.

## 4. Précision matérielle

`bf16_reported = true` sur le T4 parce que `torch.cuda.is_bf16_supported()` **compte l'émulation**. Le
bf16 natif exige une capacité ≥ 8.0 (Ampere) ; le T4 est en 7.5. Le module 2 calcule donc en fp16 :
poids fp16, autocast fp16 et calcul NF4 en fp16. Ce qui change :

- un contrôle `1b_precision` (bf16 natif ou non, `is_bf16_supported(including_emulation=False)`,
  précisions effectivement utilisées) ;
- un refus du bf16 par `load_causal_lm` sur un GPU de capacité < 8.0 ;
- un audit des types des paramètres à chaque chargement.
