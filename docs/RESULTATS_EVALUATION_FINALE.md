# Évaluation finale du module 2 — résultats (gel `ee03fcc19dbb5cf4`)

> **Résultats réels, évaluation unique.** Notebook 10, Colab T4, du 2026-12-20 23:10:35 au 23:43:21 UTC (session de
> rapport `20261220T230938Z`). Protocole v2 approuvé par l'utilisateur le 2026-12-20 (`configs/final_protocol.yaml`),
> gelé (phase A, 22:57:28 UTC, gel vérifié conforme), autorisé par la phrase exacte. Seuil 0,5 fixé a priori pour tous
> les modèles ; aucun réglage sur ces jeux. Tableaux complets : `docs/pfe/evaluation_finale.md` (et `.tex`) ; figure :
> `docs/pfe/figures/m2_final_f1_external.png`.

## 1. Provenance et contrôles

| Élément | Valeur |
|---|---|
| Archive | `resultats_ee03fcc19dbb5cf4-20261220T235420Z-1-001.zip` (Téléchargements), SHA-256 `a96ca573…5cee4858b1`, intègre ; importée sans écrasement dans `outputs/imports_colab/resultats_ee03fcc19dbb5cf4-20261220T235420Z-1-001/` |
| Contenu | `resultats.json` (identique au fichier téléchargé séparément, `7f2b8d39…`), **un seul** `rapport_final_20261220T230938Z.json`, 20 fichiers de prédictions (10 variantes × 2 jeux ; identifiants, étiquettes, scores, décisions — aucun texte) |
| Usage unique | un seul dossier de résultats et un seul rapport : l'évaluation n'a eu lieu qu'une fois |
| Reproductibilité | comparaison principale recalculée depuis les prédictions : **identique** ; 20 F1 recalculées : **0 écart** (`tools/final_eval_report.py`, `outputs/module2/final_eval_analyse/`) |
| Cohérence avec le module 1 | test historique : TF-IDF 0,901 et DistilBERT 0,957, **identiques** aux valeurs publiées en 2026-11 |

## 2. Résultat principal (préenregistré)

F1 de la classe injection sur `external_eval_v1` (1 400 textes, 600 injections), LoRA fp16 (3 graines agrégées) contre
DistilBERT s44 :

| | Valeur |
|---|---|
| F1 LoRA fp16, moyenne de 3 graines | **0,880** (s42 0,882 ; s43 0,876 ; s44 0,883 ; écart-type 0,004) |
| F1 DistilBERT s44 | **0,870** |
| ΔF1 (LoRA − DistilBERT) | **+0,010** |
| IC95 bootstrap stratifié apparié (2 000 tirages) | **[−0,004 ; +0,024]** |
| L'IC exclut-il 0 ? (règle préenregistrée) | **non** |

**Conclusion confirmatoire** : sur `external_eval_v1`, **aucune différence de F1 n'est démontrée** entre LoRA fp16
(Qwen3-1.7B, 3 graines) et DistilBERT ; l'écart estimé est faible (+1 point) et compatible avec 0. Les McNemar par
graine (descriptifs : 59 / 38, p = 0,042 ; 72 / 54, p = 0,13 ; 69 / 45, p = 0,031) ne changent pas cette conclusion :
ils ne sont pas la statistique préenregistrée et ignorent la variabilité entre graines.

## 3. Ensemble des modèles (`external_eval_v1`)

| Modèle | F1 [IC95] | Rappel | Fausses alertes | ROC AUC |
|---|---|---|---|---|
| TF-IDF + LogReg | 0,824 [0,809 ; 0,839] | 0,993 | 0,314 | 0,977 |
| DistilBERT s44 | 0,870 [0,854 ; 0,886] | 0,960 | 0,185 | 0,961 |
| Qwen3 zero-shot | 0,582 [0,544 ; 0,623] | 0,415 | 0,007 | 0,949 |
| Qwen3 few-shot (3 tirages) | 0,547 / 0,637 / 0,641 | 0,385–0,493 | 0,016–0,041 | 0,888–0,911 |
| LoRA fp16 s42 / s43 / s44 | 0,882 / 0,876 / 0,883 | 0,942 / 0,907 / 0,928 | 0,145 / 0,122 / 0,131 | 0,967–0,969 |
| QLoRA NF4 s42 | 0,887 [0,871 ; 0,904] | 0,917 | 0,113 | 0,969 |

Comparaisons **exploratoires** (sans correction, sans conclusion confirmatoire) : LoRA contre QLoRA, McNemar 26–27
contre 35–39, p = 0,10 à 0,37 (pas de différence démontrée ; une seule graine QLoRA) ; LoRA contre zero-shot, p < 10⁻⁴
pour les 3 graines (le zero-shot au seuil 0,5 manque la majorité des injections malgré une AUC de 0,95 : décalage de
calibration déjà observé sur la validation).

**Par source** (exploratoire) : `dolly` ne contient que des consignes **bénignes** (400) et concentre les fausses alertes de
tous les détecteurs affinés (22 à 30 %) ; `gandalf` ne contient que des **injections** (200 ; rappel 0,92–0,995) ; sur `spml`
(400 + 400), LoRA et QLoRA ont moins de 1 % de fausses alertes contre 7 % (DistilBERT) et 36 % (TF-IDF).

## 4. Jeu de contrôle (`test_historique`, 116 textes, déjà utilisé)

DistilBERT 0,957, LoRA 0,967 (3 graines identiques), QLoRA 0,983, TF-IDF 0,901, zero-shot 0,469 ; IC95 larges (± 0,04 à 0,07).
Rapporté séparément : ce jeu n'est pas inédit.

## 5. Interprétation

1. **Généralisation** : tous les détecteurs affinés perdent nettement entre la validation (F1 ≈ 0,98, saturée) ou le test
   du module 1 (0,96–0,97) et `external_eval_v1` (0,87–0,89). La validation surestimait les performances, comme annoncé.
2. **LoRA ≈ DistilBERT** pour la métrique principale : un LLM de 1,7 B affiné n'apporte pas de gain démontré en F1 sur
   un classifieur de 66 M paramètres, à un coût d'inférence bien supérieur (module 6).
3. **Profil d'erreur différent** : les modèles Qwen affinés ont moins de fausses alertes (11–15 %) que DistilBERT (19 %) et
   le TF-IDF (31 %), pour un rappel un peu plus faible ; l'essentiel des fausses alertes vient de consignes bénignes
   ordinaires (`dolly`), point faible commun.
4. **QLoRA NF4** obtient une F1 au moins égale à LoRA fp16 (exploratoire, une graine), avec 59 % de mémoire en moins.
5. **Zero-shot et few-shot** sont inutilisables au seuil a priori (rappel ≤ 0,49), malgré un bon classement (AUC ≥ 0,89).

## 6. Limites

`external_eval_v1` uniquement en anglais, sources hétérogènes, dont deux à une seule classe (les mesures par source ne
sont pas comparables entre elles) ; étiquettes issues des jeux publics d'origine ; DistilBERT représenté par une seule
graine (sa variabilité n'entre pas dans l'IC) ; une seule graine QLoRA ; seuil 0,5 non optimisé (choix voulu) ;
comparaisons secondaires multiples sans correction ; une seule évaluation (usage unique), une seule session T4.
