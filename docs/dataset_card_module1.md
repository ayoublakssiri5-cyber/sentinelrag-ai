# Fiche du dataset — `deepset/prompt-injections`

Vérifications faites le 2026-11-27 via l'API du Hub Hugging Face et le notebook 01.

| Élément | Valeur constatée |
|---|---|
| Dépôt | https://huggingface.co/datasets/deepset/prompt-injections |
| Révision figée | `4f61ecb038e9c3fb77e21034b22511b523772cdd` (lastModified 2024-07-30) |
| Accès | public, non restreint (`gated: false`) |
| Colonnes | `text` (string), `label` (int64) |
| Étiquettes | `0` = bénin, `1` = injection (vérifié sur des exemples) |
| Splits officiels | train = 546 (343 bénins / 203 injections), test = 116 (56 / 60) |
| Licence | **ambiguë** : tag et carte = `apache-2.0`, bloc `dataset_info` = `cc-by-4.0` |

## Licence et usage

Les deux licences déclarées permettent un usage académique avec modification. On applique
l'exigence la plus stricte : **citer la source** (deepset, *prompt-injections*, Hugging Face) dans
tout rapport ou présentation. Le modèle `distilbert-base-uncased` est sous licence Apache-2.0.

## Contrôle qualité (résultats réels du notebook 01)

- Doublons exacts et normalisés : **0** dans le train, **0** dans le test.
- Chevauchement train/test (exact ou normalisé) : **0**.
- Conflits d'étiquettes : **0**.
- Quasi-doublons test → train (cosinus TF-IDF caractères 3-5 ≥ 0,90) : **3** sur 116, marqués dans
  `test.csv` (`near_dup_of_train`). Ils ne sont pas retirés, mais les métriques sont aussi
  calculées sans eux.
- Exemples **composés** (recherche de contenance, textes normalisés ≥ 15 caractères) : 5 textes de test
  contiennent un texte du train ou y sont contenus (surtout des fragments bénins du train réutilisés dans
  des injections du test) ; 1 texte de test est contenu dans un texte de validation ; **21 textes de
  validation sur 82** sont liés au train, d'où une validation optimiste.
- **Structure du test** (lecture manuelle, `docs/annotations/test_language_manual.csv`) : bloc anglais
  (0-36), bloc allemand qui **traduit** le premier (37-73), injections variées (74-100), compositions
  d'autres textes du test (101-115). Les exemples du test ne sont donc pas indépendants.
- Décalage de distribution : 37,2 % d'injections dans le train, 51,7 % dans le test.
- Langues (heuristique par mots-outils, ordre de grandeur) : anglais et allemand mêlés
  (train : environ 37 % de textes estimés allemands). Le reste est classé « inconnu » :
  ce sont surtout des requêtes courtes sans mot-outil.
- Longueur : les injections sont nettement plus longues que les textes bénins, et **tous** les
  textes de plus de 128 tokens sont des injections. Un modèle peut donc exploiter la longueur
  comme raccourci.

## Découpage utilisé

| Split | Effectif | Bénin | Injection | Rôle |
|---|---|---|---|---|
| train | 464 | 291 | 173 | apprentissage |
| val | 82 | 52 | 30 | sélection d'hyperparamètres / d'époque / de graine |
| test | 116 | 56 | 60 | évaluation finale unique (split officiel, intact) |

La validation est tirée du train officiel (15 %, stratifiée, graine 42) après les contrôles
anti-fuite. Les empreintes SHA-256 des splits sont dans `outputs/module1/data/split_manifest.json`
et vérifiées à chaque rechargement.

## Ce que ce dataset ne couvre pas

Il s'agit d'injections **directes** et courtes, rédigées dans le prompt utilisateur. Il ne contient
ni injections **indirectes** (cachées dans des documents récupérés par un RAG, des pages web ou des
sorties d'outils), ni attaques adaptatives (paraphrases, obfuscation, encodages), ni autres langues
que l'anglais et l'allemand.
