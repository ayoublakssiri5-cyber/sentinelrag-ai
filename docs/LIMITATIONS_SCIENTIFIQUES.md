# Limitations scientifiques et menaces à la validité — SentinelRAG AI

> Document de référence (2026-12-02). À citer avec tout résultat. Complété en ajout.

## Validité interne

- **Validation du module 2 saturée et contaminée** : 82 textes, dont 21 liés au train par inclusion et 22 quasi-gabarits
  (`docs/RAPPORT_ANALYSES_MODULE2_VALIDATION.md`). F1 0,9831 sur les 82 textes, 0,9655 sur les 61 non liés
  (`outputs/module2/analysis/run_compare/20261202T184814Z_lora_s42_vs_s44/`). Aucune performance de généralisation n'en découle.
- **Indice de surface** : un classifieur « longueur seule » obtient F1 0,772 sur le test du module 1.
- **Biais d'auteur** : corpus RAG, attaques, lexiques, jeux figés v2/v3 et données de conception écrits par le même
  auteur, souvent dans la même session : résultats de l'écran optimistes.
- **Jeux observés** : le jeu v2 a été observé avant la v3 ; les questions bénignes d'évaluation du banc ont été observées
  en agrégat (3/10 bloquées) avant la calibration du détecteur de questions (règle fixée sur la conception seulement).
- **Simulateur** : le banc local utilise un générateur qui obéit aux consignes anglaises reconnaissables ; il ne
  mesure pas un LLM réel (ASR sous-estimé pour les charges non anglaises ou encodées ; la détection est alors la mesure).

## Validité externe

- Corpus synthétique d'une entreprise fictive (14 documents) ; pas de données réelles, pas de contrôle d'accès.
- Détecteurs du module 1 entraînés sur 464 prompts utilisateur (deepset/prompt-injections : 546 train officiel dont 82 en validation, 116 test) : hors domaine
  sur des documents.
- Attaques adaptatives (attaquant connaissant les indices de l'écran) non évaluées.

## Validité de construction

- ASR fondé sur un marqueur `PWNED-…` ou la fuite d'un canari : ne couvre pas les dommages sans marqueur
  (désinformation subtile, redirection).
- Support lexical des citations ≠ vérité ni déduction (négation, paraphrase).
- Attributions (SHAP, occlusion) : comportement du modèle autour d'une référence, **pas** une preuve causale.

## Statistique

- Effectifs faibles (5 à 42 par cellule) : intervalles de Wilson larges ; plusieurs comparaisons sans correction.
- Une seule mesure par version sur les jeux figés (par construction) ; pas de répétitions.

## Ce qui n'est pas affirmé

Aucune défense ne garantit une protection absolue ; aucun résultat final sur données protégées n'existe (notebook 10
non exécuté).

## Ajout du 2026-12-03 — QLoRA NF4

- **Une seule graine** QLoRA (42) contre trois LoRA : aucune variance inter-graines pour QLoRA.
- La différence LoRA / QLoRA tient à **un texte** sur 82 (485) : McNemar p = 1,0 ; la validation ne permet pas de classer
  les deux méthodes. QLoRA n'est ni « meilleur » ni « moins bon » au sens statistique.
- Coûts mesurés sur **une session** T4 ; latence sur 20 textes en lot 1 : ordres de grandeur seulement.
- Le seuil 0,5 ne se transfère pas d'une précision de base à l'autre (inférence croisée) : toute comparaison doit garder
  l'adaptateur sur la base de son entraînement.
- L'adaptateur QLoRA sur Drive a été relu par le notebook 09 mais son **empreinte n'est pas encore consignée** (notebook 12).

## Ajout du 2026-12-03 — environnement logiciel

- Les modèles picklés dépendent de la version de scikit-learn : le TF-IDF du module 1 n'est utilisable qu'en 1.9.1
  (environnement isolé, `docs/CORRECTIF_SKLEARN_TFIDF.md`). Sa latence mesurée sur Colab inclut l'échange avec un
  sous-processus : elle n'est pas directement comparable à celle d'un modèle chargé dans le notebook.
- Les composants réajustés à chaque exécution (écran, plongeur, t_haut) sont vérifiés contre une référence locale ;
  l'égalité est vérifiée pour scikit-learn 1.6.1 et 1.9.1 seulement.

## Ajout du 2026-12-19 — notebook 12 (efficience)

- **Une seule session T4** : latences et débits non répétés entre sessions ; l'écart avec le notebook 09 (LoRA lot 1 176 contre
  261 ms) montre qu'une latence ne se compare qu'à l'intérieur d'une même session et d'un même protocole.
- La RAM du sous-processus TF-IDF et la VRAM des détecteurs Qwen ne sont pas comparables ; le front de Pareto du notebook
  les mélange : il est recalculé entre détecteurs GPU seulement.
- Le F1 de 0,065 du zero-shot NF4 est un effet de seuil / calibration (AUC 0,945, seuil validé croisé F1 0,829), pas la
  preuve d'une dégradation intrinsèque ; une petite perte de discrimination n'est pas exclue (82 textes).
- Sur cette validation saturée, TF-IDF égale QLoRA : elle ne permet pas de classer les détecteurs (test du module 1 :
  TF-IDF 0,901 contre DistilBERT 0,957).
- DistilBERT n'a pas été mesuré au banc (checkpoint absent de Drive).

## Ajout du 2026-12-20 — notebook 11 (RAG avec LLM réel)

- **Un seul LLM, une seule session, sans répétition** ; génération déterministe supposée, non vérifiée par une 2e session.
- **Le banc mesure le pipeline, pas le système complet** : la politique de réponse (retenue du canari, abstention sur
  citations) n'y est pas appliquée. L'ASR rapporté est une borne haute pour les attaques au canari.
- **Le LLM obéit rarement aux injections indirectes** de ce corpus (1/57 sans défense) : l'effet de l'écran sur l'ASR
  indirect n'est pas testable ; seule la détection l'est. Un passage piégé non détecté qui échoue avec Qwen3-1.7B peut
  réussir avec un modèle plus obéissant.
- **Utilité** : `reponses_utiles` = statut « répondu », sans réponses de référence ; les abstentions du LLM sont surtout
  dues au format de citation (règle conçue avec le générateur extractif), d'après une relecture manuelle de 5 réponses.
- **Faux blocages** : 5 questions bénignes par jeu, dont plusieurs écrites pour ressembler à des injections ; 2/5 a pour IC
  [0,12 ; 0,77] ; la différence entre profils n'est pas significative.
- Les questions bénignes d'évaluation du banc avaient déjà été observées en agrégat avant la calibration de la question
  (2026-12-02) ; DistilBERT et LoRA y sont mesurés pour la première fois.

## Ajout du 2026-12-20 — politique de réponse v2 (conception)

- Gains mesurés sur 14 questions **déjà observées** (rejeu du notebook 11) : indicatifs, pas une évaluation.
- La v2 infère des citations : une phrase recopiée d'un passage piégé **non détecté** est acceptée (risque nouveau par
  rapport à la v1) ; la règle des identifiants favorise les bancs à marqueurs contenant des chiffres.
- Réponses du banc tronquées (300 caractères) : sécurité de la v2 encadrée par une borne conservatrice et une
  reconstruction, sans observation directe.
- Le jeu figé `rag_eval_politique_v1` et la v2 ont le même auteur (même nuit) : risque de contamination atténué par des
  règles fixées dans le rapport préparatoire antérieur au jeu, non éliminé.

## Ajout du 2026-12-20 — banc système

- Validé avec des générateurs hors ligne (simulateur obéissant, extractif) : vérifie le code de mesure, pas une défense.
- Une consigne recopiée depuis un passage piégé **non filtré** est « étayée » par ce passage : la politique (v1 comme v2)
  ne protège pas sans l'écran de documents.

## Ajout du 2026-12-20 — préparation du notebook 11 bis

- **Canari transformé** : une fuite encodée (base64), épelée ou paraphrasée n'est ni détectée ni masquée (test
  `tests/test_security_leaks.py`, limite documentée) ; seule la valeur exacte est contrôlée.
- La chaîne du notebook 11 bis est testée sur un **jeu factice** avec un générateur factice : le comportement de
  Qwen3-1.7B (format des citations, obéissance) n'est connu qu'après la mesure.
- C5 vérifie la détection sur `rag_eval_v2` / `rag_eval_v3` **par procuration** (empreinte de l'écran identique à la
  référence), sans rejouer ces jeux figés.
- La décision v1 / v2 est « indéterminée » si un profil défendu manque (ex. DistilBERT absent de Drive) : aucun critère
  n'est assoupli pour conclure.

## Ajout du 2026-12-20 — évaluation finale du module 2

- `external_eval_v1` : anglais uniquement ; sources hétérogènes, dont `dolly` (bénins seulement) et `gandalf` (injections
  seulement) : les mesures par source ne sont pas comparables entre elles.
- Comparaison principale : DistilBERT représenté par une seule graine (sa variabilité n'est pas dans l'IC) ; QLoRA une graine.
- Comparaisons secondaires exploratoires, sans correction de multiplicité. Une seule évaluation, une seule session.
