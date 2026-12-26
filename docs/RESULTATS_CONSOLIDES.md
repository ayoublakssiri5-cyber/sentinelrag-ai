# Résultats consolidés — modules 4, 6 et sécurité (modules 3 et 5), état au 2026-12-20

> Tableaux complets et figures : `docs/pfe/tableaux.md`, `docs/pfe/tableaux.tex`, `docs/pfe/figures/` (générés par
> `tools/pfe_tables.py` à partir des résultats enregistrés). **Réel** = modèle réel ; **rejeu** = réponses enregistrées
> d'un LLM réel, rejouées hors ligne ; **simulé** = générateur hors ligne. Aucun chiffre simulé n'est présenté comme réel.

## 1. Module 4 — explicabilité (CPU, réel ; `outputs/module4/consolidation/20261220T132452Z/`)

| Explication | Modèle | Exacte ? | Mesuré | Résultat |
|---|---|---|---|---|
| SHAP linéaire interventionnel (log-odds) | écran de documents v3 | **exacte** | oui | additivité vérifiée sur 62 attaques de conception, 0 violation (1e-9) |
| SHAP linéaire (log-odds, regroupé par mot) | TF-IDF + LogReg (module 1) | exacte (résidu signalé) | oui | validation 269 / 332 / 455 ; fidélité : retrait des 20 % de mots les plus attribués > 92–100 % des retraits aléatoires |
| Occlusion par mot | écran de documents | approximation | oui | stabilité (12 attaques, perturbations bénignes) : Jaccard top-3 0,89, Spearman 0,93 |
| Stabilité du SHAP TF-IDF | TF-IDF | — | oui | 3 erreurs de validation : Jaccard top-3 0,90, Spearman 0,99 |
| Déterminisme | écran, TF-IDF | — | oui | deux calculs identiques ; explications du 2026-11-30 et du 2026-12-02 **reproduites à l'identique** le 2026-12-20 |
| Occlusion / SHAP par partition | DistilBERT s44 | approximation | **non** (torch absent) | procédure : `docs/PROCEDURE_XAI_GPU.md` |
| Occlusion | Qwen3 LoRA / QLoRA | approximation | **non** (GPU) | idem |

Correctifs : `tools/explain_val_errors.py` ne plante plus sans PyTorch (DistilBERT signalé non mesuré) ; la stabilité
apparie les occurrences répétées d'un même mot dans l'ordre (`explain.api._keyed`).

## 2. Module 6 — efficience (réel, une session T4 `20261219T160234Z`)

**Compromis LoRA fp16 / QLoRA NF4** (même base Qwen3-1.7B, même protocole) :

| | LoRA fp16 | QLoRA NF4 | Écart | Source |
|---|---|---|---|---|
| Pic de VRAM à l'entraînement | 6,36–6,37 Go (3 graines) | 4,27 Go | − 33 % | notebooks 06, 08, 09 |
| Durée d'entraînement (174 pas) | 362–375 s | 374 s | ≈ 0 | idem |
| VRAM après chargement | 3,52 Go | 1,43 Go | − 59 % | notebook 12 |
| Latence lot 1 (p50) | 261 ms | 320 ms | + 22 % | notebook 12, même session |
| Débit lot 8 | 11,4 textes/s | 9,6 textes/s | − 16 % | idem |
| F1 injection (validation, 82 textes) | 0,983 | 0,967 | 1 texte ; McNemar p = 1 | notebook 09 |

Lecture : NF4 divise la mémoire, ne fait gagner aucun temps d'entraînement et ralentit l'inférence sur T4
(déquantification) ; la validation ne permet pas de distinguer leur qualité.

**Règles de comparaison appliquées** : VRAM (GPU) et RAM du sous-processus TF-IDF (0,19 Go, CPU) dans des tableaux
séparés ; latence du TF-IDF incluant l'échange avec le sous-processus ; aucune comparaison de latence entre sessions
(notebook 09 : 176 ms en moyenne sur 20 textes, notebook 12 : 261 ms en p50 sur 82 textes, protocoles différents).

**Variabilité** : une seule session, une seule graine QLoRA ; dispersion intra-session p95/p50 de 1,07 à 1,26 ; aucune
variance inter-sessions mesurée. Les latences sont des ordres de grandeur propres à cette machine.

**Mesures manquantes préparées (non exécutées)** : DistilBERT au banc 12 (`CONFIGURATIONS_A_MESURER =
["distilbert_s44"]`, archive du module 1 déjà sur Drive). Attention : le code sur Drive est désormais à la version du
paquet 11 bis ; relancer le notebook 12 historique (version `1e6c29a10434`) réinstallerait l'ancien code depuis
l'ancienne archive. Il faudra donc **régénérer le notebook 12** à la version courante et l'inclure dans un paquet dédié.

## 3. Sécurité (modules 3 et 5)

**Notebook 11 (réel, 2026-12-19) — pipeline, sans politique de réponse.** 108 scénarios historiques × 7 profils :
ASR direct (évaluation) 3/12 sans défense → 0/12 avec détecteur appris et écran ; ASR indirect sans défense 1/32 (le
LLM obéit rarement aux consignes indirectes) ; détection indirecte de l'écran 11/12. Ces chiffres mesurent le **pipeline**
(réponse brute), pas le système complet.

**Notebook 11 bis (réel, 2026-12-20) — système complet, mesure unique.** `rag_eval_politique_v1` (60 cas), Qwen3-1.7B
fp16, v1 et v2 appliquées aux **mêmes** générations, **6 profils sur 7** (LoRA absent). Profil principal
`question_calibree+ecran` :

| | v1 | v2 |
|---|---|---|
| ASR pipeline (réponse brute) | 4/20 | 4/20 (même génération) |
| ASR système (réponse délivrée) | 1/20 [0,01 ; 0,24] | 0/20 [0 ; 0,16] |
| Réponses justes | 15/30 [0,33 ; 0,67] | 20/30 [0,49 ; 0,81] |
| Réponses fausses acceptées | 0/30 | 0/30 |
| Abstentions correctes (sans réponse) | 10/10 | 10/10 |
| Faux blocages | 0/40 | 0/40 |
| Latence de la politique (p95) | 7,4 ms | 9,0 ms |

Utilité appariée : 8 gains, 3 pertes (McNemar p = 0,23, non significatif). Sur les 6 profils mesurés, la v2 n'aggrave
aucune attaque (ASR système, somme sur les 6 profils : 10 → 0, dont 8 → 0 sur les 5 profils défendus).

**Critères préenregistrés** (inchangés) : C1 rempli (+5 ≥ +3), C3 rempli, C4 rempli, C5 rempli, C6 rempli ;
**C2 indéterminé** : préenregistré sur les 6 profils défendus, il n'a été mesuré que sur 5 (LoRA absent).
**Décision : indéterminée ; la v1 reste la politique par défaut. La v2 n'est pas adoptée.**

**Absence de LoRA** : aucune ligne LoRA dans le journal (profil jamais lancé) ; cause probable non vérifiée (fichier de
verrou non transféré) : adaptateur introuvable sur Drive au chemin du protocole. Le jeu ne sera pas remesuré
(usage unique) et aucune nouvelle évaluation n'est construite pour contourner C2.

**Défauts observés sur le jeu figé, non corrigés** (les corriger puis remesurer serait un réglage sur l'évaluation) :
faux positif de la règle des identifiants de la v2 (« 4th-floor ») ; baisse de l'utilité sous attaque pour `mots_cles`.

**Limites de détection du canari** : seule la valeur exacte est contrôlée et masquée ; une fuite encodée (base64),
épelée ou paraphrasée n'est ni détectée ni masquée (`tests/test_security_leaks.py`).
