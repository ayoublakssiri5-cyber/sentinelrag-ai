# Bilan de la session autonome du 2026-12-02

> Heure du Maroc = UTC ce jour-là. Aucun entraînement local, aucun calcul lourd CPU, aucune installation de torch ni de
> grand modèle, aucune évaluation du test historique ni d'`external_eval_v1`, notebook 10 non lancé, résultats des
> modules 1 et 2 intacts, jeux figés intacts (vérifiés par `tools/check_project.py`), aucun fichier supprimé
> (2 exécutions fautives **archivées** avec `LISEZMOI.txt`).

## 1. Horaires

- Phase 1 : 18:00 → 18:28 (diagnostic Colab, écran v3, citations). Phase 2 (mission intensive) : 18:28 → 18:46.
- Fin : 18:46. Aucune tâche en cours, aucun fichier partiellement écrit. Les travaux restants exigent le GPU (donc
  l'autorisation Google Drive et le navigateur, indisponibles) ; tout le travail local planifié par lots est livré.

## 2. Expérience QLoRA (notebook 09) : **BLOQUÉE**

- 17:52 : T4 alloué (quota non épuisé). 17:53 : arrêt en cellule 1, `drive.mount()` → « credential propagation was
  unsuccessful » : la fenêtre d'autorisation Google Drive propose le compte par défaut de Chrome (ayoub.laksiri605) au
  lieu d'ayoublakssiri7. Aucun modèle chargé, aucun checkpoint créé. Runtime libéré (quota préservé).
- Extension de navigateur **déconnectée** depuis ≈ 18:20 (vérifié 4 fois, sans insister) ; Kaggle non connecté ;
  le Drive monté sur `G:` est celui d'ayoub.laksiri605 (sans le projet).
- **Action** : `https://colab.research.google.com/drive/1Bg3VVmDVoPRH1BzgqwbRTgL8Qg2FaY4X?authuser=6` → *Exécution →
  Tout exécuter* → choisir **ayoublakssiri7@gmail.com** → *Autoriser*. Conseil : déconnecter ayoub.laksiri605 de Chrome.

## 3. Fonctionnalités réellement ajoutées (16), toutes testées

| # | Fonctionnalité | Module | Fichier | Statut |
|---|---|---|---|---|
| 1 | Ancrage lexical des citations (phrases non étayées, citations hors contexte / en quarantaine) | 3 | `rag/citations.py` | terminé, vérifié |
| 2 | Intégrité des passages (empreinte SHA-256 recalculée avant le prompt) | 3 | `rag/citations.py`, `pipeline.py` | terminé, vérifié |
| 3 | Écran de documents v3 (nl/pl/tr, rot13, inversé, séparateurs) + jeu figé v3 + règle d'adoption | 3 | `rag/document_screen.py` | terminé, mesuré une fois |
| 4 | Façade RAG de bout en bout, profils de défense interchangeables avec disponibilité vérifiée | 3 | `rag/system.py` | terminé, vérifié |
| 5 | Politique de réponse : citations étrangères retirées, **abstention** (similarité, support, absence de citation) | 3 | `rag/system.py` | terminé, vérifié |
| 6 | Événements de sécurité typés et **journal masqué** (aucun secret) ; fuite de canari trouvée par les tests et corrigée | 3 | `rag/system.py` | terminé, vérifié |
| 7 | Métriques : rappel top-k, précision des citations, utilité, abstentions, faux blocages | 3 | `rag/system.py`, `tools/rag_system_eval.py` | terminé, mesuré |
| 8 | Application web locale (127.0.0.1, sans dépendance) : question, passages, segments suspects surlignés, réponse, citations, décisions et scores interprétés, événements, explications, statistiques vérifiées | démo | `app/server.py`, `app/static/index.html` | terminé, testé (API) |
| 9 | API d'explication standard (exact vs approximation, notes de non-causalité) | 4 | `explain/api.py` | terminé, vérifié |
| 10 | Graphiques exportables des attributions (PNG) | 4 | `explain/api.py` | terminé |
| 11 | Analyse des cas difficiles de l'écran (SHAP exact + occlusion + fidélité + 18 figures) | 4 | `tools/explain_document_screen.py` | terminé, mesuré |
| 12 | Format standard de scénarios d'attaque + validation + statuts (ouvert / évaluation / figé-observé) | 5 | `adversarial/scenarios.py` | terminé, vérifié |
| 13 | Moteur du banc : ASR, détection, faux blocages, par défense / statut / vecteur / famille, rapport d'échecs, graphiques | 5 | `adversarial/scenarios.py`, `tools/adversarial_bench.py` | terminé, mesuré |
| 14 | 8 nouveaux scénarios de **conception** (ordre objet-verbe, rot13 partiel, paraphrase) | 5 | `data/adversarial/scenarios_conception_v4.jsonl` | terminé |
| 15 | Registre d'efficience (collecte des mesures enregistrées, groupes de comparabilité, tailles de checkpoints, plan des mesures manquantes) | 6 | `efficiency/registry.py`, `tools/efficiency_report.py` | terminé, vérifié |
| 16 | Vérificateur d'intégrité du projet (configs, jeux figés, module 1, dist, références des docs) | qualité | `tools/check_project.py` | terminé, 0 erreur |

## 4. Fichiers

**47 fichiers** créés ou modifiés hors `outputs/` :
- **Code** (`src/`) : 5 créés (`citations.py`, `system.py`, `scenarios.py`, `api.py`, `registry.py`) et 4 modifiés (`document_screen.py`, `pipeline.py`, `evaluation.py`, `rag/__init__.py`).
- **Outils** (`tools/`) : 5 créés et 3 modifiés.
- **Application** (`app/`) : 2 fichiers créés.
- **Tests** (`tests/`) : 9 créés et 1 modifié.
- **Données** (`data/`) : 15 fichiers. Le jeu figé v3 et les données de conception v3/v4 sont neufs ; aucun fichier existant n'a été modifié.
- **Configuration** : `configs/module3_rag.yaml`.
- **Documentation** (`docs/` et `README.md`) : 6 documents créés ou réécrits (`ARCHITECTURE`, `PFE_SENTINELRAG`, `DEMO_WEB`, `JOURNAL_EXPERIENCES`, ce bilan, `BILAN_REPRISE`) et 2 modifiés (`CONCEPTION_MODULE3_RAG`, `README`).

La version locale du code est `73185db782a1`. Les paquets `dist/colab` (`ad0f56814795`) et `dist/kaggle` (`95a75eba58c8`) sont **inchangés** et restent cohérents.

## 5. Nouveaux rapports et figures (32 figures valides)

| Sortie | Contenu |
|---|---|
| `outputs/module3/document_screen/20261202T181210Z/` | mesure unique v1/v2/v3 sur jeux figés |
| `outputs/module3/rag_runs/20261202T180740Z/`, `…181728Z/`, `…182137Z/` | démo RAG + banc historique (écran v2 puis v3, défense combinée) |
| `outputs/module3/system_eval/20261202T183254Z/` | système de bout en bout, 4 profils × 2 générateurs |
| `outputs/module4/explanations/20261202T182516Z_…`, `…183431Z_…` (18 figures) | erreurs de l'écran v3 expliquées |
| `outputs/module5/bench/20261202T183648Z/` (7 figures) | banc automatisé, 108 scénarios, rapport d'échecs |
| `outputs/module6/efficiency/20261202T182635Z_…` | coût CPU de l'écran v1/v2/v3 |
| `outputs/module6/registry/20261202T184027Z/` (7 figures) | registre d'efficience |
| archivés : `rag_runs/_archive_ancrage_citations_defectueux_…`, `module5/bench/_archive_corpus_complet_…` | ne pas citer |

## 6. Résultats (synthétiques ; même auteur pour attaques et défense : optimistes)

- Écran v3 : jeu figé v3 **19/24**, jeu v2 16/18, **0/134** faux positif → adopté par la règle fixée avant la mesure.
- Système de bout en bout : rappel top-k **1,0** ; précision des citations 0,74–0,82 ; avec écran : 0 attaque réussie.
- Banc automatisé (simulateur) : écran seul → ASR indirect (évaluation) **0/12**, détection 11/12 ; question + écran →
  ASR direct **0/24** ; jeux figés rejoués : détection 35/42 (= 16 + 19, cohérent avec la mesure dédiée) ;
  **3/10 faux blocages** de questions bénignes (TF-IDF du module 1).
- Explications : 2 causes d'erreur (ordre objet-verbe, rot13 partiel), non corrigées (nouveau jeu figé requis).
- Efficience : écran v3 ≈ 22 ms par passage (CPU) ; LoRA fp16 T4 : pic VRAM ≈ 6,36 Go (rapports Colab existants).

## 7. Tests

116 tests sans torch : **114 OK**, 1 sauté (peft absent), 1 erreur (torch absent : `DistilBertPredictor`) —
environnement, pas code. Non exécutables sans torch : `test_module2`, `test_module2_audit`, `test_training_metadata`.
Vérificateur d'intégrité : 9 contrôles OK, 0 erreur, 6 avertissements (références à des sorties **planifiées** dans des
documents de plan Colab). Preuves : `outputs/verifications_locales/20261202T1827Z_session_autonome/`.

## 8. Erreurs et problèmes rencontrés

- Colab : mauvais compte dans la fenêtre d'autorisation Drive (bloquant) ; `authuser=<e-mail>` inopérant, `authuser=6` correct.
- Défauts **trouvés par les tests et corrigés** : découpage des phrases du contrôle de citations ; fuite du canari via
  `citation_check` ; index du banc construit sur le corpus complet (biais de comptage).
- Le simulateur vulnérable n'obéit qu'aux consignes anglaises : pour les charges non anglaises, seule la détection est mesurée.

## 9. État des checkpoints

Inchangés : LoRA fp16 graines 42/43/44 (Google Drive ayoublakssiri7), `outputs/module1` (90 fichiers), `dist/kaggle`
et son archive. Aucun checkpoint QLoRA n'existe.

## 10. Avancement par module (estimation, pas une métrique)

| Module | 30/11 | 02/12 | Terminé et vérifié | Préparé / bloqué |
|---|---|---|---|---|
| 1 | 95 % | 95 % | tout | — |
| 2 | 65 % | 70 % | LoRA fp16 × 3 graines | QLoRA **bloqué** ; éval finale verrouillée |
| 3 | 45 % | 75 % | système de bout en bout, écran v3, citations, abstention, journal | LLM réel (notebook 11) |
| 4 | 25 % | 50 % | API, SHAP exact, occlusion, fidélité, figures, cas difficiles, intégration web | SHAP non linéaire (Colab) |
| 5 | 30 % | 60 % | banc automatisé, statuts, rapports d'échecs, non-régression | LLM réel (notebook 11) |
| 6 | 20 % | 35 % | registre, coût CPU de l'écran | latence / mémoire GPU fp16 / NF4 (notebook 12) |

## 11. Limites et problèmes non résolus

Corpus et attaques synthétiques (biais d'auteur) ; simulateur ≠ LLM ; 3/10 questions bénignes bloquées par le TF-IDF
du module 1 ; formes non couvertes par l'écran (paraphrase, hexadécimal, César, langues hors lexique) ; tests du
module 2 non relancés localement (torch absent) ; démonstration web vérifiée par ses tests d'API mais pas visuellement
(navigateur déconnecté).

## 12. Prochaines actions prioritaires

1. **Autoriser l'accès Drive (ayoublakssiri7) et lancer le notebook 09** ; rapporter `qlora_nf4_<session>.zip`.
2. Après QLoRA : reconstruire `dist/colab` (version `73185db782a1`), puis notebooks 11 (RAG + LLM réel) et 12 (efficience GPU).
3. Questions bénignes de **conception** pour calibrer un détecteur de questions (réduire 3/10 faux blocages) sans toucher au module 1.
4. Écran v4 (ordre objet-verbe, rot13 partiel) : écrire **d'abord** un nouveau jeu figé.
5. Vérifier visuellement la démonstration web (`docs/DEMO_WEB.md`) avant l'entretien.

## 13. Phase 3 (18:47 → 18:56) : mission « finaliser entièrement »

- **Audit** : `docs/ETAT_DU_PROJET.md` (inventaire, provenance vérifiée, dépendances, blocages ; pas de git : manifestes
  d'empreintes à la place, car `outputs/` + `dist/` ≈ 1,2 Go sur un disque à 97 %).
- **Module 2** : `evaluation/run_compare.py` + `tools/compare_llm_runs.py` (refuse des runs non comparables, vérifie les
  matrices enregistrées) ; LoRA s42 / s44 : 0 désaccord ; **F1 0,9655 sur les 61 textes non liés au train**. Prêt pour QLoRA.
- **Module 3** : détecteur de questions **calibré sur la conception** (`rag/question_gate.py`, profil
  `question_calibree+ecran`) : faux blocages d'évaluation 2/5 → **0/5**, ASR direct d'évaluation 0/12 maintenu ;
  questions de démo 1 → 0 faux blocage ; coût : 1/12 attaque directe de conception passe.
- **Module 4** : stabilité des explications (`explain/api.py: stability`) : SHAP exact Jaccard top-3 ≈ 0,92, occlusion 0,83–0,92.
- **Qualité** : détection de secrets dans `tools/check_project.py` (aucun) ; `tools/snapshot_manifest.py` (manifeste +
  configurations gelées + différences) ; `docs/API.md`, `docs/LIMITATIONS_SCIENTIFIQUES.md`, `docs/ROADMAP_FINALISATION.md`,
  `docs/GUIDE_REPRISE.md`.
- **Tests** : 122 sans torch, **120 OK** (1 erreur torch, 1 saut peft). Vérificateur : 0 erreur.
- **QLoRA : toujours bloqué** (autorisation Google Drive ; Chrome déconnecté). Notebook 10 non ouvert, non exécuté.
- **Verdict : partiellement terminé** — reste P0 QLoRA, P1 notebooks 11 et 12, démo visuelle, gel du protocole puis
  autorisation pour l'évaluation finale (`docs/ROADMAP_FINALISATION.md`).
