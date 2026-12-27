<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./zellige-dark.svg">
  <img src="./zellige-light.svg" width="100%" alt="SentinelRAG AI · ENSA FÈS  /  IA ET CONFIANCE NUMÉRIQUE">
</picture>

# Évaluer la sécurité d’un assistant documentaire

SentinelRAG AI mesure comment un assistant qui consulte des documents (RAG) réagit aux instructions malveillantes. Le projet compare plusieurs détecteurs et étudie le coût du filtrage sur les demandes légitimes.

Projet de fin de module en IA avancée à l’ENSA de Fès, réalisé par **Ayoub Lakssiri** et **Othmane Nejjari** en 2026–2027.

[Démo locale](#lancer-la-démonstration-web) · [Résultats](#résultats-clés) · [Rapport PDF](docs/pfe/memoire/rapport_projet_Lakssiri_Nejjari.pdf) · [Documentation](docs/INDEX.md)

## Ce que montrent les essais

Avec le détecteur et le filtre documentaire, les attaques directes réussies passent de **3 à 0 sur 12 scénarios**. Ce résultat porte uniquement sur cette série. Sur les consignes légitimes du jeu `dolly`, les détecteurs affinés produisent encore **22 à 30 % de fausses alertes**.

Pour explorer le système, commencez par [préparer l’environnement](#exécution-locale) puis lancez la démo. Les notebooks servent à reproduire les expériences et ne sont pas nécessaires pour démarrer le serveur.

## Résultats clés

| Question | Résultat |
|---|---|
| Un LLM affiné (Qwen3-1.7B + LoRA) détecte-t-il mieux les injections qu'un petit modèle ? | **Pas de différence démontrée** : F1 0,880 (LoRA, 3 graines) contre 0,870 (DistilBERT), ΔF1 **+0,010**, IC95 [−0,004 ; +0,024] — évaluation finale **unique** sur 1 400 textes externes, protocole gelé avant la mesure |
| Et les autres approches ? | QLoRA NF4 0,887 · DistilBERT 0,870 · TF-IDF 0,824 · Qwen3 zero-shot 0,582 (le zero-shot rate la majorité des injections au seuil 0,5 malgré une AUC de 0,95) |
| Fausses alertes ? | sur les consignes bénignes `dolly`, **22 à 30 %** pour tous les détecteurs affinés ; sur `spml`, LoRA / QLoRA < 1 % contre 7 % (DistilBERT) et 36 % (TF-IDF) |
| Que gagne-t-on avec QLoRA NF4 ? | VRAM à l'entraînement 6,36 → **4,27 Go** (−33 %) ; VRAM après chargement 3,44 → **1,36 Go** |
| La défense RAG complète arrête-t-elle les attaques ? | injections directes réussies **3/12 → 0/12** avec détecteur + écran de documents ; la politique de réponse v2 améliore les réponses justes (15 → 20/30) mais n'est **pas adoptée** (critère préenregistré C2 non vérifiable) |

Détail et limites : `docs/RESULTATS_EVALUATION_FINALE.md`, `docs/RESULTATS_CONSOLIDES.md`, `docs/LIMITATIONS_SCIENTIFIQUES.md`.

| Module | Contenu | État au 2026-12-21 |
|---|---|---|
| **1 — Transformers** | Détection de prompt injections : TF-IDF + LogReg, DistilBERT fine-tuné | ✅ fait (CPU local, notebooks 01–04) : F1 test 0,901 / 0,957 ; reproduit à l'identique à l'évaluation finale. `docs/RAPPORT_SCIENTIFIQUE_MODULE1.md` |
| **2 — LLM / LoRA / QLoRA** | Qwen3-1.7B : zero-shot, few-shot, LoRA fp16 (3 graines), QLoRA NF4 | ✅ fait (Colab T4, notebooks 05–10) ; **évaluation finale unique** (gel `ee03fcc19dbb5cf4`) sur `external_eval_v1` (1 400 textes) : LoRA 0,880 contre DistilBERT 0,870, ΔF1 +0,010 [IC95 −0,004 ; +0,024], **aucune différence démontrée** ; QLoRA 0,887 (une graine). `docs/RESULTATS_EVALUATION_FINALE.md` |
| **3 — RAG sécurisé** | ingestion, index local, séparation instructions / contenus, citations, écran de documents v3, politique de réponse, journal masqué | ✅ prototype complet, testé ; LLM réel au notebook 11 ; politique de réponse **v1 par défaut** — la **v2 n'est pas adoptée** (notebook 11 bis, mesure unique sur 6 profils sur 7 : réponses justes 15 → 20/30, ASR système 1 → 0/20, **décision indéterminée**, critère C2 non vérifiable). `docs/RECUPERATION_NOTEBOOK11BIS.md` |
| **4 — Explainable AI** | SHAP linéaire exact, occlusion, fidélité, stabilité | 🟡 fait pour les composants linéaires (écran, TF-IDF : additivité 62/62) ; explications DistilBERT / Qwen3 sur GPU **non faites** (facultatif, `docs/PROCEDURE_XAI_GPU.md`) |
| **5 — Adversarial ML** | modèle de menace, banc automatisé, jeux figés, succès pipeline vs système | ✅ banc exécuté avec le LLM réel (notebook 11, 108 scénarios × 7 profils) et au niveau système (11 bis) ; corpus synthétique, biais d'auteur. `docs/RESULTATS_CONSOLIDES.md` |
| **6 — Efficient AI** | latence, débit, mémoire fp16 / NF4 | ✅ banc T4 (notebook 12) : VRAM 3,44 → 1,36 Go en NF4 ; DistilBERT au banc 12 **non mesuré** (facultatif). `docs/RESULTATS_NOTEBOOK12_EFFICIENCE.md` |

> **Où lire quoi** : `docs/INDEX.md` classe les documents (référence, résultats, conception, procédures, historique).
> Synthèse technique : `docs/DOSSIER_TECHNIQUE.md` ; résultats : `docs/RESULTATS_EVALUATION_FINALE.md` et
> `docs/RESULTATS_CONSOLIDES.md` ; mémoire : `docs/MEMOIRE_PFE.md`, tableaux LaTeX et figures dans `docs/pfe/`.
> Projet terminé : code, expériences et évaluation finale faits. **Rapport** :
> [`docs/pfe/memoire/rapport_projet_Lakssiri_Nejjari.pdf`](docs/pfe/memoire/rapport_projet_Lakssiri_Nejjari.pdf)
> (sources LaTeX dans `docs/pfe/memoire/`).

> ⚠ Le détecteur du module 1 classe des **prompts utilisateur** (injections *directes*). Ce n'est
> pas une défense complète : il ne traite pas les injections indirectes (documents RAG, pages web,
> sorties d'outils) ni les attaques adaptatives. Ces sujets relèvent des modules 3 et 5.

## Démonstration, outils et documents

- **Démonstration web locale** (127.0.0.1, aucune dépendance web) : `python app/server.py` → http://127.0.0.1:8765 —
  `docs/DEMO_WEB.md`. Le générateur hors ligne est affiché « mode démonstration » ; LoRA / DistilBERT signalés indisponibles s'ils le sont.
- **Système RAG de bout en bout** : `src/sentinelrag/rag/system.py` (profils de défense, politique de réponse, abstention,
  journal de sécurité masqué) ; évaluation `python tools/rag_system_eval.py`.
- **Banc adversarial automatisé** : `src/sentinelrag/adversarial/scenarios.py` (format standard, statuts ouvert /
  évaluation / figé-observé) ; `python tools/adversarial_bench.py`.
- **Explicabilité** : `src/sentinelrag/explain/api.py` (exact vs approximation, graphiques) ; `python tools/explain_document_screen.py`.
- **Efficience** : `src/sentinelrag/efficiency/registry.py` ; `python tools/efficiency_report.py`.
- **Intégrité du projet** : `python tools/check_project.py`.
- Documents : **`docs/INDEX.md`** (point d'entrée).
- Empreintes de livraison : `python tools/snapshot_manifest.py` (→ `outputs/verifications_locales/<horodatage>_manifeste/`).
- Tests légers sans torch : environnement `~/.venvs/sentinelrag-light` (numpy, pandas, scikit-learn, pyyaml, matplotlib).

## Arborescence

```
sentinelrag-ai/
├── README.md
├── requirements.txt · requirements-colab.txt
├── configs/                    # hyperparamètres (YAML) ; final_protocol.yaml = protocole final GELÉ (ne pas modifier)
├── src/sentinelrag/
│   ├── data/                   # chargement, qualité, découpage sans fuite, empreintes
│   ├── models/                 # TF-IDF + LogReg, DistilBERT
│   ├── llm/                    # Qwen3 : zero/few-shot, LoRA fp16, QLoRA NF4
│   ├── evaluation/             # métriques, bootstrap, McNemar, évaluation finale à usage unique (final.py)
│   ├── rag/                    # façade SentinelRAG (system.py), écran de documents, politique de réponse v1 / v2
│   ├── adversarial/            # scénarios et banc d'attaques
│   ├── explain/                # SHAP exact, occlusion, fidélité
│   ├── efficiency/             # registre latence / débit / mémoire
│   └── integrity.py            # verrous d'écriture et d'usage unique
├── app/                        # démonstration web locale (server.py + static/index.html, 127.0.0.1 seulement)
├── notebooks/                  # 01–04 module 1 (local) ; 05–12 Colab T4 (10 = évaluation finale, déjà exécutée)
├── data/                       # corpus RAG synthétiques, scénarios d'attaque ; jeux figés rag_eval_* (MANIFEST_GEL.json) : ne pas modifier
├── tests/                      # 209 tests (sans réseau ; 7 nécessitent torch)
├── tools/                      # génération des notebooks, paquets Colab, rapports, check_project.py, snapshot_manifest.py
├── dist/                       # paquets Colab versionnés (archives > 100 Mo non versionnées dans git)
├── docs/                       # INDEX.md, résultats, mémoire, procédures ; docs/pfe/ = tableaux LaTeX et figures
└── outputs/                    # résultats locaux et imports Colab (outputs/imports_colab/) : ne jamais réécrire
```

## Notebooks

| Notebook | Rôle | Exécution |
|---|---|---|
| 01–04 | module 1 : données, TF-IDF, DistilBERT, comparaison | CPU local, 2026-11 |
| 05–07 | module 2 : environnement, pilote LoRA fp16, audit | Colab T4 |
| 08 · 09 (09k) | LoRA graines 43 / 44 · QLoRA NF4 (variante Kaggle) | Colab T4 |
| 10 | **évaluation finale à usage unique** (gel `ee03fcc19dbb5cf4`) | Colab T4, 2026-12-20 — **ne pas relancer** |
| 11 · 11 bis | RAG avec LLM réel et banc adversarial · politique v1 / v2 (mesure unique) | Colab T4, 2026-12-19 / 20 |
| 12 | efficience fp16 / NF4 | Colab T4, 2026-12-19 |

**Versions exécutées avec leurs sorties** (05–09, 11, 12) : `notebooks/executes_colab/` ; résultats de chaque exécution
dans `outputs/imports_colab/` et rapports `docs/RESULTATS_*`.

Ordre, durées et reprise : `docs/ORDRE_EXECUTION_COLAB.md`. Les jeux protégés et les évaluations uniques sont
verrouillés (empreintes, phrase d'autorisation, verrou d'usage unique) ; `python tools/check_project.py` vérifie leur
intégrité.

## Exécution dans Google Colab — module 1 (procédure historique)

1. **Copier le projet sur Google Drive** : déposer le dossier `sentinelrag-ai` dans *Mon Drive* et le
   renommer **`SentinelRAG-AI`**. Le chemin attendu est `MyDrive/SentinelRAG-AI/src/sentinelrag/...`.
   **Ne pas copier le dossier `outputs/`** : il contient les résultats de l'exécution locale CPU. S'il
   est présent, le notebook 03 considère les graines comme déjà terminées et ne réentraîne rien sur GPU.
2. Ouvrir `MyDrive/SentinelRAG-AI/notebooks/01_data_preparation_eda.ipynb` avec Google Colaboratory
   (clic droit → *Ouvrir avec* → *Google Colaboratory*).
3. *Exécution → Modifier le type d'exécution* : **GPU T4**. C'est nécessaire surtout pour le notebook 03.
4. *Exécution → Tout exécuter*. La 1re cellule monte Drive (autorisation demandée), installe
   `requirements-colab.txt` et ajoute `src/` au chemin Python.
5. Enchaîner les notebooks 02, 03 et 04 de la même façon. Toutes les sorties sont écrites dans
   `MyDrive/SentinelRAG-AI/outputs/module1/` et survivent à la fin de la session.

En cas de déconnexion pendant le notebook 03, relancer simplement *Tout exécuter* : les graines déjà
terminées sont sautées (`resume_completed_seeds: true`).

### Module 2 : vérification technique sur Colab (notebook 05)

Procédure complète pas à pas, pour débutant : **`docs/PROCEDURE_COLAB_MODULE2.md`**. En bref :

1. Déposer `dist/sentinelrag_colab_upload.zip` à la racine de *Mon Drive*, sans le décompresser.
2. Dans Colab : *Fichier → Importer un notebook* → `dist/05_llm_colab_env_check.ipynb`.
3. *Exécution → Modifier le type d'exécution → GPU T4*, puis *Exécution → Tout exécuter*. La 1re cellule
   monte Drive, décompresse l'archive si le dossier `SentinelRAG-AI` n'existe pas, et installe les
   dépendances.
4. Résultat : `MyDrive/SentinelRAG-AI/outputs/module2/env_check/colab/<date>/rapport_verification.json`,
   plus une archive `env_check_<date>.zip` téléchargée automatiquement.

Avec cette archive, ne pas exécuter les notebooks 01 à 04 : ils réécriraient les splits et
réentraîneraient les modèles du module 1, dont les résultats de référence restent ceux de l'exécution
locale.

## Exécution locale

```bash
python -m venv .venv
# Linux et macOS
source .venv/bin/activate
# Sous Windows PowerShell, utilisez à la place .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Pour aller plus loin, les commandes suivantes lancent les tests puis les notebooks.

```bash
python -m unittest discover -s tests -v              # tests unitaires
python tools/run_notebooks_local.py                  # exécute 01 → 04 et enregistre les sorties
```

## Lancer la démonstration web

Après avoir installé les dépendances, lancez le serveur depuis la racine du projet avec la commande suivante.

```bash
python app/server.py
```

Ouvrez <http://127.0.0.1:8765> dans votre navigateur.

### Configuration du port

Si le port `8765` est déjà utilisé, choisissez un autre port avec l’option `--port`.

```bash
python app/server.py --port 8080
```

Dans cet exemple, ouvrez <http://127.0.0.1:8080>. Pour arrêter le serveur, appuyez sur `Ctrl + C` dans le terminal.

## Principes méthodologiques

- **Test officiel intact et vu une seule fois.** Hyperparamètres, meilleure époque et graine retenue
  sont choisis sur la validation. Règle de choix de la graine, fixée a priori : F1 injection de
  validation, puis perte de validation à la meilleure époque, puis plus petite graine. Ni le test
  ni la disponibilité d'un checkpoint n'interviennent.
- **Seuil de décision fixé à 0,5** pour les deux modèles, sans optimisation sur validation ni test.
- **Checkpoint vérifié** : le modèle publié dans `distilbert/selected_model/` est rechargé depuis le
  disque et doit reproduire exactement les décisions enregistrées sur le test
  (`checkpoint_verification.json`).
- **Contrôles anti-fuite** : doublons normalisés, chevauchement train/test et conflits d'étiquettes
  sont traités avant le découpage, et une assertion vérifie l'absence de texte commun entre splits.
- **Incertitude rapportée** : IC bootstrap 95 %, plusieurs graines pour DistilBERT, bootstrap
  apparié pour comparer les modèles.
- **Traçabilité** : chaque `metrics.json` contient la configuration, l'environnement d'exécution
  (local/Colab, CPU/GPU, versions) et les empreintes des splits.

## Poids des modèles

Les fichiers de plus de 100 Mo ne sont pas versionnés dans git (limite GitHub) : poids DistilBERT
(`outputs/module1/distilbert/**/model.safetensors`, 255 Mo), paquets Colab `dist/**/*.zip` et état d'entraînement du test
de fumée. Le modèle DistilBERT retenu (graine 44) est publié en **pièce jointe de la release `v1.0`**
(`sentinelrag_module1_model.zip`, avec `SHA256SUMS.txt`) ; les adaptateurs LoRA / QLoRA du module 2 sont conservés sur
Google Drive. Toutes les métriques, prédictions et rapports sont dans `outputs/`.

## Auteurs

Projet de fin de module réalisé en binôme à l'ENSA de Fès (année universitaire 2026-2027) :

- **Ayoub Lakssiri** — [@ayoublakssiri5-cyber](https://github.com/ayoublakssiri5-cyber)
- **Othmane Nejjari** — [@othmane405](https://github.com/othmane405)

## Licences

- Dataset `deepset/prompt-injections` : Apache-2.0 / CC-BY-4.0 (déclarations contradictoires dans
  les métadonnées ; attribution requise, voir `docs/dataset_card_module1.md`).
- Modèle `distilbert/distilbert-base-uncased` : Apache-2.0.
- Toutes les dépendances sont open source et gratuites.
