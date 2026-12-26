# Architecture technique — SentinelRAG AI

> Vue actualisée au 2026-12-20 (politique séparée `rag/policy.py`, `ask_case`, banc système, `policy_eval`, garde-fous) : `docs/DOSSIER_TECHNIQUE.md` § 1.

## 1. Vue d'ensemble

```
                    ┌──────────────── frontière de confiance ────────────────┐
 utilisateur ──► question ──► [détecteur de question] ──bloquée──► refus + événement
                    │              (TF-IDF | DistilBERT | LoRA)               │
                    ▼                                                         │
            recherche top-k (TF-IDF local | MiniLM Colab) ◄── index vectoriel ◄── ingestion ◄── documents
                    │                                     (empreintes SHA-256)   (non fiables)
                    ▼
     [intégrité des passages] ─► [écran de documents v3] ─► caviardage / quarantaine + événements
                    │                (régression logistique sur indices interprétables)
                    ▼
 prompt : système (instructions fiables + canari) ║ tour utilisateur : <question> + <document trust="untrusted">…
                    │                                 (balises neutralisées, datamarking optionnel)
                    ▼
     générateur (extractif / simulateur vulnérable hors ligne | Qwen3-1.7B sur Colab)
                    │
                    ▼
     contrôles de sortie : ancrage des citations, citations hors contexte ou contaminées retirées,
     fuite du canari, abstention si support insuffisant ──► réponse + journal de sécurité masqué
```

## 2. Paquets (`src/sentinelrag/`)

| Paquet | Rôle | Fichiers clés |
|---|---|---|
| `data` | chargement, découpages protégés (empreintes), qualité (liens train/val) | `splits.py`, `quality.py` |
| `models`, `llm` | module 1 (TF-IDF, DistilBERT) ; module 2 (Qwen3-1.7B LoRA / QLoRA, protocole figé, reprise) | `llm/experiment.py`, `llm/modeling.py` |
| `evaluation` | métriques, comparaisons appariées (McNemar, Wilson), évaluation finale **verrouillée**, prédicteurs | `final.py`, `predictors.py`, `compare.py` |
| `rag` | module 3 : documents, découpage, plongeurs, index, prompt séparé, défense, écran v1/v2/v3, citations, **façade système** | `system.py`, `pipeline.py`, `document_screen.py`, `citations.py` |
| `adversarial` | module 5 : familles d'attaque, banc historique, **scénarios standard** (statuts ouvert / évaluation / figé-observé) | `scenarios.py`, `bench.py`, `attacks.py` |
| `explain` | module 4 : **API standard** (exact vs approximation), SHAP linéaire exact, occlusion, fidélité, graphiques | `api.py`, `attributions.py` |
| `efficiency` | module 6 : banc latence/débit/mémoire, Pareto, **registre** avec groupes de comparabilité | `registry.py`, `benchmark.py` |

Application : `app/server.py` (HTTP bibliothèque standard, 127.0.0.1) + `app/static/index.html`.
Outils : `tools/` (évaluations, banc, explications, rapports, `check_project.py`). Configuration : `configs/*.yaml`.

## 3. Principes d'ingénierie

- **Configuration centralisée** (`configs/`) ; toute modification de `src/` ou `configs/` change la version de code
  (`tools/deploy_version.py`), vérifiée par les notebooks avant tout calcul GPU.
- **Résultats non destructifs** : chaque exécution écrit un dossier horodaté neuf en création exclusive ; une exécution
  fautive est **archivée** (`_archive_…` + `LISEZMOI.txt`), jamais supprimée.
- **Jeux figés** (`data/rag_eval_v2`, `data/rag_eval_v3`) : empreintes vérifiées par les outils et les tests ; mesure
  unique par version ; jamais de réglage dessus.
- **Fail-closed** : un détecteur en erreur bloque ; un profil indisponible est refusé, jamais remplacé en silence.
- **Pas de secret journalisé** : la valeur confidentielle est masquée récursivement dans les résultats et le journal.
- **Tests légers** (CPU, sans téléchargement) : `python -m unittest discover -s tests` ; les tests qui exigent torch
  sont signalés (`test_module2*`, `test_training_metadata`) ; `tools/check_project.py` vérifie l'intégrité.
- **Reprise** : les expériences GPU reprennent à l'époque suivante (notebooks 08–09 ; `llm/experiment.py`).
