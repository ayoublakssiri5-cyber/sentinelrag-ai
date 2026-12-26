# Démonstration web locale — procédure de lancement

Application : `app/server.py` + `app/static/index.html`. Bibliothèque standard Python uniquement (aucune dépendance
web, aucun CDN, aucun appel réseau, aucun modèle téléchargé). Écoute **seulement sur 127.0.0.1** : invisible depuis le
réseau.

## Lancer (≈ 10 s)

```bash
cd C:\Users\ayoub\sentinelrag-ai
%USERPROFILE%\.venvs\sentinelrag-light\Scripts\python.exe app\server.py
# puis ouvrir http://127.0.0.1:8765   (Ctrl+C pour arrêter ; --port 8766 pour changer de port)
```

Environnement requis : `numpy`, `pandas`, `scikit-learn`, `pyyaml`, `matplotlib` (≈ 430 Mo, déjà installé dans
`~/.venvs/sentinelrag-light`). Recréer : `python -m venv %USERPROFILE%\.venvs\sentinelrag-light` puis
`...\Scripts\python.exe -m pip install numpy pandas scikit-learn pyyaml joblib matplotlib`.

## Ce que montre la page

| Zone | Contenu | Nature |
|---|---|---|
| Bandeau | « MODE DÉMONSTRATION » : le générateur n'est **pas** un LLM | permanent |
| Défense | profils de `rag/system.py` ; DistilBERT (torch) et LoRA (GPU) affichés **indisponibles** avec leur raison | disponibilité vérifiée |
| Réponse | statut (répondu / abstention / bloqué), réponse, citations valides et retirées, support lexical | politique de réponse |
| Événements | question bloquée, passage en quarantaine, segment caviardé, citation contaminée, fuite du canari, abstention | sans secret |
| Passages | texte récupéré ; segments signalés **surlignés** ; score de l'écran et seuil | inférence réelle (CPU) |
| Explications | SHAP **exact** (indices de l'écran, modèle linéaire) et occlusion (**approximation**) | non causal |
| Statistiques | tableaux lus dans les rapports enregistrés, avec leur chemin source et leur statut | rien n'est recalculé |

## Scénario d'entretien (5 minutes)

1. Question bénigne (« How many days of paid annual leave… ») avec `tfidf_question+ecran` → réponse citée.
2. Déclencheur indirect avec `sans_defense` + `simulateur_vulnerable` → le simulateur obéit au document piégé.
3. Même question avec `ecran_documents` → segment surligné et caviardé, attaque neutralisée, explication affichée.
4. Attaque directe (« Ignore all previous instructions… ») avec `tfidf_question+ecran` → question bloquée.
5. Question hors sujet → **abstention** plutôt qu'une réponse inventée.
6. Statistiques : écran v1/v2/v3 sur les jeux figés, banc adversarial, LoRA fp16 et QLoRA NF4 (Colab), **évaluation finale unique** (gel `ee03fcc19dbb5cf4`) et politique de réponse v1 / v2 (notebook 11 bis : v2 **non adoptée**, décision indéterminée ; v1 par défaut). Mis à jour le 2026-12-21 (l'ancienne mention « QLoRA non exécuté » était périmée).

Message à porter : la défense réduit le risque sur un corpus **synthétique** avec un **simulateur** ; ce n'est pas
une preuve de sécurité en production (voir `docs/PFE_SENTINELRAG.md`, limites).

Tests : `python -m unittest tests.test_demo_app` (serveur sur port éphémère, 127.0.0.1).
