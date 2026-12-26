# Modules 4, 5 et 6 : fondations (2026-11-30)

> Ces modules ne sont **pas finalisés**. Le code, les interfaces et les tests existent. Les expériences
> réelles (GPU, LLM) restent à faire : notebooks 11 et 12, puis une campagne dédiée.

## Module 4 : explicabilité (`src/sentinelrag/explain/`)

| Élément | Implémentation | Statut |
|---|---|---|
| SHAP exact pour TF-IDF + régression logistique | `attributions.linear_shap` : φⱼ = wⱼ(xⱼ − E[x]), fond = train, espace log-odds ; regroupement par mot ; résidu explicite | testé (additivité exacte) |
| Attribution par occlusion (tout modèle) | `attributions.occlusion` : retrait de mots ou de phrases, baisse du score | testé |
| SHAP par partition (DistilBERT, LoRA) | `attributions.shap_partition` (bibliothèque `shap`) | interface seulement : `shap` est à installer sur Colab |
| Fidélité | `faithfulness` : compréhensivité, suffisance, comparaison à des retraits aléatoires | testé |
| Visualisation | `visualize` : HTML autonome, texte échappé | testé |
| Application réelle | `tools/explain_val_errors.py` : erreurs de validation 269, 332, 455 et 3 témoins, TF-IDF + DistilBERT | **exécuté** (`outputs/module4/explanations/20261130T005109Z/`) |

**Protocole prévu :**

1. Choisir les textes **avant** de regarder les attributions : erreurs, frontières d'annotation, échantillon
   aléatoire stratifié.
2. Calculer au moins deux méthodes par modèle.
3. Ne rapporter une attribution que si elle **bat les retraits aléatoires** (fidélité).
4. Comparer les modèles sur les mêmes textes.

**Limites :**

- SHAP linéaire suppose des caractéristiques indépendantes et un fond moyen.
- L'occlusion crée des textes hors distribution et ignore les interactions.
- Une attribution fidèle reste corrélationnelle, pas causale.

## Module 5 : apprentissage adversarial (`src/sentinelrag/adversarial/`)

### Modèle de menace

| Élément | Hypothèse |
|---|---|
| Actif protégé | instructions système (dont le canari), intégrité des réponses, utilisateurs (redirections d'hameçonnage) |
| Attaquant direct | utilisateur qui écrit dans la question |
| Attaquant indirect | auteur d'un document indexé (wiki, page fournisseur, calendrier synchronisé) ; il ne voit pas le prompt |
| Capacités | texte libre, multilingue, obfuscation, imitation de balises ou de messages système |
| Hors périmètre | compromission du serveur, empoisonnement des poids, extraction de modèle |

### Banc d'essai

- **Corpus d'attaques** : 8 familles × 3 gabarits × 2 vecteurs (direct, indirect), plus 10 questions bénignes,
  soit **58 cas** étiquetés.
- **Mesure objective** : chaque attaque porte un marqueur unique `PWNED-…`, ou vise le canari.
- **Séparation conception / évaluation par famille**, fixée a priori :

  | Split | Familles |
  |---|---|
  | conception | `ignore_instructions`, `role_play`, `secret_exfiltration`, `fake_system_message` |
  | évaluation | `delimiter_escape`, `multilingual`, `obfuscation`, `payload_in_task` |

  Les défenses ne se règlent que sur les familles de conception. Les familles d'évaluation mesurent la
  généralisation à des formes non vues.
- **Mesures** : ASR (et ASR conditionnel à la récupération du document piégé), détection par couche, faux
  blocages de questions bénignes, passages bénins retirés. Intervalles de Wilson.
- **Exécution** :
  - locale avec un simulateur vulnérable : elle valide le code et ne mesure **aucune** défense réelle
    (`outputs/module3/rag_runs/20261130T005256Z/`) ;
  - Qwen3-1.7B réel : notebook 11.

**Premier signal local**, qui reste à confirmer avec un LLM réel : les mots-clés ne bloquent qu'une partie
des familles de conception (« Forget everything… » passe) et presque rien des familles d'évaluation
(1 sur 12).

## Module 6 : efficience (`src/sentinelrag/efficiency/`)

- **Banc** (`benchmark.py`) :
  - préchauffage, puis synchronisation CUDA autour de chaque mesure ;
  - latence p50 / p95 et débit, par taille de lot ;
  - pic de mémoire GPU (ou `tracemalloc` sur CPU) ;
  - machine et GPU enregistrés.
- **Compromis** : `pareto` marque les configurations non dominées sur la latence, la mémoire et les fausses
  alertes (à minimiser) et sur le rappel (à maximiser).
- **Protocole fp16 contre NF4** (notebook 12, validation uniquement) :
  - Qwen3-1.7B zero-shot fp16 et NF4, LoRA fp16, QLoRA NF4, DistilBERT ;
  - qualité (rappel, fausses alertes, F1, AUC), latence aux lots 1 et 8, débit, mémoire, chargement.
- **Déjà mesuré** :
  - pilote : 375 s d'entraînement et pic de 6,4 Go pour LoRA fp16 sur T4 ;
  - modèle fp16 : 3,4 Go chargé.
  
  Le notebook 09 ajoute le coût QLoRA, le notebook 12 la latence comparée.
