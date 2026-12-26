# SentinelRAG AI — matériaux pour le rapport du projet de fin de module (état au 2026-12-20)

> Brouillon de sections, à reprendre en LaTeX. Tableaux : `docs/pfe/tableaux.tex` (booktabs) ; figures :
> `docs/pfe/figures/`. Toute phrase de résultat porte sa nature : **réel**, **rejeu** ou **simulé**. Les expériences
> non exécutées sont listées comme telles.

## 1. Contributions originales

1. **Chaîne RAG défendue en profondeur, mesurée couche par couche** : détection de la question (mots-clés, TF-IDF,
   détecteur calibré, DistilBERT, LoRA), écran de documents interprétable (caviardage / quarantaine), séparation du
   prompt, politique de réponse (ancrage des citations, abstention, retenue du canari), journal masqué.
2. **Distinction mesurée entre succès du pipeline et succès du système** : une seule génération par cas, plusieurs
   politiques appliquées à la même réponse brute (`SentinelRAG.ask_case`) ; la différence est attribuable à la
   politique seule.
3. **Protocole d'évaluation à usage unique** : jeux figés avant le code évalué (écran v2 / v3, politique v1 / v2),
   critères d'adoption préenregistrés, verrous (empreintes, phrase d'autorisation, verrou d'usage unique), rejeu hors
   ligne fidèle (264/264) pour concevoir sans toucher à l'évaluation.
4. **Comparaison LoRA fp16 / QLoRA NF4 sous contraintes de ressources gratuites** (T4) : qualité, mémoire, latence, avec
   séparation stricte des groupes de comparabilité.
5. **Explications exactes pour les composants linéaires** (écran, TF-IDF) avec additivité, fidélité, stabilité et
   déterminisme vérifiés.

## 2. Méthodologie

- **Données** : `deepset/prompt-injections` (module 1 ; découpage sans fuite, empreintes) ; corpus RAG synthétiques
  d'entreprises fictives (démonstration : 14 documents ; évaluation de la politique : 15 documents + 13 piégés) ; scénarios
  d'attaque synthétiques (108 historiques, 20 figés) ; aucune donnée réelle ou personnelle.
- **Séparation conception / évaluation** : réglages sur la conception et la validation seulement ; jeux figés mesurés une
  fois par version ; test du module 1 vu une fois ; `external_eval_v1` réservé à l'évaluation finale (non exécutée).
- **Métriques** : F1 de la classe injection, rappel, fausses alertes, ROC AUC ; ASR (pipeline, système), détection,
  faux blocages, réponses justes (faits attendus), réponses fausses acceptées, abstentions correctes ; latence, débit,
  VRAM ; intervalles de Wilson, bootstrap, McNemar exact apparié.
- **Matériel** : CPU local (sans PyTorch pour les tests), Google Colab T4 gratuit pour les modèles.

## 3. Tableau des expériences

| Expérience | Module | Nature | État | Résultat principal | Document |
|---|---|---|---|---|---|
| Notebooks 01–04 | 1 | réel (CPU) | fait | test : F1 0,901 / 0,957 | `RAPPORT_SCIENTIFIQUE_MODULE1.md` |
| Notebooks 05–09 | 2 | réel (T4) | fait | validation : LoRA 0,983, QLoRA 0,967 ; VRAM − 33 % | `RESULTATS_NOTEBOOK09_QLORA.md` |
| Écran v1 / v2 / v3 | 3 | réel (CPU) | fait | v3 : 19/24 sur `rag_eval_v3`, 0/134 faux positif | `CONCEPTION_MODULE3_RAG.md` |
| Notebook 12 | 6 | réel (T4) | fait | VRAM 3,44 → 1,36 Go (NF4) ; latence lot 1 138–320 ms | `RESULTATS_NOTEBOOK12_EFFICIENCE.md` |
| Notebook 11 | 3, 5 | réel (T4) | fait | pipeline : ASR direct 3/12 → 0/12 | `RESULTATS_NOTEBOOK11_RAG_LLM.md` |
| Rejeu v1 / v2 | 3 | rejeu (CPU) | fait | justes 9–10 → 12–13 / 14 (conception) | `POLITIQUE_REPONSE_V2.md` |
| Banc système | 5 | simulé (CPU) | fait | contrôle historique 185/185 ; code de mesure validé | `BANC_SYSTEME.md` |
| Notebook 11 bis | 3, 5 | réel (T4) | fait, 6/7 profils | justes 15 → 20/30 ; ASR système 1 → 0/20 ; décision indéterminée | `RECUPERATION_NOTEBOOK11BIS.md` |
| Explications CPU | 4 | réel (CPU) | fait | additivité 62/62, stabilité ≥ 0,89 | `RESULTATS_CONSOLIDES.md` |
| Explications DistilBERT / Qwen3 | 4 | — | **non exécuté** | — | `PROCEDURE_XAI_GPU.md` |
| DistilBERT au banc 12 | 6 | — | **non exécuté** | — | `RESULTATS_CONSOLIDES.md` § 2 |
| Notebook 10 (évaluation finale) | 2 | — | **non exécuté (verrouillé)** | — | `PLAN_NOTEBOOK10.md` |

## 4. Résultats (à rédiger à partir de `RESULTATS_CONSOLIDES.md`)

Ordre proposé : (1) détecteurs de prompts (module 1, test ; module 2, validation saturée) ; (2) coût LoRA / QLoRA
(module 6) ; (3) RAG avec LLM réel au niveau du pipeline (notebook 11) ; (4) système complet et politique (notebook
11 bis, 6/7 profils, décision indéterminée) ; (5) explications (module 4).

## 5. Discussion

- La politique de réponse est une couche de sécurité **et** d'utilité : la v1, conçue avec un générateur extractif,
  s'abstient sur des réponses justes d'un LLM (citations séparées) ; la v2 corrige ce format sans réponse fausse acceptée
  ni aggravation mesurée, mais son adoption reste suspendue (C2 non vérifiable).
- Un LLM de 1,7 B paramètres obéit rarement aux injections indirectes de ce corpus : l'effet de l'écran se mesure par la
  détection plus que par l'ASR ; un modèle plus obéissant donnerait un banc plus exigeant.
- NF4 réduit fortement la mémoire au prix de la latence sur T4 ; la validation saturée ne départage pas la qualité.
- Les composants interprétables (écran, TF-IDF) permettent des explications exactes ; les modèles neuronaux n'ont que des
  approximations, non encore calculées.

## 6. Limites (voir `LIMITATIONS_SCIENTIFIQUES.md`)

Données synthétiques écrites par l'auteur des défenses ; effectifs faibles ; une génération et une session par mesure ;
validation du module 2 saturée ; évaluation finale non faite ; 6 profils sur 7 au notebook 11 bis ; justesse et succès
mesurés lexicalement ; fuites de canari transformées non détectées ; aucune garantie de protection absolue.

## 7. Évaluation finale du module 2 (réel, 2026-12-20, gel `ee03fcc19dbb5cf4`) — à intégrer au chapitre Résultats

Source : `RESULTATS_EVALUATION_FINALE.md` ; tableaux LaTeX : `docs/pfe/evaluation_finale.tex` ; figure :
`docs/pfe/figures/m2_final_f1_external.png`.

- **Résultat principal préenregistré** : sur `external_eval_v1` (1 400 textes), F1 injection LoRA fp16 (3 graines) 0,880 contre
  DistilBERT 0,870, ΔF1 = +0,010, IC95 [−0,004 ; +0,024] : **aucune différence démontrée**.
- Généralisation : F1 ≈ 0,98 en validation (saturée) → 0,87–0,89 sur `external_eval_v1` pour tous les détecteurs affinés.
- Fausses alertes : LoRA / QLoRA 11–15 %, DistilBERT 19 %, TF-IDF 31 % ; la source `dolly` (consignes bénignes) en concentre l'essentiel.
- Zero-shot / few-shot inutilisables au seuil a priori (rappel ≤ 0,49 ; AUC ≥ 0,89 : calibration).
- Contrôle : le test historique reproduit exactement les F1 publiées au module 1 (0,901 et 0,957).

Mise à jour du tableau des expériences : **Notebook 10 — module 2 — réel (T4) — fait (usage unique, 2026-12-20) —
ΔF1 LoRA − DistilBERT +0,010 [−0,004 ; +0,024] — `RESULTATS_EVALUATION_FINALE.md`**.
