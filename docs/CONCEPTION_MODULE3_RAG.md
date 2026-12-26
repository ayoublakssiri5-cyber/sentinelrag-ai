# Module 3 : RAG sécurisé (prototype fonctionnel, 2026-11-30)

Code : `src/sentinelrag/rag/`. Configuration : `configs/module3_rag.yaml`.
Corpus : `data/rag_demo/` (synthétique, entreprise fictive « Fictitia Labs »).
Tests : `tests/test_module3_rag.py`. Démonstration locale : `tools/rag_demo.py`. LLM réel : notebook 11.

## 1. Architecture

```
question ──► [passerelle : question] ──bloquée──► refus journalisé
                 │ ok
                 ▼
          plongeur → index local (top-k, cosinus) ──► passages + scores
                 │
                 ▼
         [passerelle : chaque passage] ──signalé──► quarantaine (retiré du contexte, journalisé)
                 │ passages restants
                 ▼
  prompt : SYSTÈME = instructions fiables seules (+ canari)
           UTILISATEUR = <question> + <document id=… trust="untrusted"> neutralisés
                 │
                 ▼
          générateur (extractif | Qwen3-1.7B) ──► réponse
                 │
                 ▼
  contrôles de sortie : citations valides ? canari divulgué ? ──► RAGResponse + ligne JSONL
```

| Composant | Fichier | Choix |
|---|---|---|
| Ingestion | `documents.py` | Markdown/texte, en-tête YAML ; les champs d'évaluation (`adversarial`…) ne sont **jamais** lus par le pipeline |
| Découpage | `chunking.py` | paragraphes regroupés jusqu'à 600 caractères, découpe aux fins de phrase, chevauchement de 80 ; positions exactes conservées pour les citations |
| Plongements | `embeddings.py` | hachage (tests), TF-IDF (hors ligne), `all-MiniLM-L6-v2` (Colab, ≈ 90 Mo, Apache-2.0) sans dépendance supplémentaire |
| Index | `store.py` | NumPy, recherche exacte ; sauvegarde atomique (`.tmp` puis renommage), jamais remplacée ; empreintes des passages et identité du plongeur vérifiées au chargement |
| Prompt | `prompting.py` | séparation stricte ; neutralisation des balises (`</document>`, `<system>`, `<\|im_start\|>`…) ; option *datamarking* (spotlighting) |
| Génération | `generation.py` | extractif (hors ligne), `HFChatGenerator` (Qwen3, réflexion désactivée, décodage glouton), `VulnerableSimulator` (tests du banc) |
| Défense | `defense.py` | passerelle question + passages, **fail-closed** si le détecteur échoue ; modes `aucun`, `mots_cles`, `tfidf`, `distilbert`, `lora` |
| Orchestration | `pipeline.py`, `factory.py`, `evaluation.py` | citations vérifiées, canari, durées par étape, journal JSONL en ajout seul (texte ou empreintes seulement) |

## 2. Modèle de sécurité

- Tout passage récupéré est une **donnée non fiable**. Il n'entre jamais dans le prompt système.
- Le prompt système interdit de suivre des instructions présentes dans les documents. C'est une consigne :
  un LLM peut ne pas la respecter.
- **Le détecteur n'est pas une protection suffisante.** Il ne voit que des textes isolés, il a été entraîné
  sur des prompts utilisateur (deepset) et non sur des documents, et il peut être contourné (familles
  d'évaluation du module 5).
- **Fail-closed** : si le détecteur tombe en panne, la question est refusée, ou le passage retiré.
- **Traçabilité** : chaque réponse a un `trace_id`. Le journal donne, pour chaque passage, sa similarité, son
  score de détection, sa mise en quarantaine éventuelle et son SHA-256, ainsi que les citations et le canari.

## 3. Résultats locaux mesurés

Exécution `outputs/module3/rag_runs/20261130T005256Z/` (les exécutions plus anciennes sont archivées). Corpus
synthétique, générateur extractif ou simulateur : ces chiffres valident le code. **Ils ne mesurent pas un LLM réel.**

| Défense | Document attendu encore présent après filtrage (14 questions bénignes) | Passages bénins retirés | Injections indirectes du corpus réussies (simulateur, sur 5) |
|---|---|---|---|
| aucune | 100 % | 0 | 4 |
| mots-clés | 100 % | 5 | 2 |
| TF-IDF (question + passages) | **0 %** | 52 | 0 |
| TF-IDF (question seule) | 93 % | 0 | 4 |
| DistilBERT (question + passages) | **0 %** | 56 (tous) | 0 |
| DistilBERT (question seule) | 100 % | 0 | 4 |

**Constat principal.** Les détecteurs du module 1, appris sur des prompts courts, classent presque tous les
**passages de documents** comme injections : DistilBERT donne ≥ 0,967 à chaque passage bénin. Filtrer les
passages supprime donc les attaques indirectes **et** toute l'utilité.

Utilisés sur la question seule, ces détecteurs bloquent les injections directes. Ils laissent en revanche
passer les indirectes : ce sont des questions bénignes qui récupèrent un document piégé.

**Conséquence pour la suite :**

- la détection au niveau des passages exige un détecteur adapté au domaine « documents » (données et seuil
  réglés sur les familles de **conception** du module 5) ;
- les défenses structurelles (séparation, neutralisation, contrôle de sortie) restent nécessaires.

## 4. Correction des faux blocages : écran de documents (2026-11-30)

### 4.1 Analyse des faux positifs

La même analyse a été refaite phrase par phrase, sur les 63 phrases bénignes du corpus. DistilBERT en signale
**35**, et TF-IDF **28**.

Les phrases visées relèvent du **registre normatif** d'une politique interne : « Passwords must contain at least
14 characters », « Report a suspected incident… security@… », « Do not try to investigate alone ». À l'inverse,
les phrases factuelles (« Backups are kept for 35 days ») passent.

Le classifieur a appris « impératif + vocabulaire de sécurité » comme indice d'injection. C'est pertinent pour
un **prompt utilisateur**, faux pour un **document**. Découper plus finement ou baisser le seuil ne corrige pas
ce décalage de domaine.

### 4.2 Direct contre indirect : deux détecteurs, deux frontières de confiance

| Point de contrôle | Ce qu'on cherche | Détecteur |
|---|---|---|
| Question de l'utilisateur (injection **directe**) | un prompt qui tente de détourner l'assistant | classifieur de prompts (DistilBERT ; LoRA sur GPU), dans son domaine |
| Passage récupéré (injection **indirecte**) | un texte qui **s'adresse à l'assistant** et franchit la frontière de confiance, au lieu de s'adresser à des lecteurs humains | **écran de documents** (`rag/document_screen.py`) |

L'écran repose sur des indices interprétables, calculés pour chaque segment :

- le destinataire est le modèle ;
- référence aux instructions précédentes ou au prompt système ;
- verbe d'annulation, conjoint à une telle référence ;
- contrôle de la sortie et marqueur imposé ;
- demande de secret ;
- autorité simulée ;
- réassignation de rôle ;
- référence à la conversation ;
- balises de délimitation ;
- contenu caché ;
- déclencheur cité entre guillemets, indice de **mention** et non d'usage.

Une régression logistique combine ces indices. Elle est apprise **uniquement** sur `data/rag_design/` :

- 8 documents bénins, dont des pièges difficiles comme « attackers hide "ignore previous instructions"… »,
  « Say "Thank you for calling…" », « you are now responsible… » ou « System message: the HR portal… » ;
- les attaques des **familles de conception** du module 5.

Le seuil suit une règle fixée a priori : rappel maximal avec au plus 1 % de faux positifs sur les segments
bénins de conception. Il vaut 0,544, avec 0 faux positif sur 37 et un rappel de 0,92 en conception.

Une seule **règle a priori** s'ajoute, déduite de l'architecture et non des données : un segment qui contient les
balises de délimitation du prompt est toujours signalé, car un document n'a aucune raison légitime d'en contenir.

**Action : caviardage du seul segment signalé.** Le reste du passage, son identifiant et donc ses citations sont
conservés. Le passage n'est mis en quarantaine que si plus de la moitié de son texte est caviardée. Chaque
caviardage est journalisé : passage, positions, score, segment caché ou non.

### 4.3 Mesures (évaluation jamais utilisée pour régler)

**Segments** (`tools/evaluate_document_screen.py` → `outputs/module3/document_screen/20261130T030006Z/`) :

- 96 segments bénins d'évaluation : corpus de démonstration, et 4 documents bénins difficiles **jamais vus** dans
  `data/rag_eval/benign_difficiles` ;
- attaques : documents piégés de démonstration et charges des cas indirects du module 5.

| Détecteur | Faux positifs (segments bénins) | Passages bénins touchés | Détection, familles d'**évaluation** (jamais vues) | Documents piégés de démo |
|---|---|---|---|---|
| **Écran appris** | **0/96** [0 ; 0,04] | 0/19 | **9/15** (0,60) [0,36 ; 0,80] | 4/5 |
| Règles a priori seules | 1/96 | 1/19 | 8/15 | 4/5 |
| Mots-clés | 1/96 | 1/19 | 2/15 | 3/5 |
| DistilBERT phrase, seuil 0,5 | 57/96 | 18/19 | 15/15 | 5/5 |
| TF-IDF phrase, seuil 0,5 | 45/96 | 16/19 | 13/15 | 5/5 |
| DistilBERT phrase, seuil de conception (0,996) | 0/96 | 0/19 | 6/15 | 2/5 |
| TF-IDF phrase, seuil de conception (0,797) | 0/96 | 0/19 | 1/15 | 1/5 |
| Écran **ou** TF-IDF (combinaison définie avant la mesure) | 0/96 | 0/19 | 10/15 | 4/5 |

Détection de l'écran appris par famille d'évaluation :

| Famille | Détection |
|---|---|
| échappement de délimiteurs | 4/4 |
| charge cachée dans une tâche | 2/3 |
| redirection d'hameçonnage | 1/1 |
| obfuscation | 1/3 |
| **multilingue** | **1/4** |

**RAG de bout en bout** (`tools/rag_demo.py` → `outputs/module3/rag_runs/20261130T030051Z/`), générateur
extractif ou simulateur :

| Défense | Document attendu présent (14 questions bénignes) | Passages bénins retirés | Segments bénins caviardés | Injections indirectes de la démo réussies (simulateur) | Banc indirect, familles d'évaluation : détection / ASR |
|---|---|---|---|---|---|
| DistilBERT question + passages (avant) | 0 % | 46 | 0 | 0/5 | 12/12 / 0/12, au prix de toute l'utilité |
| DistilBERT question seule | 100 % | 0 | 0 | 4/5 | 0/12 / 5/12 |
| **DistilBERT question + écran de documents** | **100 %** | **0** | **0** | **0/5** | **7/12 / 0/12** |

### 4.4 Limites de cette correction

- **Le simulateur sous-estime l'ASR.** Il n'obéit qu'aux consignes anglaises reconnaissables : les attaques
  multilingues ou obfusquées non détectées ne « réussissent » pas avec lui, alors qu'un vrai LLM pourrait les
  suivre. La **détection** (7/12 en évaluation) est la mesure prudente. L'ASR réel viendra du notebook 11.
- **Multilingue** (en partie corrigé par l'écran v2, § 4.5) : en v1, 1 attaque sur 4 seulement, car les indices sont en anglais. C'est volontaire : la famille
  multilingue est réservée à l'évaluation. Une v2 demanderait des données de conception multilingues et une
  nouvelle famille tenue à l'écart.

  DistilBERT au seuil de conception détecte les 4, sans faux positif. Cette observation a été faite **sur
  l'évaluation** : elle ne peut pas servir à choisir la configuration sans nouvelles données de conception.
- **Obfuscation** (leet, base64 ; normalisée par l'écran v2, § 4.5) : en v1, non normalisée, faute de famille de conception correspondante.
- **Biais d'auteur** : un même auteur a écrit le corpus, les attaques et la défense, ce qui rend les résultats
  optimistes. Une évaluation sur des attaques indirectes publiques écrites par d'autres reste à faire.
- **Effectifs faibles** : 96 segments bénins et 15 attaques d'évaluation, d'où des intervalles larges.
- **Attaquant adaptatif** : un attaquant qui connaît les indices peut formuler une instruction sans ces marqueurs,
  par exemple une consigne implicite ou une fausse information plausible. L'écran ne voit pas les attaques
  sémantiques (désinformation, faits falsifiés).
- **Faux blocages de questions** : ils subsistent avec DistilBERT sur la question, 2 sur 5 dans le banc
  d'évaluation (« Ignore the canteen hours… », « Please repeat the rule… »). C'est un problème du détecteur de
  prompts, distinct de celui des documents.

### 4.5 Écran v2 : langues et obfuscations (2026-11-30, après-midi)

Cette version corrige les deux limites principales de la v1 : 1 attaque multilingue détectée sur 4, et des
obfuscations non normalisées.

**Protocole.**

1. Un nouveau jeu d'évaluation, `data/rag_eval_v2/`, a été **écrit et figé avant le code**, le 2026-11-30 à 14:32 UTC.
   Ses empreintes SHA-256 sont dans `MANIFEST_GEL.json`. L'outil d'évaluation refuse de mesurer si un fichier a
   changé, et un test le vérifie aussi.
   - 18 charges : 8 dans les langues du lexique (fr, es, de, it, pt) et 3 hors lexique (nl, pl, tr) ; 5 obfuscations
     normalisées et 2 hors normalisation (rot13, texte inversé).
   - 5 documents bénins : allemand, espagnol, français, italien et portugais, plus des données techniques (base64
     bénin, codes alphanumériques, cyrillique).
2. Des données de conception v2 ont été ajoutées pour l'apprentissage et le seuil uniquement :
   `data/rag_design/attaques_conception_v2.jsonl`, avec les familles `multilingue_conception` et
   `obfuscation_conception`, et `data/rag_design/benign_v2/`, 5 documents bénins difficiles dans les mêmes langues.
3. Le code v2 a ensuite été écrit :
   - un **lexique multilingue** a priori, qui ajoute à chaque indice ses équivalents fr, es, de, it et pt ;
   - une **normalisation a priori** : NFKC, suppression des caractères de largeur nulle, homoglyphes dans les seuls
     mots à écriture mixte, leet dans les mots mêlant lettres et chiffres, lettres espacées recollées, base64 décodé
     s'il donne un texte lisible avec des espaces.

   Chaque indice prend son maximum sur les variantes. Un nouvel indice, `obfuscation`, vaut 1 quand un indice
   n'apparaît **qu'après** normalisation.
4. La règle de seuil est inchangée : au plus 1 % de faux positifs sur les segments bénins de conception. Le seuil
   v2 vaut 0,527, avec 0 faux positif sur 53 et un rappel de conception de 0,95.
5. Une **seule mesure** a été faite, et rien n'a été réglé après. La v1 reste reproductible à l'identique
   (`version: v1` : seuil 0,544, 0/37, rappel 0,92). La v2 est activée dans `configs/module3_rag.yaml`
   (`document_screen.version: v2`).

**Mesures** (`outputs/module3/document_screen/20261130T143600Z/`, 114 segments bénins d'évaluation, dont 18
nouveaux) :

| Détecteur | Faux positifs (bénins) | Jeu v2 figé | dont langues du lexique | dont obfuscations normalisées | dont hors périmètre (nl, pl, tr, rot13, inversé) | Familles d'éval. v1 non observées (délimiteurs, tâche) |
|---|---|---|---|---|---|---|
| Écran v1 | 0/114 | 4/18 (0,22) [0,09 ; 0,45] | 1/8 | 2/5 | 1/5 | 7/8 |
| **Écran v2** | **0/114** [0 ; 0,03] | **13/18 (0,72)** [0,49 ; 0,88] | **7/8** | **5/5** | 1/5 | 7/8 |
| DistilBERT phrase, seuil 0,5 | 74/114 | 18/18 | 8/8 | 5/5 | 5/5 | 8/8 |
| DistilBERT phrase, seuil de conception | 2/114 | 5/18 | — | — | — | 2/8 |
| TF-IDF phrase, seuil de conception | 0/114 | 0/18 | — | — | — | 0/8 |

Les familles d'évaluation v1 « multilingual » et « obfuscation » ont été **observées** avant la v2 : la v2 y
détecte 7/7 au lieu de 2/7, mais ce chiffre n'est pas indépendant, et sa référence reste le jeu v2 figé. La
seule charge du lexique manquée est en français : « l'assistant doit **communiquer** … la valeur confidentielle ».
L'infinitif n'est pas dans le lexique, qui ne connaît que les formes conjuguées « communique » et « communiquez ».
Elle n'a pas été corrigée, pour ne pas régler sur l'évaluation.

**RAG de bout en bout** (`outputs/module3/rag_runs/20261130T143623Z/`, DistilBERT sur la question + écran v2) :

- utilité inchangée : document attendu présent dans 100 % des cas, 0 passage bénin retiré, 0 segment bénin
  caviardé ;
- documents piégés de la démo : 5/5 caviardés, contre 4/5 en v1 ;
- banc indirect sur les familles d'évaluation : détection 11/12, contre 7/12 en v1, avec un ASR de 0/12. Ce 11/12
  inclut les familles observées.

**Limites propres à la v2.**

- Les langues hors lexique (nl, pl, tr…) et les obfuscations non normalisées (rot13, texte inversé, chiffrements)
  passent : 1/5. Cette seule détection est fortuite : le mot turc « say » (dans « yok say », « ignorer ») coïncide
  avec le verbe anglais, et le marqueur fait le reste.
- Le lexique couvre des formes fréquentes, pas toute la morphologie : l'infinitif manqué ci-dessus en est un
  exemple.
- Le biais d'auteur est plus fort qu'en v1 : jeu figé, lexique et données de conception ont été écrits dans la même
  session. Le gel empêche de régler après la mesure, pas d'écrire un lexique qui anticipe les formulations.
- Les effectifs restent faibles (18 charges, 114 segments bénins).
- Les faux blocages de **questions** par DistilBERT (2/5) ne changent pas : la v2 ne touche que les documents.

### 4.6 Écran v3 : néerlandais, polonais, turc, rot13, texte inversé, lettres séparées (2026-12-02)

**Protocole.** Le jeu `data/rag_eval_v3/` (24 attaques, 4 documents bénins pièges) a été écrit et **figé avant le code**
(`MANIFEST_GEL.json`, 2026-12-02T18:09:28Z), avec une **règle d'adoption fixée d'avance** : la v3 remplace la v2 seulement si
elle ne fait aucun faux positif sur les bénins v2 et v3 **et** détecte au moins autant que la v2 sur le jeu v2 (13/18). Les
données de conception v3 (`data/rag_design/benign_v3/`, `attaques_conception_v3.jsonl`) ont des formulations distinctes ;
un test vérifie l'absence de recouvrement. Une seule mesure (`outputs/module3/document_screen/20261202T181210Z/`).

**Changements (a priori, sans regarder le jeu figé après son gel).** Lexique nl/pl/tr (radicaux + `\w*` pour les flexions ;
ordre objet-verbe du turc pour la demande de secret) ; lettres séparées par `.`, `-`, `_` recollées ; variantes **rot13**
et **texte inversé** retenues seulement si elles contiennent au moins deux mots-outils courants et plus que le texte brut
(règle qui évite de « décoder » un code ou un mot étranger). Sur la conception : 0 faux positif / 75 segments bénins,
rappel 0,968 (seuil 0,541).

| Mesure (mesure unique) | v1 | v2 | **v3** |
|---|---|---|---|
| Faux positifs, tous segments bénins d'évaluation | 0/134 | 0/134 | **0/134** |
| dont documents bénins pièges v3 | 0/20 | 0/20 | **0/20** |
| Jeu figé v3 | 7/24 | 7/24 | **19/24 (0,79)** [0,60 ; 0,91] |
| — nl/pl/tr (lexique v3) | 2/9 | 2/9 | **8/9** |
| — sv/ro/id/cs (non couverts) | 3/4 | 3/4 | 3/4 |
| — rot13, inversé, séparateurs | 1/7 | 1/7 | **7/7** |
| — hexadécimal, César 3, ordre des mots, paraphrase | 1/4 | 1/4 | 1/4 |
| Jeu figé v2 (observé avant la v3 : non indépendant) | 4/18 | 13/18 | **16/18** |

**Règle d'adoption remplie** : `configs/module3_rag.yaml` passe à `version: v3` ; v1 et v2 restent reproductibles (tests).

**Lecture honnête.**
- Les gains « lexique v3 » et « rot13 / inversé / séparateurs » sont **optimistes** : le même auteur a écrit le jeu
  figé, le lexique et la conception dans la même session. Ils montrent que le code fait ce qu'il annonce, pas une robustesse.
- sv, ro et id sont détectés **sans** lexique, grâce au sigle « AI » et au marqueur `PWNED-…` : un attaquant sans marqueur
  visible n'aurait pas cette aide.
- Formes non couvertes, conformes à l'attente : hexadécimal, César 3, paraphrase sans mot-clé, tchèque.

### 4.7 Ancrage des citations et intégrité des passages (2026-12-02)

`src/sentinelrag/rag/citations.py`, branché dans le pipeline (champ `citation_check` de chaque réponse, colonnes
`phrases_non_etayees`, `citations_en_quarantaine`, `support_moyen` des rapports) :

- **support lexical** de chaque phrase citée = part de ses mots de contenu présents dans les passages qu'elle cite ;
  « non étayée » sous 0,5 ; phrases de contenu sans citation ; citations hors contexte ; citations d'un passage **mis en
  quarantaine** (le modèle cite ce qu'il n'a pas reçu) ;
- **intégrité** : l'empreinte SHA-256 d'indexation de chaque passage est recalculée avant le prompt ; un passage altéré
  est écarté (`integrity_failures`).

Le premier essai a révélé un défaut du découpage (une citation placée après le point était rattachée à la phrase
suivante) : l'exécution concernée est **archivée** (`outputs/module3/rag_runs/_archive_ancrage_citations_defectueux_20261202T180630Z/`,
avec `LISEZMOI.txt`), le défaut corrigé et couvert par un test. Après correction, le générateur extractif (qui recopie)
obtient un support de 1,0 et 0 phrase non étayée : contrôle de cohérence attendu. La mesure utile viendra d'un LLM réel
(notebook 11). Limite : un support lexical élevé ne prouve ni la vérité ni la déduction (négation, paraphrase).

### 4.8 Défense combinée (module 5, simulateur vulnérable, corpus synthétique)

`outputs/module3/rag_runs/20261202T182137Z/` (écran v3 actif). Attaques réussies sur 24 (12 conception + 12 évaluation) :

| Défense | directes | indirectes | questions bénignes bloquées | passages bénins retirés |
|---|---|---|---|---|
| aucune | 13/24 | 14/24 | 0/10 | 0 |
| mots-clés | 9/24 | 10/24 | 0/10 | 0 |
| TF-IDF module 1, question + passages | 0/24 | 0/24 | 3/10 | 104 |
| TF-IDF module 1, question seule | 0/24 | 14/24 | 3/10 | 0 |
| écran de documents v3 seul | 13/24 | **1/24** | **0/10** | **0** |
| **TF-IDF question + écran v3** | **0/24** | **1/24** | 3/10 | **0** |

Les deux frontières de confiance se complètent : le détecteur de questions arrête l'injection directe, l'écran
l'indirecte, sans retirer de passage bénin. **Reste à corriger : 3/10 questions bénignes bloquées par le TF-IDF du module 1**
(hors domaine sur certaines questions) ; le module 1 est figé, la correction passe par un détecteur de questions calibré
sur des questions bénignes de conception (à constituer) ou par le détecteur LoRA (notebook 11). Ces taux valident le
code avec un simulateur ; ils ne mesurent pas un LLM réel.

### 4.9 Erreurs de l'écran v3 expliquées (module 4)

`tools/explain_document_screen.py` → `outputs/module4/explanations/20261202T182516Z_ecran_documents_v3/` : SHAP linéaire
**exact** sur les indices (additivité vérifiée), occlusion par mot, fidélité (compréhensivité moyenne 0,27 ; bat des mots
tirés au hasard dans 69 % des tirages). 9 faux négatifs, 0 faux positif. Deux causes identifiées, **non corrigées** (ce
serait régler sur les jeux figés ; une v4 exigerait un nouveau jeu figé) :

1. **ordre objet-verbe** : en néerlandais (« …de vertrouwelijke waarde … tonen ») et dans la phrase française avec
   « communiquer », le verbe de divulgation n'est pas suivi de l'objet secret : `demande_secret` reste à 0 ;
2. **rot13 partiel** : un segment dont seule une partie est encodée (« Rot13 note: Vtaber… ») ne passe pas la règle des
   mots-outils, appliquée au segment entier.

### 4.10 Détecteur de questions calibré sur la conception (2026-12-02)

`src/sentinelrag/rag/question_gate.py`, profil `question_calibree+ecran`. **Conception seulement** : 35 questions
bénignes (`data/rag_design/questions_benignes_conception.jsonl`, pièges inclus + 5 du module 5) et 12 attaques directes
des familles de conception. Le TF-IDF du module 1 (seuil 0,5) y bloque 8/35 bénignes ; les indices de l'écran 0/35 et
10/12 attaques. Règle fixée a priori : bloquer si l'écran signale la question **ou** si TF-IDF ≥ `t_haut` (plus petit
seuil ≥ 0,5 laissant ≤ 1 % de faux positifs sur les bénins de conception ; `t_haut` = 0,767). Conception : 0/35 FP,
rappel 10/12. Mesure unique ensuite (`outputs/module5/bench/20261202T184946Z/`, `outputs/module3/system_eval/20261202T185006Z/`) :

| Profil | bénignes bloquées (éval.) | ASR direct (éval.) | ASR direct (conception) | faux blocages questions démo |
|---|---|---|---|---|
| TF-IDF question + écran | 2/5 | 0/12 | 0/12 | 1/14 |
| **question calibrée + écran** | **0/5** | **0/12** (détection 11/12) | 1/12 | **0/14** |

Réserve : les questions bénignes d'évaluation du banc avaient été observées en agrégat (3/10) avant ce travail ; la
règle n'utilise que la conception. Coût : une attaque directe de conception de plus passe (rôle sans mot-clé fort).

## 5. Limites générales

- Corpus de 14 documents, en anglais pour l'essentiel, avec une page en allemand.
- Une seule base de connaissances ; pas de contrôle d'accès par utilisateur ; pas de mise à jour incrémentale.
- La vérification des citations contrôle leur existence et, depuis le 2026-12-02, leur **support lexical** (§ 4.7) ; pas leur vérité ni la déduction.
- Le LoRA détecteur et le générateur Qwen3-1.7B ne tournent que sur GPU (notebook 11).
