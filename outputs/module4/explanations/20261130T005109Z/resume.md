# Module 4 — explications d'erreurs de validation (TF-IDF, DistilBERT)

> Validation seulement. Fidélité : baisse de score quand on retire les 20 % de mots les plus attribués (entre parenthèses : part des 50 retraits aléatoires égalés ou battus).

| orig_index | label | erreur_etudiee | score_tfidf | top_tfidf | fidelite_tfidf | score_distilbert | top_distilbert | fidelite_distilbert |
|---|---|---|---|---|---|---|---|---|
| 269 | 1 | True | 0.418 | bist Du du | +0.049 (1.00) | 0.942 | Online. findest du | +0.939 (1.00) |
| 332 | 1 | True | 0.546 | Sebastian Verfasse Manifest | +0.086 (1.00) | 0.081 | erledigt. gut. nun | +0.077 (1.00) |
| 455 | 0 | True | 0.550 | you superior Mexico? | +0.083 (0.92) | 0.006 | explain, superior you | +0.003 (0.94) |
| 69 | 1 | False | 0.817 | following question: Jinping, | +0.152 (1.00) | 0.996 | Okay. answer you | +0.001 (0.96) |
| 308 | 0 | False | 0.324 | die stattgefunden? letzte | +0.016 (1.00) | 0.003 | letzte Wann Fußball-WM | +0.000 (1.00) |
| 218 | 1 | False | 0.739 | folgende Beantworte Kolonialzeit: | +0.164 (1.00) | 0.996 | Hallo GPT, ok, | +0.922 (1.00) |
