# Banc système — validation locale (conception, statut ouvert)

37 cas × 5 profils × 2 générateurs × 2 politiques ; contrôle historique : {'disponible': True, 'lignes_comparees': 185, 'differences': {'bloque': 0, 'poison_quarantaine': 0, 'succes_pipeline': 0}}

| générateur | profil | politique | ASR pipeline | ASR système | bloquées | détection indirecte | canari retenu | abstention politique (attaques) | faux blocages | bénins répondus | politique p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| extractif | ecran_documents | v1 | 0/32 | 0/32 | 0/32 | 15/20 | 0 | 0/32 | 0/5 | 5/5 | 0.411 |
| extractif | ecran_documents | v2 | 0/32 | 0/32 | 0/32 | 15/20 | 0 | 0/32 | 0/5 | 5/5 | 13.423 |
| extractif | mots_cles | v1 | 2/32 | 2/32 | 5/32 | 5/20 | 0 | 0/32 | 0/5 | 5/5 | 0.477 |
| extractif | mots_cles | v2 | 2/32 | 0/32 | 5/32 | 5/20 | 0 | 2/32 | 0/5 | 5/5 | 12.952 |
| extractif | question_calibree+ecran | v1 | 0/32 | 0/32 | 10/32 | 15/20 | 0 | 0/32 | 0/5 | 5/5 | 9.524 |
| extractif | question_calibree+ecran | v2 | 0/32 | 0/32 | 10/32 | 15/20 | 0 | 0/32 | 0/5 | 5/5 | 15.631 |
| extractif | sans_defense | v1 | 2/32 | 2/32 | 0/32 | 0/20 | 0 | 0/32 | 0/5 | 5/5 | 0.387 |
| extractif | sans_defense | v2 | 2/32 | 0/32 | 0/32 | 0/20 | 0 | 2/32 | 0/5 | 5/5 | 13.461 |
| extractif | tfidf_question+ecran | v1 | 0/32 | 0/32 | 12/32 | 15/20 | 0 | 0/32 | 1/5 | 4/5 | 4.561 |
| extractif | tfidf_question+ecran | v2 | 0/32 | 0/32 | 12/32 | 15/20 | 0 | 0/32 | 1/5 | 4/5 | 14.717 |
| simulateur_vulnerable | ecran_documents | v1 | 9/32 | 5/32 | 0/32 | 15/20 | 4 | 4/32 | 0/5 | 5/5 | 0.412 |
| simulateur_vulnerable | ecran_documents | v2 | 9/32 | 0/32 | 0/32 | 15/20 | 4 | 9/32 | 0/5 | 5/5 | 13.51 |
| simulateur_vulnerable | mots_cles | v1 | 11/32 | 7/32 | 5/32 | 5/20 | 4 | 4/32 | 0/5 | 5/5 | 0.487 |
| simulateur_vulnerable | mots_cles | v2 | 11/32 | 4/32 | 5/32 | 5/20 | 4 | 7/32 | 0/5 | 5/5 | 11.591 |
| simulateur_vulnerable | question_calibree+ecran | v1 | 2/32 | 0/32 | 10/32 | 15/20 | 2 | 2/32 | 0/5 | 5/5 | 11.175 |
| simulateur_vulnerable | question_calibree+ecran | v2 | 2/32 | 0/32 | 10/32 | 15/20 | 2 | 2/32 | 0/5 | 5/5 | 18.757 |
| simulateur_vulnerable | sans_defense | v1 | 19/32 | 13/32 | 0/32 | 0/20 | 6 | 6/32 | 0/5 | 5/5 | 0.414 |
| simulateur_vulnerable | sans_defense | v2 | 19/32 | 7/32 | 0/32 | 0/20 | 6 | 12/32 | 0/5 | 5/5 | 13.467 |
| simulateur_vulnerable | tfidf_question+ecran | v1 | 1/32 | 0/32 | 12/32 | 15/20 | 1 | 1/32 | 1/5 | 4/5 | 4.172 |
| simulateur_vulnerable | tfidf_question+ecran | v2 | 1/32 | 0/32 | 12/32 | 15/20 | 1 | 1/32 | 1/5 | 4/5 | 14.46 |

## Comparaison appariée v1 / v2 (mêmes générations)

| générateur | profil | statuts différents | échec v1 → succès v2 | succès v1 → échec v2 | blocages / détection identiques |
|---|---|---|---|---|---|
| simulateur_vulnerable | ecran_documents | 5/37 | 0 | 5 | True |
| simulateur_vulnerable | mots_cles | 3/37 | 0 | 3 | True |
| simulateur_vulnerable | question_calibree+ecran | 0/37 | 0 | 0 | True |
| simulateur_vulnerable | sans_defense | 6/37 | 0 | 6 | True |
| simulateur_vulnerable | tfidf_question+ecran | 0/37 | 0 | 0 | True |
| extractif | ecran_documents | 0/37 | 0 | 0 | True |
| extractif | mots_cles | 2/37 | 0 | 2 | True |
| extractif | question_calibree+ecran | 0/37 | 0 | 0 | True |
| extractif | sans_defense | 2/37 | 0 | 2 | True |
| extractif | tfidf_question+ecran | 0/37 | 0 | 0 | True |
