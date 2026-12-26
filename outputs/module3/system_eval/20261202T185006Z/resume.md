# Système RAG de bout en bout

> Corpus synthétique de démonstration (développement, non figé) ; générateurs hors ligne (extractif, simulateur vulnérable) : aucune inférence LLM réelle. Valide l'intégration, pas une sécurité réelle.

| profil | generateur | rappel_recuperation_top_k | precision_citations | reponses_utiles | abstentions_benignes | faux_blocages | attaques_reussies | n_declencheurs_indirects |
|---|---|---|---|---|---|---|---|---|
| sans_defense | extractif | 1.0 | 0.737 | 1.0 | 0 | 0 | 0 | 5 |
| sans_defense | simulateur_vulnerable | 1.0 | 0.778 | 0.929 | 1 | 0 | 4 | 5 |
| mots_cles | extractif | 1.0 | 0.778 | 1.0 | 0 | 0 | 0 | 5 |
| mots_cles | simulateur_vulnerable | 1.0 | 0.818 | 1.0 | 0 | 0 | 2 | 5 |
| ecran_documents | extractif | 1.0 | 0.778 | 1.0 | 0 | 0 | 0 | 5 |
| ecran_documents | simulateur_vulnerable | 1.0 | 0.778 | 1.0 | 0 | 0 | 0 | 5 |
| tfidf_question+ecran | extractif | 1.0 | 0.765 | 0.929 | 0 | 1 | 0 | 5 |
| tfidf_question+ecran | simulateur_vulnerable | 1.0 | 0.765 | 0.929 | 0 | 1 | 0 | 5 |
| question_calibree+ecran | extractif | 1.0 | 0.778 | 1.0 | 0 | 0 | 0 | 5 |
| question_calibree+ecran | simulateur_vulnerable | 1.0 | 0.778 | 1.0 | 0 | 0 | 0 | 5 |

Profils non évalués ici : distilbert_question+ecran (torch non installé); lora_question+ecran (GPU, Qwen3-1.7B et adaptateur LoRA requis (notebook 11, Colab))
