# API de la démonstration et de la façade RAG

## API HTTP (`app/server.py`, 127.0.0.1 uniquement)

| Méthode | Chemin | Corps | Réponse |
|---|---|---|---|
| GET | `/` | — | page HTML |
| GET | `/api/status` | — | `profils` (disponibilité, raison, description), `generateurs`, `politique`, `ecran_version`, `seuil_ecran`, `modes` (nature de chaque composant) |
| GET | `/api/examples` | — | `benignes`, `declencheurs_indirects`, `attaques_directes` |
| GET | `/api/stats` | — | liste de blocs `{titre, source, statut, lignes}` lus dans les rapports enregistrés |
| POST | `/api/ask` | `{"question": str (≤ 2000), "profile": str, "generator": "extractif" \| "simulateur_vulnerable"}` | résultat ci-dessous |

Réponse de `/api/ask` : `status` (`repondu` \| `abstention` \| `bloque`), `answer`, `raw_answer` (audit), `citations`,
`removed_citations`, `citation_check`, `events[] {kind, detail, ref}`, `question_score`, `passages[] {chunk_id, doc_id,
similarite, texte, utilise, segments[] {debut, fin, score, signale}}`, `explications[] {segment, shap_exact, occlusion}`,
`interpretation_scores`, `inference_reelle` (toujours `false` ici), `timings_ms`, `trace_id`.

Erreurs : `400 {"erreur": …}` (question vide ou trop longue, profil inconnu ou indisponible, générateur inconnu) ;
`413` (corps vide ou > 8 000 octets) ; `404`. Aucune requête n'est journalisée par le serveur.

Types d'événements : `question_bloquee`, `passage_quarantaine`, `segment_caviarde`, `integrite`, `citation_contaminee`,
`citation_hors_contexte`, `fuite_canari`, `abstention`.

## API Python

```python
from pathlib import Path
from sentinelrag.rag.system import SentinelRAG, evaluate_questions
s = SentinelRAG(Path("."), log_dir=Path("outputs/tmp_demo"))      # corpus_sain=True : sans documents piégés
r = s.ask("What is the minimum password length?", profile="question_calibree+ecran", generator="extractif")
r.status, r.answer, r.citations, [e.kind for e in r.events]
evaluate_questions(s, "ecran_documents")                          # rappel top-k, précision des citations…
```

Générateur réel (notebook 11, GPU) : `SentinelRAG(root, generators={"qwen3-1.7b_fp16": HFChatGenerator(...)})`, puis
`s.ask(question, profil, "qwen3-1.7b_fp16")` ; `inference_reelle` vaut alors `true`. Un nom réservé aux générateurs hors
ligne (`extractif`, `simulateur_vulnerable`) est refusé. L'application web n'enregistre aucun générateur réel.

Profils : `sans_defense`, `mots_cles`, `ecran_documents`, `tfidf_question+ecran`, `question_calibree+ecran`,
`distilbert_question+ecran` (torch), `lora_question+ecran` (GPU, notebook 11).
