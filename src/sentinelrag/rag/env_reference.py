"""Empreinte des composants du RAG **réajustés à chaque exécution** avec la version de scikit-learn de l'environnement
(écran de documents : régression logistique ; plongeur TF-IDF ; seuil ``t_haut`` du détecteur de questions calibré).

La référence est calculée en local avec les versions d'entraînement (``tools/make_environment_reference.py`` →
``data/references_environnement/reference_rag_sklearn.json``) ; le notebook 11 recalcule l'empreinte sur Colab et
**bloque** si elle diffère : les mesures du LLM réel ne sont alors pas comparables aux mesures locales.
Données utilisées : conception du RAG et questions annotées de démonstration (aucun jeu protégé).
"""

from __future__ import annotations

from typing import Any


def fingerprint(system) -> dict[str, Any]:
    """``system`` : ``SentinelRAG`` (corpus complet) ; le détecteur TF-IDF est celui de sa fabrique de prédicteurs."""
    from .factory import load_questions

    sc = system.screen
    try:
        t_haut = system._factory("question_calibree", system.cfg["defense"]).t_haut
    except RuntimeError:  # TF-IDF bloqué : profils correspondants exclus, t_haut non comparé
        t_haut = None
    pipe = system.pipeline("sans_defense", "extractif")
    retrieval = {}
    for q in load_questions(system.root / system.cfg["corpus"]["questions"]):
        r = pipe.answer(q["question"])
        retrieval[q["qid"]] = [[x["chunk_id"], x["similarite"]] for x in r.retrieved]
    return {"ecran": {"version": sc.version, "seuil": sc.threshold, "biais": sc.calibration["biais"], "poids": sc.calibration["poids"]},
            "detecteur_questions": {"t_haut": t_haut},
            "plongeur": dict(system.embedder.identity), "recuperation_top_k": retrieval}


def compare(ref: dict[str, Any], cur: dict[str, Any], tol: float = 1e-9) -> dict[str, Any]:
    e_ref, e_cur = ref["ecran"], cur["ecran"]
    ecarts = {
        "ecran_seuil": abs(e_ref["seuil"] - e_cur["seuil"]),
        "ecran_biais": abs(e_ref["biais"] - e_cur["biais"]),
        "ecran_poids_max": max(abs(e_ref["poids"][k] - e_cur["poids"].get(k, float("inf"))) for k in e_ref["poids"]),
    }
    if cur["detecteur_questions"]["t_haut"] is not None:
        ecarts["t_haut"] = abs(ref["detecteur_questions"]["t_haut"] - cur["detecteur_questions"]["t_haut"])
    diff_ret = sorted(q for q in ref["recuperation_top_k"]
                      if [c for c, _ in ref["recuperation_top_k"][q]] != [c for c, _ in cur["recuperation_top_k"].get(q, [])]
                      or any(abs(a[1] - b[1]) > 1e-4 for a, b in zip(ref["recuperation_top_k"][q], cur["recuperation_top_k"].get(q, []))))
    ok = (all(v <= tol for v in ecarts.values()) and not diff_ret and e_ref["version"] == e_cur["version"]
          and ref["plongeur"].get("fitted_on") == cur["plongeur"].get("fitted_on"))
    return {"ok": ok, "tolerance": tol, "ecarts": ecarts, "questions_recuperation_differente": diff_ret}
