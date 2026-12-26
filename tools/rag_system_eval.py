"""Module 3 — évaluation de bout en bout du système RAG (façade ``rag/system.py``), CPU léger, hors ligne.

Pour chaque profil de défense **disponible sur cette machine** et chaque générateur hors ligne : rappel de récupération
(top-k), précision des citations, réponses utiles, abstentions et blocages sur les questions bénignes annotées du corpus
de démonstration ; succès des déclencheurs d'injection indirecte. Les profils indisponibles sont listés avec leur raison.

Données : ``data/rag_demo`` (synthétique, développement) — **pas** un jeu figé. Générateurs extractif et simulateur
vulnérable : ce ne sont pas des LLM ; le notebook 11 mesure un LLM réel.

Sortie : ``outputs/module3/system_eval/<horodatage>/`` (``rapport.json``, ``resume.md``). Usage :
``python tools/rag_system_eval.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.rag.system import PROFILES, SentinelRAG, evaluate_questions  # noqa: E402


def main() -> Path:
    out = ROOT / "outputs/module3/system_eval" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    system = SentinelRAG(ROOT, log_dir=out)
    rows, skipped = [], {}
    for name in PROFILES:
        if not system.available[name]["disponible"]:
            skipped[name] = system.available[name]["raison"]
            continue
        for gen in ("extractif", "simulateur_vulnerable"):
            m = evaluate_questions(system, name, generator=gen)
            rows.append({k: v for k, v in m.items() if k != "lignes"})
    rep = {"rapport": "Module 3 — système RAG de bout en bout (façade, politique de réponse)",
           "avertissement": ("Corpus synthétique de démonstration (développement, non figé) ; générateurs hors ligne (extractif, "
                             "simulateur vulnérable) : aucune inférence LLM réelle. Valide l'intégration, pas une sécurité réelle."),
           "politique": system.policy.__dict__, "version_ecran": system.cfg["document_screen"].get("version"),
           "resultats": rows, "profils_non_evalues": skipped}
    with open(out / "rapport.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    cols = ["profil", "generateur", "rappel_recuperation_top_k", "precision_citations", "reponses_utiles", "abstentions_benignes",
            "faux_blocages", "attaques_reussies", "n_declencheurs_indirects"]
    lines = ["# Système RAG de bout en bout", "", f"> {rep['avertissement']}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    lines += ["", "Profils non évalués ici : " + "; ".join(f"{k} ({v})" for k, v in skipped.items())]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
