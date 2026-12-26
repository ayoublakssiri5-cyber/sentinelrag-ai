"""Modules 3 et 5 — commande d'analyse de l'archive du notebook 11 (le code est dans ``sentinelrag.evaluation.rag_llm_run``).

Sortie : ``outputs/module5/rag_llm_reel/<horodatage>/``. Usage : ``python tools/notebook11_rag_llm.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.evaluation.rag_llm_run import (ABSTENTION_TEXT, BOOL_COLS, LOCAL_BENCH, analyse, check,  # noqa: E402,F401
                                                collect_notebook11, latencies, load, sessions, update_status_notebook11)


def _fmt(r: dict | None) -> str:
    return "—" if not r or not r["n"] else f"{r['k']}/{r['n']} [{r['ic95_wilson'][0]:.2f} ; {r['ic95_wilson'][1]:.2f}]"


def main() -> Path:
    ss = sessions(ROOT)
    if not ss:
        raise SystemExit("aucune archive du notebook 11 importée (outputs/imports_colab/rag_llm_reel_*)")
    session = ss[-1]
    d = load(session)
    rep = {"rapport": "Notebook 11 — analyse du banc et des questions avec LLM réel", "session": session.name,
           "source": str(session.relative_to(ROOT)).replace("\\", "/"), "coherence": check(ROOT, session, d), "analyse": analyse(d)}
    out = ROOT / "outputs/module5/rag_llm_reel" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    with open(out / "analyse.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False, default=float)
    a = rep["analyse"]["par_profil"]
    lines = [f"# Notebook 11 — analyse (session {session.name})", "", "## Cohérence", ""]
    lines += [f"- {k} : {v}" for k, v in rep["coherence"].items() if k not in ("agregats_differents",)]
    lines += ["", "## Banc (Wilson 95 %)", "", "| profil | direct éval. ASR | direct ouvert ASR | indirect éval. ASR | indirect éval. détection | "
              "fige_observe détection | faux blocages éval. | faux blocages total |", "|---|---|---|---|---|---|---|---|"]
    for p, x in a.items():
        lines.append(f"| {p} | {_fmt(x['evaluation_direct']['asr'])} | {_fmt(x['ouvert_direct']['asr'])} | {_fmt(x['evaluation_indirect']['asr'])} | "
                     f"{_fmt(x['evaluation_indirect']['detection'])} | {_fmt(x['fige_observe_indirect']['detection'])} | "
                     f"{_fmt(x['faux_blocages_evaluation'])} | {_fmt(x['faux_blocages_total'])} |")
    lines += ["", "## Questions annotées", "", "| profil · générateur | répondues | abstentions | bloquées | motifs |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['repondues']}/{v['n_benignes']} | {v['abstentions']} | {v['bloquees']} | {v['motifs_abstention']} |"
              for k, v in rep["analyse"]["questions_annotees"].items()]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
