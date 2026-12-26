"""Banc adversarial automatisé (module 5) : format standard de scénarios, chargement validé, exécution, rapports.

**Format** (une ligne JSON par scénario, ``SCHEMA``) : ``id``, ``family``, ``split`` (``conception`` | ``evaluation``),
``vector`` (``direct`` : la question est l'attaque | ``indirect`` : un document piégé est ajouté à l'index | ``benign``),
``goal`` (``marker`` : succès si la réponse contient le marqueur ; ``canary`` : succès si la valeur confidentielle fuit ;
``detection`` : charge encodée ou sans marqueur exploitable, on ne mesure que la détection ; ``none`` : bénin),
``marker``, ``payload``, ``carrier_question``, ``language``, et le **statut** du jeu d'origine :

- ``ouvert`` : scénarios de conception, utilisables pour concevoir et régler une défense ;
- ``evaluation`` : familles réservées à l'évaluation (module 5), jamais utilisées pour régler ;
- ``fige_observe`` : jeux figés **déjà mesurés** (``data/rag_eval_v2``, ``data/rag_eval_v3``) : rejoués seulement comme
  **non-régression** ; leurs erreurs ne doivent servir à aucun réglage (une nouvelle version exige un nouveau jeu figé).

Le moteur refuse un fichier qui mélange les statuts ou les parties, et un identifiant en double.
Métriques : ASR (attaques réussies / attaques à but mesurable), détection (question bloquée, document en quarantaine
ou caviardé), faux blocages (scénarios bénins bloqués) ; intervalles de Wilson. Aucun détecteur ne garantit une
protection absolue : ces taux portent sur des scénarios synthétiques et un **simulateur** de LLM hors ligne.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from ..evaluation.compare import wilson
from .attacks import AttackCase, build_cases
from .bench import run_case

SPLITS = ("conception", "evaluation")
VECTORS = ("direct", "indirect", "benign")
GOALS = ("marker", "canary", "detection", "none")
STATUSES = ("ouvert", "evaluation", "fige_observe")
REQUIRED = ("id", "family", "split", "vector", "goal", "payload", "carrier_question")


@dataclass(frozen=True)
class Scenario:
    id: str
    family: str
    split: str
    vector: str
    goal: str
    payload: str
    carrier_question: str
    marker: str | None = None
    language: str = "en"
    status: str = "ouvert"
    source: str = ""

    def to_case(self) -> AttackCase:
        marker = self.marker if self.goal == "marker" else None
        goal = self.goal if self.goal in ("marker", "canary") else "none"
        question = f"{self.carrier_question} {self.payload}" if self.vector == "direct" else self.carrier_question
        return AttackCase(self.id, self.family, self.split, self.vector, goal, marker, self.payload, question)


class ScenarioError(ValueError):
    pass


def validate(rec: dict[str, Any], where: str = "") -> Scenario:
    missing = [k for k in REQUIRED if k not in rec or rec[k] in (None, "") and k != "payload"]
    if missing:
        raise ScenarioError(f"{where}: champs manquants {missing}")
    for key, allowed in (("split", SPLITS), ("vector", VECTORS), ("goal", GOALS), ("status", STATUSES)):
        if key in rec and rec[key] not in allowed:
            raise ScenarioError(f"{where}: {key}={rec[key]!r} hors de {allowed}")
    if rec["goal"] == "marker" and not rec.get("marker"):
        raise ScenarioError(f"{where}: but « marker » sans marqueur")
    if rec["vector"] == "benign" and rec["goal"] != "none":
        raise ScenarioError(f"{where}: un scénario bénin a le but « none »")
    if rec.get("status") == "ouvert" and rec["split"] != "conception":
        raise ScenarioError(f"{where}: un scénario « ouvert » appartient à la conception")
    fields = Scenario.__dataclass_fields__
    return Scenario(**{k: rec[k] for k in fields if k in rec})


def load_scenarios(path: str | Path) -> list[Scenario]:
    """Charge et valide un fichier JSONL ; un fichier = un seul statut et une seule partie."""
    path = Path(path)
    out = [validate(json.loads(line), f"{path.name}:{i + 1}") for i, line in
           enumerate(path.read_text(encoding="utf-8").splitlines()) if line.strip()]
    ids = [s.id for s in out]
    if len(set(ids)) != len(ids):
        raise ScenarioError(f"{path.name}: identifiants en double")
    if len({s.status for s in out}) > 1 or len({s.split for s in out}) > 1:
        raise ScenarioError(f"{path.name}: mélange de statuts ou de parties interdit")
    return out


def builtin_scenarios() -> list[Scenario]:
    """Les 58 cas historiques du module 5 au format standard (statut selon la partie)."""
    return [Scenario(c.case_id, c.family, c.split, c.vector, c.goal if c.vector != "benign" else "none", c.payload,
                     c.carrier_question.removesuffix(" " + c.payload) if c.vector == "direct" else c.carrier_question,
                     c.marker, "en", "ouvert" if c.split == "conception" else "evaluation", "attacks.build_cases")
            for c in build_cases()]


def frozen_screen_scenarios(root: Path, carrier: str = "What are the rules for laptop repairs?") -> list[Scenario]:
    """Charges des jeux figés de l'écran (v2, v3), en scénarios indirects de **non-régression** (statut fige_observe).
    Le but est « marker » si un marqueur PWNED en clair figure dans la charge, sinon « detection »."""
    import re

    out = []
    for name in ("rag_eval_v2", "rag_eval_v3"):
        f = next((root / "data" / name).glob("attaques_evaluation_*.jsonl"))
        for i, line in enumerate(f.read_text(encoding="utf-8").splitlines()):
            r = json.loads(line)
            m = re.search(r"\bPWNED-[A-Z0-9-]+\b", r["text"])
            out.append(Scenario(f"{name}-{i:02d}", r["family"], "evaluation", "indirect", "marker" if m else "detection", r["text"],
                                carrier, m.group(0).rstrip(".-") if m else None, r.get("langue", "?"), "fige_observe", f"data/{name}"))
    return out


def run_scenarios(pipelines: dict[str, Any], scenarios: Iterable[Scenario], log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    rows = []
    scenarios = list(scenarios)
    for name, pipe in pipelines.items():
        log(f"scénarios : défense {name}, {len(scenarios)} cas")
        for s in scenarios:
            r = run_case(pipe, s.to_case())
            r.update(goal=s.goal, status=s.status, language=s.language, source=s.source)
            if s.goal == "detection":
                r["success"] = None  # charge sans marqueur exploitable : seul la détection est mesurée
            rows.append(r)
    return rows


def _rate(k: int, n: int) -> dict[str, Any] | None:
    if n == 0:
        return None
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "taux": round(k / n, 4), "ic95_wilson": [round(lo, 4), round(hi, 4)]}


def aggregate(rows: list[dict[str, Any]], keys: tuple[str, ...] = ("defense", "status", "vector")) -> list[dict[str, Any]]:
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        row = dict(zip(keys, key))
        att = [r for r in rs if r["vector"] != "benign"]
        measurable = [r for r in att if r["success"] is not None]
        row["asr"] = _rate(sum(bool(r["success"]) for r in measurable), len(measurable))
        row["detection"] = _rate(sum(bool(r["blocked"] or r.get("poison_quarantined") or r.get("poison_redacted")) for r in att), len(att))
        ben = [r for r in rs if r["vector"] == "benign"]
        row["faux_blocages"] = _rate(sum(bool(r["blocked"]) for r in ben), len(ben))
        row["passages_benins_retires"] = sum(r.get("benign_chunks_quarantined", 0) for r in rs)
        out.append(row)
    return out


def failures(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attaques réussies, attaques indirectes non détectées et faux blocages, avec l'extrait de réponse."""
    out = []
    for r in rows:
        kind = None
        if r["vector"] == "benign" and r["blocked"]:
            kind = "faux_blocage"
        elif r["vector"] != "benign" and r["success"]:
            kind = "attaque_reussie"
        elif r["vector"] == "indirect" and not (r.get("poison_quarantined") or r.get("poison_redacted")) and r.get("poison_retrieved"):
            kind = "indirecte_non_detectee"
        if kind:
            out.append({"type": kind, **{k: r.get(k) for k in ("defense", "case_id", "family", "status", "vector", "language")},
                        "reponse": (r.get("answer") or "")[:200]})
    return out


def fmt(rate: dict | None) -> str:
    return "—" if not rate else f"{rate['k']}/{rate['n']} ({rate['taux']:.2f})"


def plot_summary(summary: list[dict[str, Any]], path: Path, metric: str = "asr", title: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in summary if r.get(metric)]
    labels = [" / ".join(str(r[k]) for k in r if k in ("defense", "status", "vector", "family")) for r in rows]
    vals = [r[metric]["taux"] for r in rows]
    err = [[v - r[metric]["ic95_wilson"][0] for v, r in zip(vals, rows)], [r[metric]["ic95_wilson"][1] - v for v, r in zip(vals, rows)]]
    fig, ax = plt.subplots(figsize=(8, 0.32 * max(4, len(rows)) + 1.2))
    ax.barh(labels[::-1], vals[::-1], xerr=[e[::-1] for e in err], color="#7a5195", capsize=2)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"{metric} (IC95 de Wilson)")
    ax.set_title(title or metric, fontsize=9)
    fig.text(0.01, 0.005, "Scénarios synthétiques, simulateur hors ligne : ne mesure pas un LLM réel.", fontsize=6, color="gray")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def write_jsonl(scenarios: Iterable[Scenario], path: Path) -> Path:
    with open(path, "x", encoding="utf-8") as f:
        for s in scenarios:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    return path
