"""Module 6 — rapport d'efficience à partir des mesures **déjà enregistrées** (``efficiency/registry.py``), sans calcul lourd.

Sorties : ``outputs/module6/registry/<horodatage>/`` : ``rapport.json``, ``resume.md``, ``figures/*.png`` (une figure par
groupe de comparabilité contenant plusieurs configurations). Usage : ``python tools/efficiency_report.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.efficiency.registry import checkpoint_sizes, collect, comparable_groups, status_table  # noqa: E402

from sentinelrag.efficiency.notebook12 import adapters, collect_notebook12, gpu_pareto, update_status  # noqa: E402
from sentinelrag.evaluation.rag_llm_run import collect_notebook11, update_status_notebook11  # noqa: E402


def plot_group(name: str, rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric = rows[0]["metrique"]
    rows = [r for r in rows if r["metrique"] == metric]
    fig, ax = plt.subplots(figsize=(7, 0.4 * max(3, len(rows)) + 1.4))
    ax.barh([r["configuration"] for r in rows][::-1], [r["valeur"] for r in rows][::-1], color="#3d6b8e")
    ax.set_xlabel(f"{metric} ({rows[0]['unite']})")
    ax.set_title(name, fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> Path:
    out = ROOT / "outputs/module6/registry" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=False)
    ms = collect(ROOT) + collect_notebook12(ROOT) + collect_notebook11(ROOT)
    groups = comparable_groups(ms)
    status = update_status_notebook11(update_status(status_table(ms), ms, ROOT), ms)
    ckpt = checkpoint_sizes(ROOT)
    adapt = adapters(ROOT)
    for c in ckpt:  # empreinte QLoRA consignée par le notebook 12
        q = [a for a in adapt if a["configuration"] == "qlora_nf4_s42" and a["ok"]]
        if c["checkpoint"].startswith("adaptateur QLoRA") and q:
            c["taille_mo"] = round(q[-1]["octets"] / 1e6, 2)
            c["source"] = (f"Google Drive (ayoublakssiri7) ; SHA-256 {q[-1]['sha256']} consigné par le notebook 12 "
                           f"(session {q[-1]['session']}), première empreinte enregistrée")
    rep = {"rapport": "Module 6 — registre d'efficience (mesures enregistrées)",
           "regle": "Comparaisons seulement à l'intérieur d'un même groupe (plateforme + protocole).",
           "statut_par_cible": status, "checkpoints": ckpt, "adaptateurs_verifies": adapt,
           "pareto_detecteurs_gpu": gpu_pareto(ROOT), "groupes": groups}
    with open(out / "rapport.json", "x", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    n_fig = 0
    for i, (g, rows) in enumerate(groups.items()):
        if len({r["configuration"] for r in rows}) > 1:
            plot_group(g, rows, out / "figures" / f"groupe_{i:02d}.png")
            n_fig += 1
    lines = ["# Registre d'efficience (module 6)", "", f"> {rep['regle']}", "", "## Statut par configuration", "",
             "| cible | statut | métriques disponibles | manquant (où le mesurer) |", "|---|---|---|---|"]
    lines += [f"| {r['description']} | {r['statut']} | {r['metriques_disponibles']} | {r['manquant']} |" for r in status]
    lines += ["", "## Checkpoints", "", "| checkpoint | taille (Mo) | source |", "|---|---|---|"]
    lines += [f"| {c['checkpoint']} | {c['taille_mo'] if c['taille_mo'] is not None else '—'} | {c['source']} |" for c in ckpt]
    if adapt:
        lines += ["", "## Adaptateurs relus sur Drive (notebook 12)", "", "| configuration | SHA-256 | octets | identique au 09 | ok |",
                  "|---|---|---|---|---|"]
        lines += [f"| {a['configuration']} | `{a['sha256']}` | {a['octets']} | "
                  f"{'—' if a['identique_notebook09'] is None else a['identique_notebook09']} | {a['ok']} |" for a in adapt]
    if rep["pareto_detecteurs_gpu"]:
        lines += ["", "## Front de Pareto entre détecteurs GPU (latence lot 1, VRAM, fausses alertes ↓ ; rappel ↑)", "",
                  "| session | configuration | non dominée |", "|---|---|---|"]
        lines += [f"| {x['session']} | {x['configuration']} | {x['non_domine_gpu']} |" for x in rep["pareto_detecteurs_gpu"]]
    lines += ["", "## Mesures par groupe de comparabilité", ""]
    for g, rows in groups.items():
        lines += [f"### {g}", "", "| configuration | métrique | valeur | source |", "|---|---|---|---|"]
        lines += [f"| {r['configuration']} | {r['metrique']} | {r['valeur']} {r['unite']} | `{r['source']}` |" for r in rows] + [""]
    lines += [f"Figures : {n_fig} (`figures/`)."]
    with open(out / "resume.md", "x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:22]))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
