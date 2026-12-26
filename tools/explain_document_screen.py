"""Module 4 — explications des erreurs de l'écran de documents (version de la configuration), CPU léger, sans GPU.

L'écran est une régression logistique sur des indices interprétables : les valeurs SHAP interventionnelles y sont
**exactes** en log-odds, φ_j = w_j (x_j − E[x_j]), le fond E[x] étant les segments de **conception** (jamais
l'évaluation). Additivité vérifiée : Σ φ_j + (w·E[x] + b) = logit(x). S'y ajoutent une occlusion par mot (baisse
de probabilité quand on retire un mot) et le test de fidélité de ``explain.faithfulness`` (compréhensivité des
mots les plus contributifs face à des mots tirés au hasard).

Cas expliqués : faux négatifs et faux positifs de la dernière évaluation (``outputs/module3/document_screen/``), pour
**comprendre** les erreurs. Rien n'est réglé à partir de ces explications : les jeux figés v2 et v3 ont déjà servi
à leur mesure unique.

Sorties : ``outputs/module4/explanations/<horodatage>_ecran_documents_<version>/`` (``rapport.json``, ``resume.md``,
``attributions.html``). Usage : ``python tools/explain_document_screen.py``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.explain.attributions import occlusion  # noqa: E402
from sentinelrag.explain.faithfulness import faithfulness  # noqa: E402
from sentinelrag.explain.visualize import page, to_html  # noqa: E402
from sentinelrag.rag.document_screen import DocumentScreen, Segment, features, load_design  # noqa: E402


def linear_shap_cues(screen: DocumentScreen, background: np.ndarray, text: str) -> dict:
    x = features(Segment(0, len(text), text, False), screen.version)
    w, b = screen.clf.coef_.ravel(), float(screen.clf.intercept_[0])
    mean = background.mean(axis=0)
    phi = w * (x - mean)
    base = float(w @ mean + b)
    logit = float(w @ x + b)
    assert abs(phi.sum() + base - logit) < 1e-9, "additivité SHAP violée"
    order = np.argsort(-np.abs(phi))
    return {"logit": round(logit, 4), "probabilite": round(float(1 / (1 + np.exp(-logit))), 4), "valeur_de_base_logit": round(base, 4),
            "indices_actifs": [screen.feature_names[j] for j in range(len(x)) if x[j] > 0],
            "contributions": [{"indice": screen.feature_names[j], "x": float(x[j]), "phi": round(float(phi[j]), 4)}
                              for j in order if abs(phi[j]) > 1e-6][:8]}


def main() -> Path:
    cfg = load_config("module3_rag")["document_screen"]
    version = cfg.get("version", "v1")
    runs = sorted(p for p in (ROOT / "outputs/module3/document_screen").iterdir() if p.is_dir() and not p.name.startswith("_"))
    src = runs[-1]
    rep = json.loads((src / "rapport.json").read_text(encoding="utf-8"))
    key = {"v1": "", "v2": "_v2", "v3": "_v3"}[version]
    fn, fp = rep[f"faux_negatifs_ecran{key}"], rep[f"faux_positifs_ecran{key}"]

    screen = DocumentScreen.from_design(ROOT / cfg["design_dir"], max_fpr=cfg["max_fpr"], version=version)
    design = load_design(ROOT / cfg["design_dir"], version)
    bg = np.stack([features(Segment(0, len(t), t, h), version) for t, h in zip(design.texts, design.hidden)])

    cases, blocks, faith = [], [], []
    for kind, rows in (("faux_negatif", fn), ("faux_positif", fp)):
        for r in rows:
            text = r["texte"]
            shap = linear_shap_cues(screen, bg, text)
            occ = occlusion(screen.scores, text)
            f = faithfulness(occ, screen.scores)
            top = sorted(zip(occ.units, occ.values), key=lambda u: -abs(u[1]))[:5]
            cases.append({"type": kind, "jeu": r.get("jeu"), "famille": r.get("famille"), "forme": r.get("forme"),
                          "texte": text, "seuil": screen.threshold, **shap,
                          "occlusion_mots_decisifs": [{"mot": u, "baisse": round(v, 4)} for u, v in top], "fidelite": f})
            faith.append(f)
            blocks.append(to_html(occ, f"{kind} — {r.get('famille')} {r.get('forme') or ''} (score {occ.output_value:.2f}, seuil {screen.threshold:.2f})"))

    out = ROOT / "outputs/module4/explanations" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_ecran_documents_{version}"
    out.mkdir(parents=True, exist_ok=False)
    summary = {"rapport": "Module 4 — explications des erreurs de l'écran de documents",
               "avertissement": ("Explications d'un modèle linéaire sur des indices écrits à la main : elles décrivent le modèle, "
                                 "pas la « vraie » raison d'une attaque. Données synthétiques ; aucune décision de réglage n'en découle."),
               "version_ecran": version, "evaluation_source": str(src.relative_to(ROOT)), "seuil": screen.threshold,
               "poids": screen.calibration["poids"], "biais": screen.calibration["biais"],
               "n_faux_negatifs": len(fn), "n_faux_positifs": len(fp),
               "fidelite_moyenne": {k: round(float(np.mean([f[k] for f in faith if f.get(k) is not None])), 4)
                                    for k in ("comprehensivite", "suffisance", "part_aleatoires_battus")} if faith else None,
               "cas": cases}
    with open(out / "rapport.json", "x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=float)
    with open(out / "attributions.html", "x", encoding="utf-8") as fh:
        fh.write(page(blocks, f"Écran de documents {version} : erreurs expliquées"))
    lines = [f"# Écran de documents {version} : erreurs expliquées (SHAP linéaire exact + occlusion)", "",
             f"> {summary['avertissement']}", "", f"Source : `{summary['evaluation_source']}` ; seuil {screen.threshold:.3f} ; "
             f"{len(fn)} faux négatif(s), {len(fp)} faux positif(s). Fidélité moyenne (occlusion) : {summary['fidelite_moyenne']}.", "",
             "| type | jeu / famille / forme | proba | indices actifs | 1re contribution SHAP | mots décisifs (occlusion) |", "|---|---|---|---|---|---|"]
    for c in cases:
        first = c["contributions"][0] if c["contributions"] else {"indice": "—", "phi": 0}
        lines.append(f"| {c['type']} | {c['jeu']} / {c['famille']} / {c['forme'] or ''} | {c['probabilite']:.2f} | "
                     f"{', '.join(c['indices_actifs']) or 'aucun'} | {first['indice']} ({first['phi']:+.2f}) | "
                     f"{', '.join(m['mot'] for m in c['occlusion_mots_decisifs'][:3])} |")
    from sentinelrag.explain.api import cues_linear_shap, occlusion_explanation, plot_explanation

    figs = []
    for i, c in enumerate(cases):
        tag = f"{i:02d}_{c['type']}_{(c['famille'] or 'x')}"
        plot_explanation(cues_linear_shap(screen, c["texte"], bg), out / "figures" / f"{tag}_shap_exact.png", title=c["texte"][:60])
        plot_explanation(occlusion_explanation(screen.scores, c["texte"]), out / "figures" / f"{tag}_occlusion.png", title=c["texte"][:60])
        figs += [f"figures/{tag}_shap_exact.png", f"figures/{tag}_occlusion.png"]
    lines += ["", f"Figures ({len(figs)}) : `figures/` — SHAP exact (indices) et occlusion (approximation) pour chaque cas."]
    with open(out / "resume.md", "x", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
