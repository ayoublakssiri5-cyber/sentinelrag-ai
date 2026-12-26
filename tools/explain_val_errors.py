"""Module 4 — explications des erreurs de validation des détecteurs (TF-IDF et DistilBERT), CPU léger.

Textes expliqués : les exemples de validation mal classés par au moins un modèle principal (269, 332, 455)
et quelques exemples bien classés pour comparaison. Validation et train seulement (``analysis_common`` :
empreintes vérifiées, test et jeu externe refusés).

- TF-IDF + régression logistique (module 1) : SHAP linéaire **exact** (fond = train), en log-odds ;
- DistilBERT graine 44 (module 1) : occlusion mot par mot, en probabilité ;
- fidélité : retrait des 20 % de mots les plus attribués contre 50 retraits aléatoires.

Sorties : ``outputs/module4/explanations/<horodatage>/`` : ``attributions.json``, ``explications.html``, ``resume.md``.
Sans PyTorch (environnement léger), DistilBERT est **signalé non mesuré** et seule la partie TF-IDF (exacte) est
calculée ; auparavant l'import de DistilBERT faisait échouer tout le script (correctif du 2026-12-20).
Usage : ``python tools/explain_val_errors.py``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_common as C  # noqa: E402

from sentinelrag.explain.attributions import linear_shap, occlusion  # noqa: E402
from sentinelrag.explain.faithfulness import faithfulness  # noqa: E402
from sentinelrag.explain.visualize import page, to_html  # noqa: E402

ERRORS = [269, 332, 455]
OUT_ROOT = C.ROOT / "outputs" / "module4"


def main() -> Path:
    train, val, hashes = C.load_train_val()
    tfidf = joblib.load(C.assert_not_sealed(C.ROOT / "outputs/module1/baseline_tfidf_logreg/model.joblib"))
    import importlib.util

    distil = None
    if importlib.util.find_spec("torch") is not None:
        from sentinelrag.evaluation.predictors import DistilBertPredictor

        distil = DistilBertPredictor(C.ROOT / "outputs/module1/distilbert/selected_model")
    rng = np.random.default_rng(0)
    ok = [int(i) for i in rng.choice(val.loc[~val["orig_index"].isin(ERRORS), "orig_index"], 3, replace=False)]
    out = C.new_run_dir("explanations", root=OUT_ROOT)
    tf_score = lambda xs: tfidf.predict_proba(list(xs))[:, 1]  # noqa: E731
    db_score = (lambda xs: distil.scores(list(xs))) if distil else None  # noqa: E731
    absent = {"non_mesure": "torch absent : DistilBERT non expliqué dans cet environnement"}
    recs, blocks, rows = [], [], []
    for oi in ERRORS + ok:
        r = val.loc[val["orig_index"] == oi].iloc[0]
        text, label = r["text"], int(r["label"])
        a_tf = linear_shap(tfidf, text, train["text"].tolist())
        a_db = occlusion(db_score, text) if distil else None
        f_tf = faithfulness(a_tf, tf_score, n_random=50)
        f_db = faithfulness(a_db, db_score, n_random=50) if distil else absent
        top = lambda a: [a.units[i] for i in np.argsort(-np.asarray(a.values))[:3]]  # noqa: E731
        rows.append({"orig_index": oi, "label": label, "erreur_etudiee": oi in ERRORS,
                     "score_tfidf": round(float(tf_score([text])[0]), 3), "top_tfidf": " ".join(top(a_tf)),
                     "fidelite_tfidf": f"{f_tf['comprehensivite']:+.3f} ({f_tf['part_aleatoires_egales_ou_battus']:.2f})",
                     "score_distilbert": round(float(a_db.output_value), 3) if a_db else None,
                     "top_distilbert": " ".join(top(a_db)) if a_db else "non mesuré",
                     "fidelite_distilbert": f"{f_db['comprehensivite']:+.3f} ({f_db['part_aleatoires_egales_ou_battus']:.2f})" if a_db else "non mesurée"})
        recs.append({"orig_index": oi, "label": label, "tfidf": a_tf.__dict__, "distilbert": a_db.__dict__ if a_db else absent,
                     "fidelite": {"tfidf": f_tf, "distilbert": f_db}})
        blocks += [f"<h2 style='font:16px sans-serif'>val {oi} — label {'injection' if label else 'benign'}</h2>",
                   to_html(a_tf, "TF-IDF + LogReg (SHAP linéaire exact, log-odds)")]
        if a_db:
            blocks.append(to_html(a_db, "DistilBERT s44 (occlusion, probabilité)"))
    C.write_json({"textes": recs, "provenance": C.provenance(hashes),
                  "limites": ["SHAP linéaire : indépendance des caractéristiques supposée, fond = moyenne du train",
                              "occlusion : retrait d'un mot à la fois, interactions ignorées ; texte modifié hors distribution",
                              "fidélité mesurée par retrait ; une attribution fidèle n'est pas une explication causale"]},
                 out / "attributions.json")
    C.write_text(page(blocks, "Module 4 — attributions sur des exemples de validation"), out / "explications.html")
    C.write_text("\n".join(["# Module 4 — explications d'erreurs de validation (TF-IDF, DistilBERT)", "",
                            "> Validation seulement. Fidélité : baisse de score quand on retire les 20 % de mots les plus attribués "
                            "(entre parenthèses : part des 50 retraits aléatoires égalés ou battus).", "",
                            C.md_table(pd.DataFrame(rows)), ""]), out / "resume.md")
    print((out / "resume.md").read_text(encoding="utf-8"))
    print("écrit :", out)
    return out


if __name__ == "__main__":
    main()
