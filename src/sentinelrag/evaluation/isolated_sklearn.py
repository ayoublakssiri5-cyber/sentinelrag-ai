"""Modèle scikit-learn picklé exécuté dans **sa** version de scikit-learn, isolée de l'environnement principal.

Problème (2026-12-03) : ``outputs/module1/baseline_tfidf_logreg/model.joblib`` a été picklé avec scikit-learn 1.9.1 ;
Colab fournit scikit-learn 1.6.1. Le chargement y produit des ``InconsistentVersionWarning`` puis ``predict_proba`` échoue
(``LogisticRegression`` sans attribut ``multi_class``). Le modèle n'est **pas** réentraîné : il est exécuté avec les
versions de son entraînement, sans modifier l'environnement du notebook (torch, transformers, peft, métriques des
expériences LoRA / QLoRA restent inchangés).

- ``prepare_env`` : installe les versions figées (``configs/module3_rag.yaml`` → ``defense.tfidf_environnement``) dans un
  dossier **séparé** (``pip install --target``), une seule fois ; un marqueur consigne les versions installées ;
- ``IsolatedSklearnPredictor`` : un sous-processus dédié (``python -s``, ce dossier en tête de ``sys.path``) vérifie les
  versions importées et l'empreinte SHA-256 du modèle **avant** chargement, refuse tout ``InconsistentVersionWarning``,
  puis renvoie les scores (avec la durée mesurée dans le sous-processus, sans le coût de communication) ;
- ``check_reference`` : compare les scores aux prédictions de référence enregistrées (validation du module 1) ; un écart
  bloque l'utilisation du modèle.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .predictors import Predictor

MARKER = "sentinelrag_environnement.json"

WORKER = r'''
import hashlib, json, sys, time, warnings
site_dir, model_path, sha256, expected = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])

def reply(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

try:
    import importlib, os
    found = {}
    for dist, mod in (("scikit-learn", "sklearn"), ("numpy", "numpy"), ("scipy", "scipy"), ("joblib", "joblib"),
                      ("threadpoolctl", "threadpoolctl")):
        m = importlib.import_module(mod)
        found[dist] = {"version": m.__version__, "fichier": getattr(m, "__file__", "")}
    bad = {d: (found[d]["version"], v) for d, v in expected.items() if d in found and found[d]["version"] != v}
    if site_dir and not os.path.abspath(found["scikit-learn"]["fichier"]).startswith(os.path.abspath(site_dir)):
        bad["scikit-learn (dossier)"] = (found["scikit-learn"]["fichier"], site_dir)
    if bad:
        raise RuntimeError("versions inattendues (trouvée, attendue) : " + json.dumps(bad))
    data = open(model_path, "rb").read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError("empreinte SHA-256 du modèle inattendue : chargement refusé")
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = joblib.load(model_path)
    try:
        import psutil
        rss = lambda: psutil.Process().memory_info().rss / 1e9
    except ImportError:
        rss = lambda: None
    reply({"pret": True, "versions": {d: f["version"] for d, f in found.items()}, "rss_gb": rss()})
except Exception as e:
    reply({"erreur": f"{type(e).__name__}: {e}"})
    sys.exit(1)

for line in sys.stdin:
    try:
        texts = json.loads(line)["texts"]
        t0 = time.perf_counter()
        scores = model.predict_proba(texts)[:, 1].tolist()
        reply({"scores": scores, "ms": 1000 * (time.perf_counter() - t0), "rss_gb": rss()})
    except Exception as e:
        reply({"erreur": f"{type(e).__name__}: {e}"})
'''


def pins(versions: dict[str, str]) -> list[str]:
    return [f"{k}=={v}" for k, v in versions.items()]


def prepare_env(site_dir: str | Path, versions: dict[str, str], python: str = sys.executable, log=print) -> dict[str, Any]:
    """Installe ``versions`` dans ``site_dir`` (dossier neuf), sans toucher à l'environnement principal.
    Un dossier déjà préparé avec les mêmes versions est réutilisé ; avec d'autres versions, il est refusé."""
    site_dir = Path(site_dir)
    marker = site_dir / MARKER
    if marker.exists():
        rec = json.loads(marker.read_text(encoding="utf-8"))
        if rec["versions"] != versions:
            raise RuntimeError(f"{site_dir} contient d'autres versions ({rec['versions']}) : choisir un autre dossier")
        log(f"environnement isolé déjà prêt : {site_dir}")
        return rec
    if site_dir.exists() and any(site_dir.iterdir()):
        raise RuntimeError(f"{site_dir} existe sans marqueur {MARKER} : choisir un dossier neuf")
    t0 = time.time()
    cmd = [python, "-m", "pip", "install", "--quiet", "--no-input", "--disable-pip-version-check", "--only-binary=:all:",
           "--target", str(site_dir), *pins(versions)]
    log("installation isolée : " + " ".join(pins(versions)))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("installation de l'environnement isolé échouée :\n" + (res.stderr or res.stdout)[-2000:])
    rec = {"versions": versions, "python": sys.version.split()[0], "duree_s": round(time.time() - t0, 1),
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    marker.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


class IsolatedSklearnPredictor(Predictor):
    """Même interface que ``TfidfPredictor`` ; le modèle vit dans un sous-processus aux versions de son entraînement.
    ``site_dir=None`` : versions de l'interpréteur courant (elles doivent alors être exactement ``versions``)."""

    name = "tfidf_logreg"

    def __init__(self, model_path: str | Path, sha256: str, versions: dict[str, str], site_dir: str | Path | None = None,
                 threshold: float = 0.5, python: str = sys.executable):
        super().__init__(threshold)
        self.model_path, self.sha256, self.versions = Path(model_path), sha256, dict(versions)
        self.site_dir, self.python = (Path(site_dir) if site_dir else None), python
        self._proc: subprocess.Popen | None = None
        self.info: dict[str, Any] = {}
        self.worker_ms: list[float] = []

    def _start(self) -> None:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env["PYTHONNOUSERSITE"] = "1"
        if self.site_dir:
            env["PYTHONPATH"] = str(self.site_dir)
        checked = {k: v for k, v in self.versions.items() if k in ("scikit-learn", "numpy", "scipy", "joblib", "threadpoolctl")}
        self._proc = subprocess.Popen(
            [self.python, "-s", "-c", WORKER, str(self.site_dir or ""), str(self.model_path), self.sha256, json.dumps(checked)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=env)
        first = self._read()
        if "erreur" in first:
            self.close()
            raise RuntimeError(f"modèle TF-IDF non chargé dans l'environnement isolé : {first['erreur']}")
        self.info = first

    def _read(self) -> dict[str, Any]:
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.poll() is not None else ""
            raise RuntimeError(f"sous-processus scikit-learn arrêté : {err[-1500:]}")
        return json.loads(line)

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        if self._proc is None:
            self._start()
        self._proc.stdin.write(json.dumps({"texts": list(texts)}) + "\n")
        self._proc.stdin.flush()
        r = self._read()
        if "erreur" in r:
            raise RuntimeError(f"prédiction TF-IDF isolée échouée : {r['erreur']}")
        self.worker_ms.append(r["ms"])
        self.info["rss_gb"] = r.get("rss_gb")
        return np.asarray(r["scores"], dtype=float)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                self._proc.kill()
            for stream in (self._proc.stdout, self._proc.stderr):
                stream.close()
            self._proc = None

    release = close

    def __del__(self):
        self.close()


def check_reference(predictor: Predictor, reference_csv: str | Path, tolerance: float = 1e-9) -> dict[str, Any]:
    """Scores et décisions comparés aux prédictions enregistrées (colonnes ``text``, ``score``, ``pred``) sur les mêmes
    textes. ``ok`` faux : le modèle ne doit pas être utilisé (mesures bloquées)."""
    import pandas as pd

    ref = pd.read_csv(reference_csv)
    s = np.asarray(predictor.scores(ref["text"].tolist()), dtype=float)
    diff = np.abs(s - ref["score"].to_numpy())
    dec = int(((s >= predictor.threshold).astype(int) != ref["pred"].to_numpy()).sum())
    return {"reference": Path(reference_csv).as_posix(), "n": int(len(ref)), "ecart_max_scores": float(diff.max()),
            "decisions_differentes": dec, "tolerance": tolerance, "ok": bool(diff.max() <= tolerance and dec == 0)}


def load_verified_tfidf(outputs: str | Path, defense_cfg: dict[str, Any], site_dir: str | Path | None = None,
                        threshold: float | None = None, prepare: bool = True) -> tuple[Predictor | None, dict[str, Any]]:
    """TF-IDF du module 1 chargé **vérifié** : SHA-256 attendu, sous-processus aux versions d'entraînement
    (``defense_cfg["tfidf_environnement"]``, environnement préparé dans ``site_dir`` si donné), puis scores de validation
    enregistrés reproduits (``defense_cfg["tfidf_reference"]``). Renvoie (prédicteur, état) ; prédicteur ``None`` =
    TF-IDF **bloqué** (raison dans l'état), jamais remplacé en silence. Même procédure que les notebooks 11 et 12
    (correctif scikit-learn du 2026-12-03), factorisée ici le 2026-12-20 pour le notebook 10."""
    import hashlib

    import sklearn

    outputs = Path(outputs)
    path = outputs / defense_cfg["tfidf_model"]
    etat: dict[str, Any] = {"fichier": defense_cfg["tfidf_model"], "present": path.exists(),
                            "versions_figees": defense_cfg["tfidf_environnement"],
                            "scikit_learn_environnement_principal": sklearn.__version__, "utilisable": False}
    if not path.exists():
        return None, {**etat, "raison": "modèle absent"}
    etat["sha256_ok"] = hashlib.sha256(path.read_bytes()).hexdigest() == defense_cfg["tfidf_sha256"]
    if not etat["sha256_ok"]:
        return None, {**etat, "raison": "empreinte SHA-256 inattendue : chargement refusé"}
    if site_dir is not None and prepare:
        etat["environnement_isole"] = {"dossier": str(site_dir), **prepare_env(site_dir, defense_cfg["tfidf_environnement"])}
    p = IsolatedSklearnPredictor(path, defense_cfg["tfidf_sha256"], defense_cfg["tfidf_environnement"], site_dir=site_dir,
                                 threshold=defense_cfg["threshold"] if threshold is None else threshold)
    try:
        etat["reference"] = check_reference(p, outputs / defense_cfg["tfidf_reference"])
        etat["versions_chargees"] = p.info.get("versions")
    except RuntimeError as e:
        p.close()
        return None, {**etat, "raison": str(e)}
    if not etat["reference"]["ok"]:
        p.close()
        return None, {**etat, "raison": "scores différents des prédictions de référence enregistrées : TF-IDF bloqué"}
    return p, {**etat, "utilisable": True}
