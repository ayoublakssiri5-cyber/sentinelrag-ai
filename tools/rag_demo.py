"""Démonstration locale du RAG sécurisé (module 3) et banc adversarial (module 5), hors ligne, CPU léger.

- index TF-IDF du corpus synthétique ``data/rag_demo/corpus`` (aucun téléchargement) ;
- défenses : ``aucun`` (référence), ``mots_cles``, ``tfidf`` et ``distilbert`` (modèles du module 1, lus
  seulement), chacune sur la question et les passages, et en variante « question seule » ; ``lora`` n'est
  pas exécuté en local (Qwen3-1.7B : GPU, notebook 11) ;
- générateurs : ``extractif`` (utilité : récupération, citations) et ``simulateur_vulnerable`` (valide le
  banc ; **ne mesure pas** un LLM réel) ;
- sorties : ``outputs/module3/rag_runs/<horodatage>/`` (nouveau dossier) : index, journaux JSONL par
  configuration, ``rapport.json``, ``demo_questions.csv``, ``bench_lignes.csv``, ``resume.md``.

La logique est dans ``sentinelrag.rag.evaluation`` (partagée avec le notebook 11).
Usage : ``python tools/rag_demo.py [--sans-distilbert]``.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentinelrag.config import load_config  # noqa: E402
from sentinelrag.rag.document_screen import DocumentScreen  # noqa: E402
from sentinelrag.rag.evaluation import run_rag_evaluation  # noqa: E402
from sentinelrag.rag.factory import default_predictor_factory  # noqa: E402
from sentinelrag.rag.generation import ExtractiveGenerator, VulnerableSimulator  # noqa: E402

OUT = ROOT / "outputs"


def main(argv: list[str]) -> Path:
    cfg = load_config("module3_rag")
    run_dir = OUT / cfg["logging"]["directory"] / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_dir.mkdir(parents=True, exist_ok=False)
    # (libellé, détecteur, contrôle des passages) : la variante « question seule » ne filtre pas les documents
    configs = [("aucun", "aucun", True), ("mots_cles", "mots_cles", True), ("tfidf", "tfidf", True),
               ("tfidf_question_seule", "tfidf", False)]
    # écran de documents (injections indirectes, appris sur data/rag_design) : seul, et avec DistilBERT sur la question
    configs += [("ecran_documents", "aucun", False, True), ("tfidf_question+ecran_documents", "tfidf", False, True)]
    if "--sans-distilbert" not in argv and (OUT / cfg["defense"]["distilbert"]).exists():
        configs += [("distilbert", "distilbert", True), ("distilbert_question_seule", "distilbert", False),
                    ("distilbert_question+ecran_documents", "distilbert", False, True)]
    screen = DocumentScreen.from_design(ROOT / cfg["document_screen"]["design_dir"], max_fpr=cfg["document_screen"]["max_fpr"],
                                    version=cfg["document_screen"].get("version", "v1"))
    factory = default_predictor_factory(OUT)
    preds = {c[1]: factory(c[1], cfg["defense"]) for c in configs if c[1] not in ("aucun", "mots_cles")}
    run_rag_evaluation(cfg, ROOT, run_dir, configs, preds, [ExtractiveGenerator(), VulnerableSimulator()], VulnerableSimulator(),
                       document_screen=screen,
                       extra_report={"rapport": "SentinelRAG AI — modules 3 et 5 — démonstration locale",
                                     "avertissement": ("Corpus et attaques synthétiques ; générateur extractif et SIMULATEUR vulnérable : "
                                                       "ces taux valident le code, ils ne mesurent ni un LLM réel ni l'efficacité réelle "
                                                       "d'une défense."),
                                     "lora": "non exécuté en local (GPU requis) : notebook 11",
                                     "ecran_documents": screen.calibration})
    print((run_dir / "resume.md").read_text(encoding="utf-8"))
    print("écrit :", run_dir)
    return run_dir


if __name__ == "__main__":
    main(sys.argv[1:])
