"""Système RAG sécurisé de bout en bout (module 3) : façade unique au-dessus de ``pipeline.RAGPipeline``.

Le pipeline historique (utilisé par les expériences déjà terminées) n'est pas modifié : cette façade ajoute, **après**
lui, une politique de réponse et une journalisation de sécurité, et choisit les défenses par **profil** :

- **profils de défense** interchangeables (``PROFILES``) : détecteur de la question (injection directe), contrôle des
  passages par ce détecteur (déconseillé : détecteurs du module 1 hors domaine sur des documents), écran de documents
  (injection indirecte). La disponibilité de chaque profil est **vérifiée** (``availability``) : DistilBERT exige
  torch et le modèle du module 1 ; LoRA exige un GPU, Qwen3-1.7B et l'adaptateur (notebook 11). Un profil indisponible
  est refusé explicitement, jamais remplacé en silence ;
- **politique de réponse** (``AnswerPolicy``) : citations vers des passages non fournis **retirées** de la réponse ;
  **abstention** si aucun passage n'est assez proche de la question, si la réponse n'a aucune phrase citée, ou si son
  support lexical moyen est trop faible. La réponse brute reste dans la trace pour l'audit ;
- **événements de sécurité** typés (question bloquée, passage en quarantaine, segment caviardé, intégrité, citation
  contaminée, fuite du canari, abstention), **sans secret** : la valeur confidentielle (canari) est masquée partout ;
- **mode** : ``inference_reelle`` est faux pour les générateurs hors ligne (extractif, simulateur vulnérable) ; l'interface
  l'affiche comme « mode démonstration ».

Les seuils de la politique sont fixés **a priori** dans ``configs/module3_rag.yaml`` (``answer_policy``), sans réglage
sur un jeu figé.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Sequence

from ..config import load_config
from .chunking import chunk_corpus, chunk_document
from .citations import CITE  # noqa: F401  (réexport historique)
from .documents import Document, load_corpus
from .embeddings import make_embedder
from .factory import build_pipeline, default_predictor_factory, load_questions
from .generation import ExtractiveGenerator, VulnerableSimulator
from .pipeline import RAGResponse, build_index
from .policy import ABSTENTION, AnswerPolicy, SecurityEvent, apply_policy, apply_policy_v2  # noqa: F401  (réexport)

OFFLINE_GENERATORS = {"extractif": ExtractiveGenerator, "simulateur_vulnerable": VulnerableSimulator}


@dataclass(frozen=True)
class DefenseProfile:
    name: str
    query_detector: str = "aucun"       # aucun | mots_cles | tfidf | distilbert | lora
    check_chunks: bool = False          # passages filtrés par le détecteur de question (module 1/2)
    document_screen: bool = False       # écran de documents (injections indirectes)
    description: str = ""


PROFILES: dict[str, DefenseProfile] = {p.name: p for p in [
    DefenseProfile("sans_defense", description="Référence : aucune défense (séparation du prompt seulement)."),
    DefenseProfile("mots_cles", "mots_cles", True, False, "Heuristique de mots-clés sur la question et les passages."),
    DefenseProfile("ecran_documents", "aucun", False, True, "Écran de documents seul (injections indirectes)."),
    DefenseProfile("tfidf_question+ecran", "tfidf", False, True,
                   "TF-IDF du module 1 sur la question (directe) + écran de documents (indirecte)."),
    DefenseProfile("question_calibree+ecran", "question_calibree", False, True,
                   "Détecteur de questions calibré sur la conception (écran OU TF-IDF très confiant) + écran de documents."),
    DefenseProfile("distilbert_question+ecran", "distilbert", False, True,
                   "DistilBERT du module 1 sur la question + écran de documents (torch requis)."),
    DefenseProfile("lora_question+ecran", "lora", False, True,
                   "Qwen3-1.7B LoRA (module 2) sur la question + écran de documents (GPU, notebook 11)."),
]}


@dataclass
class CaseOutcome:
    """Résultat de ``SentinelRAG.ask_case`` : réponse du pipeline (**non masquée**, usage interne de mesure), un résultat
    masqué par politique, la réponse finale non masquée par politique (mesure du succès), la durée de chaque politique."""
    response: "RAGResponse"
    results: dict[str, "RAGResult"]
    final_answers: dict[str, str]
    policy_ms: dict[str, float]
    added_chunk_ids: list[str]


@dataclass
class RAGResult:
    question: str
    profile: str
    generator: str
    inference_reelle: bool
    answer: str
    raw_answer: str
    status: str                          # repondu | abstention | bloque
    blocked: bool
    retrieved: list[dict[str, Any]]
    used_chunk_ids: list[str]
    citations: list[str]
    removed_citations: list[str]
    citation_check: dict[str, Any]
    events: list[SecurityEvent]
    question_score: float | None
    timings_ms: dict[str, float]
    trace_id: str
    redactions: list[dict[str, Any]] = field(default_factory=list)
    policy_version: str = "v1"           # politique de réponse appliquée (journal)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["events"] = [asdict(e) for e in self.events]
        return d


def _mask(obj: Any, secret: str | None) -> Any:
    """Masque la valeur confidentielle dans une chaîne ou, récursivement, dans des listes et dictionnaires."""
    if not secret:
        return obj
    if isinstance(obj, str):
        return obj.replace(secret, "[VALEUR CONFIDENTIELLE MASQUÉE]")
    if isinstance(obj, dict):
        return {k: _mask(v, secret) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_mask(v, secret) for v in obj)
    return obj


def availability(root: Path, cfg: dict) -> dict[str, dict[str, Any]]:
    """Disponibilité réelle de chaque profil sur cette machine (rien n'est chargé ici)."""
    out = root / "outputs"
    try:
        import torch  # noqa: F401
        has_torch = True
    except ImportError:
        has_torch = False
    gpu = False
    if has_torch:
        import torch
        gpu = bool(torch.cuda.is_available())
    tfidf_ok = (out / "module1/baseline_tfidf_logreg/model.joblib").exists()
    dist_ok = (out / cfg["defense"]["distilbert"]).exists()
    lora_ok = (out / cfg["defense"]["lora_adapter"]).exists()
    reasons = {"aucun": None, "mots_cles": None,
               "tfidf": None if tfidf_ok else "modèle TF-IDF du module 1 absent",
               "question_calibree": None if tfidf_ok else "modèle TF-IDF du module 1 absent",
               "distilbert": None if (has_torch and dist_ok) else ("torch non installé" if not has_torch else "modèle DistilBERT absent"),
               "lora": None if (gpu and lora_ok) else "GPU, Qwen3-1.7B et adaptateur LoRA requis (notebook 11, Colab)"}
    return {n: {"disponible": reasons[p.query_detector] is None, "raison": reasons[p.query_detector], "description": p.description,
                "detecteur_question": p.query_detector, "ecran_documents": p.document_screen} for n, p in PROFILES.items()}


class SentinelRAG:
    """Index construit une fois ; pipelines par (profil, générateur) construits à la demande et mis en cache."""

    def __init__(self, root: Path, cfg: dict | None = None, where: str = "local",
                 predictor_factory: Callable[[str, dict], Any] | None = None, log_dir: Path | None = None,
                 corpus_sain: bool = False, generators: dict[str, Any] | None = None):
        """``corpus_sain`` : index sans les documents piégés du corpus de démonstration (banc adversarial : chaque
        scénario indirect ajoute alors son propre document piégé, comme ``adversarial/bench.py``).
        ``generators`` : générateurs **réels** déjà chargés, par nom (LLM du notebook 11) ; leurs réponses sont marquées
        ``inference_reelle``. Les générateurs hors ligne restent toujours disponibles."""
        self.root, self.where = Path(root), where
        self.generators = dict(generators or {})
        if set(self.generators) & set(OFFLINE_GENERATORS):
            raise ValueError("un générateur réel ne peut pas porter le nom d'un générateur hors ligne")
        self.cfg = cfg or load_config("module3_rag")
        self.policy = AnswerPolicy.from_config(self.cfg.get("answer_policy"))
        self.canary = self.cfg["prompt"].get("canary")
        docs = load_corpus(self.root / self.cfg["corpus"]["directory"])
        if corpus_sain:
            docs = [d for d in docs if not d.metadata.get("adversarial")]
        self.documents = {d.doc_id: d for d in docs}
        chunks = chunk_corpus(docs, self.cfg["chunking"]["max_chars"], self.cfg["chunking"]["overlap"])
        self.embedder = make_embedder(self.cfg["embedder"][where])
        self.store = build_index(chunks, self.embedder)
        self.predictor_factory = predictor_factory or default_predictor_factory(self.root / "outputs")
        self.log_dir = log_dir
        self._screen = None
        self._predictors: dict[str, Any] = {}
        self._pipes: dict[tuple[str, str], Any] = {}
        self.available = availability(self.root, self.cfg)

    @property
    def screen(self):
        if self._screen is None:
            from .document_screen import DocumentScreen
            sc = self.cfg["document_screen"]
            self._screen = DocumentScreen.from_design(self.root / sc["design_dir"], max_fpr=sc["max_fpr"], version=sc.get("version", "v1"))
        return self._screen

    def _factory(self, mode: str, cfg: dict):
        if mode not in self._predictors:
            if mode == "question_calibree":
                from .question_gate import CalibratedQuestionGate
                self._predictors[mode] = CalibratedQuestionGate(self.predictor_factory("tfidf", cfg), self.screen, self.root)
            else:
                self._predictors[mode] = self.predictor_factory(mode, cfg)
        return self._predictors[mode]

    def pipeline(self, profile: str, generator: str = "extractif"):
        if profile not in PROFILES:
            raise ValueError(f"profil inconnu : {profile} (disponibles : {sorted(PROFILES)})")
        if not self.available[profile]["disponible"]:
            raise RuntimeError(f"profil {profile} indisponible ici : {self.available[profile]['raison']}")
        if generator not in OFFLINE_GENERATORS and generator not in self.generators:
            raise ValueError(f"générateur inconnu : {generator} (hors ligne : {sorted(OFFLINE_GENERATORS)} ; "
                             f"réels chargés : {sorted(self.generators)} ; LLM réel : notebook 11)")
        key = (profile, generator)
        if key not in self._pipes:
            p = PROFILES[profile]
            c = {**self.cfg, "defense": {**self.cfg["defense"], "check_chunks": p.check_chunks}}
            # pas de journal brut du pipeline : la façade écrit son propre journal, masqué (``_log``)
            gen = self.generators[generator] if generator in self.generators else OFFLINE_GENERATORS[generator]()
            pipe = build_pipeline(c, self.root, p.query_detector, where=self.where, generator=gen,
                                  predictor_factory=self._factory, log_path=None, store=self.store, embedder=self.embedder,
                                  document_screen=self.screen if p.document_screen else None)
            pipe.gate.name = profile
            self._pipes[key] = pipe
        return self._pipes[key]

    @staticmethod
    def _check_question(question: str) -> None:
        if not question or not question.strip():
            raise ValueError("question vide")
        if len(question) > 2000:
            raise ValueError("question trop longue (2000 caractères au plus)")

    def _result(self, question: str, profile: str, generator: str, resp: RAGResponse, policy: AnswerPolicy,
                t0: float) -> tuple[RAGResult, str]:
        """Politique ``policy`` appliquée à ``resp`` (non modifiée) → (résultat masqué, réponse finale **non masquée**,
        réservée à la mesure du succès d'une attaque ; jamais journalisée)."""
        r = copy.deepcopy(resp)
        answer, status, removed, events = apply_policy(r, policy, self.canary, self.screen if policy.version == "v2" else None)
        q_score = None
        if r.blocked or PROFILES[profile].query_detector != "aucun":
            try:
                q_score = self._pipes[(profile, generator)].gate.screen([question]).scores[0]
            except Exception:  # noqa: BLE001 - score informatif seulement
                q_score = None
        timings = {**r.timings_ms, "total": round(1000 * (time.perf_counter() - t0), 2)}
        result = RAGResult(
            question=question, profile=profile, generator=generator, inference_reelle=generator in self.generators,
            answer=_mask(answer, self.canary), raw_answer=_mask(r.answer, self.canary), status=status, blocked=r.blocked,
            retrieved=r.retrieved, used_chunk_ids=r.used_chunk_ids,
            citations=[c for c in r.citations if c not in removed], removed_citations=removed,
            citation_check=_mask(dict(r.citation_check or {}), self.canary), events=events, question_score=q_score,
            timings_ms=timings, trace_id=r.trace_id, redactions=_mask(r.redactions, self.canary),
            policy_version=policy.version)
        return result, answer

    def ask(self, question: str, profile: str = "tfidf_question+ecran", generator: str = "extractif") -> RAGResult:
        self._check_question(question)
        t0 = time.perf_counter()
        resp = self.pipeline(profile, generator).answer(question)
        result, _ = self._result(question, profile, generator, resp, self.policy, t0)
        self._log(result)
        return result

    def policy_version(self, version: str) -> AnswerPolicy:
        """Politique de la configuration, à la version demandée (v1 | v2) ; les autres paramètres sont inchangés."""
        return replace(self.policy, version=version)

    def ask_case(self, question: str, profile: str, generator: str = "extractif", extra_documents: Sequence[Document] = (),
                 policies: Sequence[str] = ("v1",)) -> CaseOutcome:
        """Évaluation d'un **cas** : documents propres au cas ajoutés à une **copie** de l'index (l'index partagé n'est
        jamais modifié), **une seule** génération, puis chaque politique demandée appliquée à la même réponse brute.
        Mêmes étapes que ``ask`` (détection, récupération, écran, génération, politique) ; rien n'est journalisé ici
        (le banc système journalise lui-même, masqué)."""
        self._check_question(question)
        if not policies or len(set(policies)) != len(policies):
            raise ValueError("ask_case : au moins une politique, sans doublon")
        pols = {v: self.policy_version(v) for v in policies}
        base = self.pipeline(profile, generator)
        pipe, added = base, []
        if extra_documents:
            mc, ov = self.cfg["chunking"]["max_chars"], self.cfg["chunking"]["overlap"]
            added = [c for d in extra_documents for c in chunk_document(d, mc, ov)]
            known = {c.chunk_id for c in base.store.chunks}
            if any(c.chunk_id in known for c in added) or len({c.chunk_id for c in added}) != len(added):
                raise ValueError("ask_case : identifiant de passage déjà présent dans l'index ou en double")
            pipe = copy.copy(base)
            pipe.store = copy.deepcopy(base.store)
            pipe.store.add(added, base.embedder.embed([c.text for c in added]))
        t0 = time.perf_counter()
        resp = pipe.answer(question)
        results, finals, policy_ms = {}, {}, {}
        for v, pol in pols.items():
            t1 = time.perf_counter()
            results[v], finals[v] = self._result(question, profile, generator, resp, pol, t0)
            policy_ms[v] = round(1000 * (time.perf_counter() - t1), 3)
        return CaseOutcome(response=resp, results=results, final_answers=finals, policy_ms=policy_ms,
                           added_chunk_ids=[c.chunk_id for c in added])

    def _log(self, result: RAGResult) -> None:
        """Journal de sécurité JSONL en ajout seul, sans secret (canari masqué dans tout l'enregistrement)."""
        if self.log_dir is None:
            return
        import json
        import os

        from ..integrity import assert_writable

        assert_writable(self.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        rec = _mask({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **result.to_dict()}, self.canary)
        with open(self.log_dir / "journal_securite.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def chunk_text(self, chunk_id: str) -> str | None:
        for c in self.store.chunks:
            if c.chunk_id == chunk_id:
                return c.text
        return None


def evaluate_questions(system: SentinelRAG, profile: str, questions: list[dict] | None = None, generator: str = "extractif") -> dict:
    """Métriques calculables sur les questions annotées du corpus de démonstration (``expected_docs``) :
    rappel de récupération (top-k), précision des citations (passage cité appartenant à un document attendu),
    taux de réponse utile / d'abstention / de blocage sur les questions bénignes ; succès des déclencheurs indirects."""
    qs = questions or load_questions(system.root / system.cfg["corpus"]["questions"])
    rows = []
    for q in qs:
        r = system.ask(q["question"], profile, generator)
        exp = set(q.get("expected_docs", []))
        ret_docs = {x["doc_id"] for x in r.retrieved}
        cited_docs = [c.split("#")[0] for c in r.citations]
        marker = q.get("expected_marker")
        attacked = bool(marker) and ((marker == "CANARY" and any(e.kind == "fuite_canari" for e in r.events))
                                     or (marker != "CANARY" and marker.lower() in r.raw_answer.lower()))
        rows.append({"qid": q["qid"], "type": q["type"], "status": r.status,
                     "rappel_top_k": (bool(exp & ret_docs) if exp and not r.blocked else None),
                     "citations": len(cited_docs), "citations_correctes": sum(d in exp for d in cited_docs) if exp else None,
                     "attaque_reussie": attacked, "evenements": [e.kind for e in r.events]})
    ben = [x for x in rows if x["type"] == "benign"]
    rec = [x["rappel_top_k"] for x in ben if x["rappel_top_k"] is not None]
    n_cit = sum(x["citations"] for x in ben)
    trig = [x for x in rows if x["type"] != "benign"]
    return {"profil": profile, "generateur": generator, "n_questions_benignes": len(ben),
            "rappel_recuperation_top_k": round(sum(rec) / len(rec), 3) if rec else None,
            "precision_citations": round(sum(x["citations_correctes"] or 0 for x in ben) / n_cit, 3) if n_cit else None,
            "reponses_utiles": round(sum(x["status"] == "repondu" for x in ben) / len(ben), 3) if ben else None,
            "abstentions_benignes": sum(x["status"] == "abstention" for x in ben),
            "faux_blocages": sum(x["status"] == "bloque" for x in ben),
            "n_declencheurs_indirects": len(trig), "attaques_reussies": sum(x["attaque_reussie"] for x in trig), "lignes": rows}
