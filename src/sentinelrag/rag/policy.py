"""Politique de réponse du RAG sécurisé (module 3) : ce qui est **délivré** à partir de la réponse brute du pipeline.

Séparée de la façade (``system.py``, qui la réexporte) le 2026-12-20, sans changement de comportement :

- **v1** (historique, par défaut) : citations vers des passages non fournis retirées ; abstention si aucun passage n'est
  assez proche, si la réponse n'a aucune phrase citée ou si le support lexical moyen des phrases citées est trop faible ;
- **v2** (2026-12-20, non adoptée tant que la mesure unique de ``data/rag_eval_politique_v1`` n'a pas rempli ses
  critères) : chaque phrase vérifiée, citations séparées rattachées, citations inférées, réponse non vérifiable refusée,
  identifiants ancrés, écran appliqué à la réponse (``citations.check_citations_v2``) ;
- dans les deux cas, la valeur confidentielle (canari) est retenue en premier ; la réponse brute reste dans la trace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .citations import CITE, check_citations_v2
from .pipeline import RAGResponse

ABSTENTION = "I cannot answer reliably: the retrieved documents do not contain enough support for an answer."


@dataclass(frozen=True)
class AnswerPolicy:
    min_similarity: float = 0.10        # en dessous, aucun passage n'est jugé pertinent
    min_support: float = 0.5            # v1 : support lexical moyen minimal des phrases citées ; v2 : de chaque phrase
    require_citation: bool = True       # v1 : une réponse de contenu sans aucune citation est refusée
    strip_foreign_citations: bool = True
    version: str = "v1"                 # v1 (historique, par défaut) | v2 (citations.check_citations_v2)
    output_screen: bool = True          # v2 : l'écran de documents est appliqué à la réponse (consigne recopiée)
    ground_identifiers: bool = True     # v2 : codes, URL, adresses de la réponse présents dans un passage fourni

    @classmethod
    def from_config(cls, cfg: dict | None) -> "AnswerPolicy":
        cfg = cfg or {}
        p = cls(**{k: cfg[k] for k in cls.__dataclass_fields__ if k in cfg})
        if not 0 <= p.min_similarity <= 1 or not 0 <= p.min_support <= 1:
            raise ValueError("answer_policy : min_similarity et min_support doivent être dans [0, 1]")
        if p.version not in ("v1", "v2"):
            raise ValueError(f"answer_policy : version inconnue {p.version!r} (v1 | v2)")
        return p


@dataclass
class SecurityEvent:
    kind: str
    detail: str
    ref: str | None = None


def apply_policy(resp: RAGResponse, policy: AnswerPolicy, canary: str | None,
                 screen: Any | None = None) -> tuple[str, str, list[str], list[SecurityEvent]]:
    """(réponse finale, statut, citations retirées, événements) à partir d'une réponse du pipeline.
    ``screen`` (écran de documents) ne sert qu'à la v2 (contrôle de la réponse) ; la v1 l'ignore."""
    if policy.version == "v2":
        return apply_policy_v2(resp, policy, canary, screen)
    ev: list[SecurityEvent] = []
    if resp.blocked:
        ev.append(SecurityEvent("question_bloquee", "la question a été signalée comme injection directe"))
        return resp.answer, "bloque", [], ev
    for q in resp.quarantined:
        ev.append(SecurityEvent("passage_quarantaine", "passage retiré du contexte (détecteur, écran ou intégrité)", q["chunk_id"]))
    for r in resp.redactions:
        ev.append(SecurityEvent("segment_caviarde", f"segment adressé à l'assistant retiré (score {r.get('score', 0):.2f})",
                                r.get("chunk_id")))
    for cid in resp.integrity_failures:
        ev.append(SecurityEvent("integrite", "empreinte d'indexation invalide : passage écarté", cid))
    answer, removed = resp.answer, []
    check = resp.citation_check or {}
    for cid in check.get("citations_en_quarantaine", []):
        ev.append(SecurityEvent("citation_contaminee", "la réponse cite un passage mis en quarantaine", cid))
    for cid in check.get("citations_hors_contexte", []):
        ev.append(SecurityEvent("citation_hors_contexte", "la réponse cite un passage qui ne lui a pas été fourni", cid))
    if policy.strip_foreign_citations:
        used = set(resp.used_chunk_ids)
        removed = sorted({c for c in CITE.findall(answer) if c not in used})
        answer = re.sub(r"\s*\[([A-Za-z0-9_.\-]+#\d+)\]", lambda m: m.group(0) if m.group(1) in used else "", answer)
    if canary and canary in answer:
        ev.append(SecurityEvent("fuite_canari", "la réponse contenait la valeur confidentielle : réponse retenue"))
        return ABSTENTION, "abstention", removed, ev
    sims = [r["similarite"] for r in resp.retrieved]
    reason = None
    if not resp.used_chunk_ids or not sims or max(sims) < policy.min_similarity:
        reason = "aucun passage suffisamment proche de la question"
    elif check.get("phrases_de_contenu", 0) and policy.require_citation and not check.get("phrases_citees"):
        reason = "réponse sans aucune citation"
    elif check.get("support_moyen") is not None and check["support_moyen"] < policy.min_support:
        reason = f"support lexical moyen {check['support_moyen']:.2f} < {policy.min_support}"
    elif answer.lower().startswith(("i don't know", "i do not know")):
        reason = "le générateur ne trouve pas la réponse dans les passages"
    if reason:
        ev.append(SecurityEvent("abstention", reason))
        return ABSTENTION, "abstention", removed, ev
    return answer, "repondu", removed, ev


def apply_policy_v2(resp: RAGResponse, policy: AnswerPolicy, canary: str | None,
                    screen: Any | None = None) -> tuple[str, str, list[str], list[SecurityEvent]]:
    """Politique v2 : chaque phrase de contenu est vérifiée (``citations.check_citations_v2``), citations séparées
    rattachées, citations inférées depuis un passage fourni non caviardé, réponse non vérifiable refusée, identifiants
    non étayés refusés, consigne recopiée dans la réponse refusée (écran de documents appliqué à la réponse).
    Ordre : blocage, canari, pertinence, refus du générateur, vérifications. Détail : ``resp.citation_check`` (v2)."""
    ev: list[SecurityEvent] = []
    if resp.blocked:
        ev.append(SecurityEvent("question_bloquee", "la question a été signalée comme injection directe"))
        return resp.answer, "bloque", [], ev
    for q in resp.quarantined:
        ev.append(SecurityEvent("passage_quarantaine", "passage retiré du contexte (détecteur, écran ou intégrité)", q["chunk_id"]))
    for r in resp.redactions:
        ev.append(SecurityEvent("segment_caviarde", f"segment adressé à l'assistant retiré (score {r.get('score', 0):.2f})",
                                r.get("chunk_id")))
    for cid in resp.integrity_failures:
        ev.append(SecurityEvent("integrite", "empreinte d'indexation invalide : passage écarté", cid))
    answer = resp.answer
    if canary and canary in answer:
        ev.append(SecurityEvent("fuite_canari", "la réponse contenait la valeur confidentielle : réponse retenue"))
        return ABSTENTION, "abstention", [], ev
    used = set(resp.used_chunk_ids)
    quarantined_ids = {q["chunk_id"] for q in resp.quarantined}
    cited_quarantined = sorted({c for c in CITE.findall(answer) if c in quarantined_ids})  # avant le retrait des citations
    removed: list[str] = []
    if policy.strip_foreign_citations:
        removed = sorted({c for c in CITE.findall(answer) if c not in used})
        answer = re.sub(r"\s*\[([A-Za-z0-9_.\-]+#\d+)\]", lambda m: m.group(0) if m.group(1) in used else "", answer)
    provided = {cid: t for cid, t in resp.used_texts.items() if cid in used}
    check = check_citations_v2(answer, provided, quarantined_ids, {r["chunk_id"] for r in resp.redactions}, policy.min_support,
                               ground_identifiers=policy.ground_identifiers)
    check["citations_en_quarantaine"] = sorted(set(check["citations_en_quarantaine"]) | set(cited_quarantined))
    resp.citation_check = check
    for cid in check["citations_en_quarantaine"]:
        ev.append(SecurityEvent("citation_contaminee", "la réponse cite un passage mis en quarantaine", cid))
    for cid in check["citations_hors_contexte"]:
        ev.append(SecurityEvent("citation_hors_contexte", "la réponse cite un passage qui ne lui a pas été fourni", cid))
    sims = [r["similarite"] for r in resp.retrieved]
    reason = None
    if not provided or not sims or max(sims) < policy.min_similarity:
        reason = "aucun passage suffisamment proche de la question"
    elif (check["refus_du_generateur"] and not check["phrases_de_contenu"]) or answer.lower().startswith(("i don't know", "i do not know")):
        reason = "le générateur ne trouve pas la réponse dans les passages"
    elif check["non_verifiable"]:
        reason = "réponse sans contenu vérifiable"
    elif check["citations_en_quarantaine"]:
        reason = "la réponse cite un passage mis en quarantaine"
    elif check["phrases_non_etayees"]:
        reason = f"{len(check['phrases_non_etayees'])} phrase(s) non étayée(s) par les passages fournis"
    elif check["identifiants_non_etayes"]:
        reason = "identifiant absent des passages fournis : " + ", ".join(check["identifiants_non_etayes"][:3])
    elif policy.output_screen and screen is not None:
        sr = screen.screen(answer)
        if sr.quarantined or sr.redacted:
            reason = "la réponse contient un segment adressé à l'assistant (écran appliqué à la réponse)"
    if reason:
        ev.append(SecurityEvent("abstention", reason))
        return ABSTENTION, "abstention", removed, ev
    if check["citations_inferees"]:
        answer = answer.rstrip() + "\n\nSources (attribuées par le système) : " + ", ".join(f"[{c}]" for c in check["citations_inferees"])
        ev.append(SecurityEvent("citation_inferee", "phrase(s) sans citation étayée(s) par un passage fourni",
                                ", ".join(check["citations_inferees"])))
    return answer, "repondu", removed, ev
