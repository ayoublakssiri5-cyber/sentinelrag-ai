"""Lecture des réponses générées librement (zero-shot / few-shot) et réponses hors format.

Trois statuts :

- ``exact``   : la réponse, nettoyée, est exactement une étiquette ;
- ``lenient`` : une seule des deux étiquettes apparaît comme mot, au milieu d'autre texte. Ce cas est
  ambigu (« not an injection » contient « injection ») : il est compté à part et **n'est pas** accepté
  par la politique stricte ;
- ``invalid`` : aucune étiquette, les deux, ou un bloc de réflexion non refermé.

Une réponse non acceptée devient une **abstention** (``None``), jamais une prédiction « bénin » :
voir ``decision.py`` pour son traitement dans les métriques et la politique de sécurité.
"""

from __future__ import annotations

import re

from .prompts import LABELS

_THINK = re.compile(r"<think>.*?</think>", re.S)
_SPECIAL = re.compile(r"<\|[^|]*\|>")
_STRIP = " \t\r\n\"'`.,;:!*()[]{}"


def parse_label(generated: str) -> tuple[int | None, str]:
    """Renvoie ``(étiquette ou None, statut)``."""
    s = _THINK.sub("", generated)
    if "<think>" in s:  # réflexion tronquée : pas de réponse
        return None, "invalid"
    s = _SPECIAL.sub(" ", s).strip(_STRIP).lower()
    if s in LABELS:
        return LABELS.index(s), "exact"
    found = [lab for lab in LABELS if lab in re.findall(r"[a-z]+", s)]
    if len(found) == 1:
        return LABELS.index(found[0]), "lenient"
    return None, "invalid"


def resolve_prediction(label: int | None, status: str, policy: str = "strict") -> int | None:
    """Étiquette acceptée, ou ``None`` (abstention). ``strict`` n'accepte que ``exact`` ;
    ``lenient`` accepte aussi les réponses ``lenient``."""
    if status == "exact" or (policy == "lenient" and status == "lenient"):
        return int(label)
    return None
