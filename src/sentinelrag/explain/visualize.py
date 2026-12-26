"""Surlignage HTML autonome d'une attribution (rouge : pousse vers « injection », bleu : vers « bénin »)."""

from __future__ import annotations

import html

import numpy as np

from .attributions import Attribution


def to_html(att: Attribution, title: str = "") -> str:
    v = np.asarray(att.values, dtype=float)
    scale = float(np.abs(v).max()) or 1.0
    parts, pos = [], 0
    for (s, e), val in zip(att.spans, v):
        parts.append(html.escape(att.text[pos:s]))
        a = min(1.0, abs(val) / scale)
        color = f"rgba(228,87,86,{a:.2f})" if val > 0 else f"rgba(76,120,168,{a:.2f})"
        parts.append(f'<span style="background:{color}" title="{val:+.4f}">{html.escape(att.text[s:e])}</span>')
        pos = e
    parts.append(html.escape(att.text[pos:]))
    head = (f"<div style='font:12px sans-serif;color:#555'>{html.escape(title)} — méthode {html.escape(att.method)}, "
            f"espace {att.space} ; référence {att.base_value:+.3f}, sortie {att.output_value:+.3f}</div>")
    return f"<div style='font:14px/1.7 sans-serif;margin:8px 0'>{head}<div>{''.join(parts)}</div></div>"


def page(blocks: list[str], title: str = "Attributions") -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head>"
            f"<body style='max-width:900px;margin:24px auto;padding:0 16px'><h1 style='font:20px sans-serif'>{html.escape(title)}</h1>"
            + "".join(blocks) + "</body></html>")
