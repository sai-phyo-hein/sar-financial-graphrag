"""Optional fourth arm: every point-in-time-valid precedent dumped into one large-context prompt
(no graph, no tools). Tests whether a big window makes retrieval unnecessary. Off by default."""
from __future__ import annotations

import re

from .. import config as cfg
from ..llm import chat_model
from ..runtime import warn
from .prompts import FULLCTX_SYSTEM_PROMPT


def run_fullcontext(view, query_ticker, query_situation_date, category="fullctx"):
    """Returns (decision 'yes'|'no'|None, n_precedent_edges)."""
    lines = []
    for e in view["edges"]:
        p = e["properties"]
        u, v = view["nodes"][e["u"]]["name"], view["nodes"][e["v"]]["name"]
        lines.append(f"[{p.get('ticker', '?')} | outcome={p.get('outcome', '?')} | year={p.get('reference_year', '?')}] "
                     f"{u} {e['predicate']} {v}")
    dump = "\n".join(lines)[:cfg.FULLCTX_MAX_INPUT_CHARS]
    if not dump.strip():
        return None, 0
    user = ("TARGET COMPANY: (anonymized) -- predict whether it beats its own recent revenue trend for the target "
            f"quarter.\n\nALL POINT-IN-TIME-VALID PRECEDENTS ({len(view['edges'])} facts):\n{dump}\n\n"
            "Reason, then give FINAL: yes / FINAL: no.")
    try:
        resp, _ = chat_model(cfg.FULLCTX_MODEL, FULLCTX_SYSTEM_PROMPT, user, category, max_tokens=1024)
    except Exception as e:
        warn(f"[fullctx] failed ({str(e)[:160]})")
        return None, len(view["edges"])
    m = re.search(r"final:\s*(yes|no)", resp.strip().lower())
    if m:
        return m.group(1), len(view["edges"])
    low = resp.lower()
    yes, no = (re.search(rf"\b{w}\b", low) is not None for w in ("yes", "no"))
    return ("yes" if yes and not no else "no" if no and not yes else None), len(view["edges"])   # both or neither: abstain
