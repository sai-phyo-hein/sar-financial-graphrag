"""The analogical baseline arm (DeFine-style): factor profiles, analogues by profile similarity.

The arm sees structured cases (eight-factor profiles) but no graph and no roles. Its analogues are
the K resolved cases whose profiles have the least KL divergence from the target's profile, under
the same point-in-time rule as every other arm: a case is eligible only if its outcome was public
by T-1 (the target's own earlier windows included).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .. import config as cfg
from ..extraction.profiles import FACTORS, direction, kl_divergence
from ..state import STATE
from ..store import find_case
from ..utils import as_date
from .question import case_question, question_line


def profile_card(header, profile, question, outcome=None):
    lines = [header + (f"  ->  OUTCOME = {outcome}" if outcome is not None else ""), "  " + question_line(question)]
    for f in FACTORS:
        o, p = direction(profile[f])
        s = profile[f].get("summary") or ""
        lines.append(f"  {f}: {o} ({p:.2f})" + (f" -- {s}" if s else ""))
    return "\n".join(lines)


def _cosine(a, b):
    if a.get("embedding") is None or b.get("embedding") is None:
        return 0.0
    u, v = np.asarray(a["embedding"], dtype=np.float64), np.asarray(b["embedding"], dtype=np.float64)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))


def _target(query_ticker, query_situation_date):
    c = find_case(query_ticker, query_situation_date)
    if c is None or c.get("profile") is None:
        raise RuntimeError(f"no factor profile for target {query_ticker} @ {query_situation_date}: rebuild the graph")
    return c


def retrieve_analogues(query_ticker, query_situation_date, k=None, sector=None, include_own=True):
    """Top-k resolved cases by least KL divergence of profiles. [(divergence, case)] The likelihoods are six words, so
    many cases have exactly the same profile; equal divergences are ordered by the similarity of the case texts (the
    embeddings every arm's build already has). By date and name, the same few companies came first for every target."""
    k = cfg.K_PRECEDENT_CASES if k is None else k
    qd = as_date(query_situation_date)
    target = _target(query_ticker, qd)
    tp = target["profile"]
    scored = []
    for c in STATE.case_store:
        if c.get("profile") is None or c.get("result") is None:
            continue
        if c["ticker"] == query_ticker and as_date(c["situation_date"]) == qd:
            continue
        if as_date(c["situation_date"]) > qd or c.get("result_known_date") is None or as_date(c["result_known_date"]) > qd:
            continue
        if not include_own and c["ticker"] == query_ticker:
            continue
        if sector and sector.lower() not in (c.get("sector") or "").lower():
            continue
        scored.append((kl_divergence(tp, c["profile"]), c))
    scored.sort(key=lambda x: (round(x[0], 9), -_cosine(target, x[1]), str(x[1]["situation_date"]), x[1]["ticker"]))
    return scored[:k]


def tool_profile(query_ticker, query_situation_date):
    c = _target(query_ticker, query_situation_date)
    hdr = (f"TARGET {query_ticker} | sector={c.get('sector') or '-'} | standing at T-1 = {str(query_situation_date)[:10]} "
           "| outcome: HIDDEN (this is the prediction)")
    return profile_card(hdr, c["profile"], case_question(c))


def tool_analogues(query_ticker, query_situation_date, k=None, sector=None, include_own=True, state=None):
    hits = retrieve_analogues(query_ticker, query_situation_date, k=k, sector=sector, include_own=include_own)
    if state is not None:
        state["precedents"] = hits
    if not hits:
        return ("No resolved case is public before T-1" + (f" in sector '{sector}'" if sector else "")
                + (". Only this filter is empty: the cases in your notes stay valid, and a call without sector= finds cases in every sector."
                   if sector else "."))
    tally = Counter(c["result"] for _, c in hits)
    lines = [f"{len(hits)} most analogous resolved cases by factor profile (outcome public by T-1): "
             f"yes={tally.get('yes', 0)} no={tally.get('no', 0)}"]
    for div, c in hits:
        own = " (target's own earlier window)" if c["ticker"] == query_ticker else ""
        hdr = (f"ANALOGUE {c['ticker']}{own} | sector={c.get('sector') or '-'} | filed {str(c['situation_date'])[:10]} "
               f"| resolved {str(c['result_known_date'])[:10]} | divergence={div:.2f}")
        lines.append(profile_card(hdr, c["profile"], case_question(c), outcome=c["result"]))
    return "\n".join(lines)
