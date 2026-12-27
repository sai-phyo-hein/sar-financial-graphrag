"""The analogical baseline arm (DeFine-style): factor profiles, analogues by profile similarity.

The arm sees structured cases (eight-factor profiles) but no graph and no roles. Its analogues are
the K resolved cases whose profiles have the least KL divergence from the target's profile, under
the same point-in-time rule as every other arm: a case is eligible only if its outcome was public
by T-1 (the target's own earlier windows included).
"""
from __future__ import annotations

from collections import Counter

from .. import config as cfg
from ..extraction.profiles import FACTORS, direction, kl_divergence
from ..state import STATE
from ..store import find_case
from ..utils import as_date, fmt_val
from .cards import _REV_HINT, metric_rows, yoy


def _revenue_line(triples):
    """The case's revenue figures from the deterministic statement layer (pre-T facts only)."""
    rows = metric_rows([t for t in triples if (t.get("properties", {}).get("role") or "") != "result"])
    revs = [(n, r) for n, r in rows.items() if _REV_HINT.search(n) and r["periods"]]
    if not revs:
        return "revenue: not reported"
    revs.sort(key=lambda kv: (0 if kv[1]["stmt"] else 1, -len(kv[1]["periods"])))
    name, r = revs[0]
    labs = sorted((lab for lab in r["periods"] if lab), reverse=True)[:3]
    vals = " ".join(f"{lab[:7]}:{fmt_val(r['periods'][lab])}" for lab in labs)
    yy = yoy(r)
    tail = (f" | YoY {yy[0]:+.1f}%" + (f" (prior YoY {yy[2]:+.1f}%)" if yy[2] is not None else "")) if yy else ""
    return f"{name}: {vals}{tail}"


def profile_card(header, profile, triples, outcome=None):
    lines = [header + (f"  ->  OUTCOME = {outcome}" if outcome is not None else ""), "  " + _revenue_line(triples)]
    for f in FACTORS:
        o, p = direction(profile[f])
        s = profile[f].get("summary") or ""
        lines.append(f"  {f}: {o} ({p:.2f})" + (f" -- {s}" if s else ""))
    return "\n".join(lines)


def _target(query_ticker, query_situation_date):
    c = find_case(query_ticker, query_situation_date)
    if c is None or c.get("profile") is None:
        raise RuntimeError(f"no factor profile for target {query_ticker} @ {query_situation_date}: rebuild the graph")
    return c


def retrieve_analogues(query_ticker, query_situation_date, k=None, sector=None, include_own=True):
    """Top-k resolved cases by least KL divergence of profiles. [(divergence, case)]"""
    k = cfg.K_PRECEDENT_CASES if k is None else k
    qd = as_date(query_situation_date)
    tp = _target(query_ticker, qd)["profile"]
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
    scored.sort(key=lambda x: (x[0], str(x[1]["situation_date"]), x[1]["ticker"]))
    return scored[:k]


def tool_profile(query_ticker, query_situation_date):
    c = _target(query_ticker, query_situation_date)
    hdr = (f"TARGET {query_ticker} | sector={c.get('sector') or '-'} | standing at T-1 = {str(query_situation_date)[:10]} "
           "| outcome: HIDDEN (this is the prediction)")
    return profile_card(hdr, c["profile"], c["triples"])


def tool_analogues(query_ticker, query_situation_date, k=None, sector=None, include_own=True, state=None):
    hits = retrieve_analogues(query_ticker, query_situation_date, k=k, sector=sector, include_own=include_own)
    if state is not None:
        state["precedents"] = hits
    if not hits:
        return ("No resolved case is public before T-1" + (f" in sector '{sector}'" if sector else "")
                + ". Drop the sector filter; if still empty there are no analogues for this target.")
    tally = Counter(c["result"] for _, c in hits)
    lines = [f"{len(hits)} most analogous resolved cases by factor profile (outcome public by T-1): "
             f"yes={tally.get('yes', 0)} no={tally.get('no', 0)}"]
    for div, c in hits:
        own = " (target's own earlier window)" if c["ticker"] == query_ticker else ""
        hdr = (f"ANALOGUE {c['ticker']}{own} | sector={c.get('sector') or '-'} | filed {str(c['situation_date'])[:10]} "
               f"| resolved {str(c['result_known_date'])[:10]} | divergence={div:.2f}")
        lines.append(profile_card(hdr, c["profile"], c["triples"], outcome=c["result"]))
    return "\n".join(lines)
