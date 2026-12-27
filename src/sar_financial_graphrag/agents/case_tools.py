"""Case-centric tools (notebook 7d): the target's situation, precedent cases, compare, and the
plaintext arm's precedent chunks. All arms see the same retrieved precedents."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .. import config as cfg
from ..llm import or_embed
from ..state import STATE
from ..store import find_case
from ..utils import as_date, fmt_val
from .cards import canon_metric, case_card, is_date_label, metric_rows, yoy
from .retrieval import case_header, ladybug_db, retrieve_precedent_cases, target_case


def tool_situation(query_ticker, query_situation_date, strip_roles, shuffle=None):
    cc, _ = target_case(query_ticker, query_situation_date)
    sec = STATE.sector_by_ticker.get(query_ticker) or "-"
    c = find_case(query_ticker, query_situation_date) or {}
    tl = c.get("target_label")
    tq = (f" | predicting FY{tl[0]} Q{tl[1]}" + (f" ({c.get('result_form')})" if c.get("result_form") else "")) if tl else ""
    hdr = (f"TARGET {query_ticker} | sector={sec} | standing at T-1 = {str(query_situation_date)[:10]}{tq} "
           "| outcome: HIDDEN (this is the prediction)")
    return case_card(list(cc["sit_tr"]) + list(cc["act_tr"]), strip_roles, hdr, shuffle=shuffle, ticker=query_ticker)


def tool_precedent_cases(query_ticker, query_situation_date, strip_roles, k=None, sector=None, include_own=True, state=None,
                         shuffle=None):
    hits = retrieve_precedent_cases(query_ticker, query_situation_date, k=k, sector=sector, include_own=include_own)
    if state is not None:
        state["precedents"] = hits
    if not hits:
        return ("No resolved case is public before T-1" + (f" in sector '{sector}'" if sector else "")
                + ". Drop the sector filter; if still empty the precedent pool is empty for this target.")
    tally = Counter(c["result"] for _, c in hits)
    lines = [f"{len(hits)} most similar resolved cases (outcome public by T-1): yes={tally.get('yes', 0)} no={tally.get('no', 0)}"]
    for sim, c in hits:
        lines.append(case_card(c["triples"], strip_roles, case_header(c, sim, query_ticker, strip_roles), outcome=c["result"],
                               max_metrics=8, max_actions=4, shuffle=shuffle, ticker=c["ticker"]))
    lines.append("Compare the target's trajectory to these cases with compare|metric=<metric name from the cards>.")
    return "\n".join(lines)


def tool_compare(metric, query_ticker, query_situation_date, strip_roles, state=None):
    """Target vs precedent cases on one metric (registry-matched, then substring)."""
    hits = (state or {}).get("precedents") or retrieve_precedent_cases(query_ticker, query_situation_date)
    cc, _ = target_case(query_ticker, query_situation_date)
    want = canon_metric(metric.strip())
    wl = want.lower()

    def _pick(rows):
        if want in rows:
            return want, rows[want]
        cands = [(n, r) for n, r in rows.items() if wl in n.lower() or n.lower() in wl]
        cands.sort(key=lambda kv: (0 if kv[1]["stmt"] else 1, -len(kv[1]["periods"])))
        return cands[0] if cands else (None, None)

    def _row(label, outcome, rows):
        n, r = _pick(rows)
        if r is None:
            return f"{label} | {outcome} | (metric not reported)"
        labs = sorted((lab for lab in r["periods"] if lab), reverse=True)[:3]
        yy = yoy(r)
        vals = " ".join(f"{lab[:7] if is_date_label(lab) else lab}:{fmt_val(r['periods'][lab])}" for lab in labs)
        tail = (f" | YoY {yy[0]:+.1f}%" + (f" (accel {yy[0]-yy[2]:+.1f}pp)" if yy[2] is not None else "")) if yy else " | YoY n/a"
        return f"{label} | {outcome} | {n}: {vals}{tail}"

    lines = [f"COMPARE on '{want}'. Format: who | outcome | years:values | YoY",
             _row(f"TARGET {query_ticker}", "HIDDEN", metric_rows(list(cc["sit_tr"]) + list(cc["act_tr"])))]
    for _sim, c in hits:
        own = "*" if c["ticker"] == query_ticker else ""
        lines.append(_row(f"{c['ticker']}{own} ({str(c['situation_date'])[:7]})", c["result"], metric_rows(c["triples"])))
    if all("(metric not reported)" in line for line in lines[2:]):
        lines.append("None of the precedents report this metric; pick one that appears in their cards.")
    return "\n".join(lines)


def rank_case_chunks(ticker, situation_date, qv, per_case):
    """A precedent case's chunks ranked by cosine to ``qv``, from the LadybugDB file."""
    from .explore_ladybug import case_chunks, get_connection
    return case_chunks(get_connection(ladybug_db()), ticker, situation_date, qv, per_case)


def rank_case_chunks_memory(ticker, situation_date, qv, per_case):
    """Reference implementation on the in-memory chunk store (tests only)."""
    pool = [ch for ch in STATE.chunk_store
            if ch["ticker"] == ticker and ch.get("filing_date") is not None and as_date(ch["filing_date"]) == situation_date]
    return sorted(pool, key=lambda ch: -float(np.dot(qv, ch["vec"])))[:per_case]


def tool_precedent_chunks(query, query_ticker, query_situation_date, k_cases=None, per_case=None, state=None):
    """Plaintext arm: the SAME precedent cases delivered as source text, each tagged with its outcome."""
    k_cases = cfg.K_PRECEDENT_CASES if k_cases is None else k_cases
    per_case = cfg.CHUNKS_PER_PRECEDENT if per_case is None else per_case
    hits = (state or {}).get("precedents") or []
    if len(hits) != k_cases:   # the text arm can ask for more cases, as the graph arms can
        hits = retrieve_precedent_cases(query_ticker, query_situation_date, k=k_cases)
    if state is not None:
        state["precedents"] = hits
    if not hits:
        return "No resolved case is public before T-1 for this target."
    qv = or_embed([query or "revenue results, growth drivers and outlook"], category="tool_chunk_query")[0]
    tally = Counter(c["result"] for _, c in hits)
    lines = [f"{len(hits)} most similar resolved cases (yes={tally.get('yes', 0)} no={tally.get('no', 0)}); "
             f"{per_case} chunk(s) each for '{query}':"]
    for sim, c in hits:
        sd = as_date(c["situation_date"])
        ranked = rank_case_chunks(c["ticker"], sd, qv, per_case)
        own = " (target's own earlier window)" if c["ticker"] == query_ticker else ""
        lines.append(f"--- {c['ticker']}{own} | filed {sd} | similarity={sim:.2f} | OUTCOME = {c['result']}")
        if not ranked:
            lines.append("    (no stored text for this case)")
        for ch in ranked:
            lines.append("    " + ch["text"][:1400].replace("\n", " "))
    return "\n".join(lines)
