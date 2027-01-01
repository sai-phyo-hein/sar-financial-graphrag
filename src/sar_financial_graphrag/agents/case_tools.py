"""Case-centric tools (notebook 7d): the target's situation, precedent cases, compare, and the
plaintext arm's precedent chunks. Both graph arms see the same precedents; the plaintext arm finds its own by text."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .. import config as cfg
from ..graph.situation import situation_names
from ..llm import or_embed
from ..sec.statements import _local_name, _revenue_rank
from ..state import STATE
from ..store import find_case
from ..utils import as_date, fmt_val
from .cards import canon_metric, case_card, is_date_label, is_revenue_like, metric_rows, yoy
from .question import case_question, outcome_period, question_line, target_question
from .retrieval import case_header, ladybug_db, retrieve_precedent_cases, retrieve_text_precedents, target_case


def tool_situation(query_ticker, query_situation_date, strip_roles, shuffle=None):
    cc, _ = target_case(query_ticker, query_situation_date)
    sec = STATE.sector_by_ticker.get(query_ticker) or "-"
    c = find_case(query_ticker, query_situation_date) or {}
    tl = c.get("target_label")
    tq = (f" | predicting FY{tl[0]} Q{tl[1]}" + (f" ({c.get('result_form')})" if c.get("result_form") else "")) if tl else ""
    hdr = (f"TARGET {query_ticker} | sector={sec} | standing at T-1 = {str(query_situation_date)[:10]}{tq} "
           "| outcome: HIDDEN (this is the prediction)")
    return case_card(list(cc["sit_tr"]) + list(cc["act_tr"]), strip_roles, hdr, shuffle=shuffle, ticker=query_ticker,
                     question=target_question(query_ticker, query_situation_date, cc), states=situation_names(c) if c else ())


def tool_precedent_cases(query_ticker, query_situation_date, strip_roles, k=None, sector=None, include_own=True, state=None,
                         shuffle=None):
    hits = retrieve_precedent_cases(query_ticker, query_situation_date, k=k, sector=sector, include_own=include_own)
    if state is not None:
        state["precedents"] = hits
    if not hits:
        return ("No resolved case is public before T-1" + (f" in sector '{sector}'" if sector else "")
                + (". Only this filter is empty: the cases in your notes stay valid, and a call without sector= finds cases in every sector."
                   if sector else "."))
    tally = Counter(c["result"] for _, c in hits)
    lines = [f"{len(hits)} most similar resolved cases (outcome public by T-1): yes={tally.get('yes', 0)} no={tally.get('no', 0)}"]
    for sim, c in hits:
        lines.append(case_card(c["triples"], strip_roles, case_header(c, sim, query_ticker, strip_roles), outcome=c["result"],
                               max_metrics=8, max_actions=4, shuffle=shuffle, ticker=c["ticker"], question=case_question(c),
                               states=situation_names(c)))
    lines.append("Compare the target's trajectory to these cases with compare|metric=<metric name from the cards>.")
    return "\n".join(lines)


# agents ask for "Revenues_YoY_change" or "Revenues [Metric]": the metric is what comes before
_ASKED_FOR_CHANGE = re.compile(r"(?:[\s_-]*\b(?:metric|fy|q|10-k|10-q)\b[\s,\]\[]*)+$|[\s_-]*\[[^\]]*\]?$"
                               r"|[\s_-]+(?:yoy|qoq|year[\s_-]over[\s_-]year|accel\w*|growth|change|trend|pct|percent(?:age)?|rate)$|%$", re.I)


def _metric_asked(metric):
    name, before = metric.strip(), None
    while name != before:
        before, name = name, _ASKED_FOR_CHANGE.sub("", name).strip()
    return name or metric.strip()


def tool_compare(metric, query_ticker, query_situation_date, strip_roles, state=None):
    """Target vs precedent cases on one metric (registry-matched, then substring). On revenue, each case is shown on
    the line it is scored on, with its change to beat."""
    if not metric.strip():
        return "ERROR: name a metric: compare|metric=<metric name from the cards>"
    hits = (state or {}).get("precedents") or retrieve_precedent_cases(query_ticker, query_situation_date)
    cc, _ = target_case(query_ticker, query_situation_date)
    want = canon_metric(_metric_asked(metric))
    wl = want.lower()

    own_question = target_question(query_ticker, query_situation_date, cc)
    scored = _local_name(own_question["concept"]) if own_question else None
    if _local_name(want) == scored or (is_revenue_like(want) and _revenue_rank(_local_name(want), False)):
        lines = [f"COMPARE on '{want}', for each company on the revenue line it is scored on. Format: who | outcome | figures",
                 f"TARGET {query_ticker} | HIDDEN | {question_line(own_question)}"]
        return "\n".join(lines + [f"{c['ticker']}{'*' if c['ticker'] == query_ticker else ''} ({str(c['situation_date'])[:7]}) | {c['result']} | "
                                  + question_line(case_question(c)) for _sim, c in hits])

    def _pick(rows):
        if want in rows:
            return want, rows[want]
        cands = [(n, r) for n, r in rows.items() if wl in n.lower() or (r["periods"] and n.lower() in wl)]
        cands.sort(key=lambda kv: (0 if kv[1]["stmt"] else 1, -len(kv[1]["periods"])))
        return cands[0] if cands else (None, None)

    def _row(label, outcome, rows):
        n, r = _pick(rows)
        if r is None:
            return f"{label} | {outcome} | (metric not reported)"
        labs = sorted((lab for lab in r["periods"] if lab), reverse=True)[:3]
        yy = yoy(r)
        vals = " ".join(f"{lab[:7] if is_date_label(lab) else lab}:{fmt_val(r['periods'][lab])}" for lab in labs)
        tail = (f" | YoY {yy[0]:+.1f}%" + (f" (YoY one period before {yy[2]:+.1f}%)" if yy[2] is not None else "")) if yy else " | YoY n/a"
        return f"{label} | {outcome} | {n}: {vals}{tail}"

    lines = [f"COMPARE on '{want}'. Format: who | outcome | years:values | YoY",
             _row(f"TARGET {query_ticker}", "HIDDEN", metric_rows(list(cc["sit_tr"]) + list(cc["act_tr"])))]
    for _sim, c in hits:
        own = "*" if c["ticker"] == query_ticker else ""
        lines.append(_row(f"{c['ticker']}{own} ({str(c['situation_date'])[:7]})", c["result"], metric_rows(c["triples"])))
    if all("(metric not reported)" in line for line in lines[2:]):
        own = metric_rows(list(cc["sit_tr"]))
        theirs = Counter(n for _sim, c in hits for n in metric_rows(c["triples"]))
        shared = sorted((n for n in own if theirs[n] and own[n]["periods"]), key=lambda n: (-theirs[n], n))[:8]
        lines.append("None of the precedents report this metric. " + (f"Metrics the target shares with them: {'; '.join(shared)}" if shared
                                                                     else "Pick one that appears in their cards."))
    return "\n".join(lines)


# which passages of the target's own filings stand for it in the search for similar cases
CASE_SEARCH_QUERY = "revenue results, year-over-year change, growth drivers and outlook"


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
    """Plaintext arm: the resolved cases with the most similar filing text, as that text, each tagged with its outcome.
    No graph, no profile and no computed figure: similarity search over text is all this arm has."""
    k_cases = cfg.K_PRECEDENT_CASES if k_cases is None else k_cases
    per_case = cfg.CHUNKS_PER_PRECEDENT if per_case is None else per_case
    hits = (state or {}).get("precedents") or []
    if len(hits) != k_cases:   # the text arm can ask for more cases, as the graph arms can
        hits = retrieve_text_precedents(query_ticker, query_situation_date,
                                        or_embed([CASE_SEARCH_QUERY], category="tool_chunk_query")[0], k=k_cases)
    if state is not None:
        state["precedents"] = hits
    if not hits:
        return "No resolved case is public before T-1 for this target."
    qv = or_embed([query or CASE_SEARCH_QUERY], category="tool_chunk_query")[0]
    tally = Counter(c["result"] for _, c in hits)
    lines = [f"{len(hits)} resolved cases with the most similar text (yes={tally.get('yes', 0)} no={tally.get('no', 0)}); "
             f"{per_case} chunk(s) each for '{query}':"]
    for sim, c in hits:
        sd = as_date(c["situation_date"])
        ranked = rank_case_chunks(c["ticker"], sd, qv, per_case)
        own = " (target's own earlier window)" if c["ticker"] == query_ticker else ""
        about = outcome_period(case_question(c))           # what the label means, not a figure: the other arms' cases say it too
        lines.append(f"--- {c['ticker']}{own} | filed {sd} | similarity={sim:.2f} | OUTCOME = {c['result']}" + (f" (about the {about})" if about else ""))
        if not ranked:
            lines.append("    (no stored text for this case)")
        for ch in ranked:
            lines.append("    " + ch["text"][:1400].replace("\n", " "))
    return "\n".join(lines)
