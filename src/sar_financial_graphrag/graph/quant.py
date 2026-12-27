"""Quantization layer: deterministic, period-aware statement facts (no LLM).

The statement part of every case is deterministic text (``<concept> was <value>, as of
<YYYY-MM-DD>``), stored verbatim in the chunk store. It is parsed back exactly and added as
synthetic ``REPORTED`` triples with value, period_end, prior_value and yoy_pct (same concept one
year earlier, +-20days). The LLM layer keeps the qualitiative facts.
"""
from __future__ import annotations

import re
from collections import defaultdict

from ..runtime import say
from ..state import STATE
from ..utils import as_date

_STMT_LINE =re.compile(
    r"^\s*(?P<concept>[A-Za-z][\w\-\. /&()',]*?)\s+was\s+(?P<val>-?\d[\d,]*\.?\d*(?:[eE][+-]?\d+)?)\s*,"
    r"\s*as of\s+(?P<d>\d{4}-\d{2}-\d{2})\.?\s*$", re.M)

def parse_statement_facts(text):
    """-> [(concept, value, period_end)]: the exact inverse of clean_statement_text."""
    out = []
    for m in _STMT_LINE.finditer(text or ""):
        try:
            out.append((m.group("concept").strip(), float(m.group("val").replace(",", "")), as_date(m.group("d"))))
        except Exception:
            continue
    return out

def pair_yoy(facts):
    """[(concept, value, period_end)] -> {(concept, period_end): (value, prior_value, yoy_faction)}"""
    by = defaultdict(dict)
    for c, v, d in facts:
        by[c].setdefault(d, v) # first value wins for a duplicate (concept, date)
    out = {}
    for c, dv in by.items():
        for d, v in dv.items():
            prior = None
            for d2, v2 in dv.items():
                if d2 < d and abs((d - d2).days - 365) <= 20:
                    prior = v2
                    break
            yoy = (v - prior) / abs(prior) if prior not in (None, 0) else None
            out[(c, d)] = (v, prior, yoy)
    return out

def period_type(form):
    f = (form or "").upper()
    return "annual" if f.startswith("10-K") else ("quarterly" if f.startswith("10-Q") else "unknown")

def statement_triples(ticker, facts_with_yoy, file_date, role="situation", known_at=None, form=None):
    tr = []
    for (c, d), (v, prior, yoy) in sorted(facts_with_yoy.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        props = {"value": v, "period_end": str(d), "reference_year": d.year, "role": role,
                "file_date": file_date, "source": "statement", "filing_form": form, "period_type": period_type(form),
                "known_at": known_at if known_at is not None else file_date} # transaction time
        if prior is not None:
            props["prior_value"] = prior
        if yoy is not None:
            props["yoy_pct"] = round(yoy * 100, 2)
        tr.append({"subject": {"name": ticker, "label": "Ticker"}, "predicate": "REPORTED",
                    "object": {"name": c, "label": "Metric"}, "properties": props})
    return tr

def _case_chunk_text(ticker, situation_date):
    sd = as_date(situation_date)
    return "\n".join(ch["text"] for ch in STATE.chunk_store
                      if ch.get("ticker") == ticker and ch.get("filing_date") is not None and as_date(ch.get("filing_date")) == sd)

def _case_store_form(ticker, situation_date):
    sd = as_date(situation_date)
    for c in STATE.case_store:
        if c["ticker"] == ticker and as_date(c.get("filing_date")) == sd:
            return c.get("situation_form")
    return None

def augment_cases_with_statement_facts():
    """Idempotent: add source=statement triples to every stored case (situation facts and, from
    the resolving filing, role=result facts) and to the current cases' situation triples."""
    n_cases = n_facts = n_res = 0
    for c in STATE.case_store:
        # RESULT facts: valid time = target quarter, known_at = result_known_date (bitemporal)
        if c.get("result_stmt_text") and not any(t.get("properties", {}).get("role") == "result" for t in c["triples"]):
            rfacts = parse_statement_facts(c["result_stmt_text"])
            if rfacts:
                rtr = statement_triples(c["ticker"], pair_yoy(rfacts), c["situation_date"], role="result",
                                        known_at=c["result_known_date"], form=c.get("result_form"))
                c["triples"] = list(c["triples"]) + rtr
                n_res += len(rtr)
        if any(t.get("properties", {}).get("source") == "statement" and t.get("properties", {}).get("role") == "situation"
               for t in c["triples"]):
            continue
        facts = parse_statement_facts(_case_chunk_text(c["ticker"], c["situation_date"]))
        if not facts:
            continue
        tr = statement_triples(c["ticker"], pair_yoy(facts), c["situation_date"], form=c.get("situation_form"))
        c["triples"] = list(c["triples"]) + tr
        n_cases += 1
        n_facts += len(tr)
    for key, cc in STATE.current_cases.items():
        tk = cc.get("ticker", key)
        if any(t.get("properties", {}).get("source") == "statement" for t in cc["sit_tr"]):
            continue
        facts = parse_statement_facts(_case_chunk_text(tk, cc["situation_date"]))
        if facts:
            cc["sit_tr"] = list(cc["sit_tr"]) + statement_triples(tk, pair_yoy(facts), cc["situation_date"],
                                                                   form=_case_store_form(tk, cc["situation_date"]))
    n_yoy = sum(1 for c in STATE.case_store for t in c["triples"] if t.get("properties", {}).get("yoy_pct") is not None)
    say(f"[quant] situation facts added: {n_facts} across {n_cases} case(s) ({n_facts/max(n_cases,1):.0f} per case); "
        f"result facts added: {n_res}; {n_yoy} with YoY")
    return n_cases, n_facts
