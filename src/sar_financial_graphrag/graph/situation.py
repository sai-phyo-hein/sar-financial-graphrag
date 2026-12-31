"""Closed situation types, computed from a case's own statement lines. No model reads or names them.

GROWTH    ABOVE_BAR / BELOW_BAR    latest year-over-year revenue growth against the growth to beat
REVENUE   GROWING / SHRINKING      latest year-over-year revenue change
PROFIT    PROFITABLE / LOSS        net income of the latest quarter
EARNINGS  RISING / FALLING         the same against a year earlier
CASH      BUILDING / DRAINING      latest balance sheet against the oldest one of the case's four quarters
LEVERAGE  RISING / FALLING         (assets - equity) / assets, over the same time

Every firm has these lines, banks too, so any two cases can be compared. Result facts are never read.
"""
from __future__ import annotations

from collections import defaultdict

from ..agents.question import _prior, case_question, trend_rule
from ..sec.statements import _local_name
from ..utils import as_date

SITUATION_TYPES = {"GROWTH": ("ABOVE_BAR", "BELOW_BAR"), "REVENUE": ("GROWING", "SHRINKING"), "PROFIT": ("PROFITABLE", "LOSS"),
                   "EARNINGS": ("RISING", "FALLING"), "CASH": ("BUILDING", "DRAINING"), "LEVERAGE": ("RISING", "FALLING")}
_NET_INCOME = ("netincomeloss", "profitloss", "netincomelossavailabletocommonstockholdersbasic")
_CASH = ("cashandcashequivalentsatcarryingvalue", "cashcashequivalentsrestrictedcashandrestrictedcashequivalents", "cashandduefrombanks", "cash")
_EQUITY = ("stockholdersequity", "stockholdersequityincludingportionattributabletononcontrollinginterest")
_APART = 180                                       # days between the two balance sheets compared, at least


def _lines(triples, names, span=None):
    """{period end: (value, year-earlier value or None)} of the first of ``names`` the statements have."""
    found = defaultdict(dict)
    for t in triples:
        p = t.get("properties", {})
        if p.get("source") == "statement" and p.get("role") != "result" and p.get("value") is not None and span in (None, p.get("period_type")):
            found[_local_name(t["object"]["name"])].setdefault(as_date(p["period_end"]), (float(p["value"]), p.get("prior_value")))
    return next((found[n] for n in names if found.get(n)), {})


def _over_window(series):
    """(oldest, latest) value if they are far enough apart, else None."""
    if not series or (max(series) - min(series)).days < _APART:
        return None
    return series[min(series)], series[max(series)]


def situation_names(case):
    """The node names of a case's situation types, e.g. GROWTH_BELOW_BAR, in the order of ``SITUATION_TYPES``."""
    found = situation_types(case)
    return [f"{kind}_{found[kind]}" for kind in SITUATION_TYPES if kind in found]


def situation_types(case):
    """{kind: type}; a kind whose lines are missing is left out."""
    out, q, tr = {}, case_question(case), case["triples"]

    def put(kind, first):
        out[kind] = SITUATION_TYPES[kind][0 if first else 1]
    rule = trend_rule(q)
    if rule:
        put("GROWTH", rule == "yes")
        put("REVENUE", q["since"][max(q["since"])]["delta"] > 0)
    income = _lines(tr, _NET_INCOME, "quarterly")
    if income:
        last = max(income)
        put("PROFIT", income[last][0] > 0)
        if _prior(income, last) is not None:
            put("EARNINGS", income[last][0] > _prior(income, last))
    cash = _over_window({d: v for d, (v, _) in _lines(tr, _CASH).items()})
    if cash:
        put("CASH", cash[1] > cash[0])
    assets, equity = _lines(tr, ("assets",)), _lines(tr, _EQUITY)
    debt = _over_window({d: (assets[d][0] - equity[d][0]) / assets[d][0] for d in assets if d in equity and assets[d][0]})
    if debt:
        put("LEVERAGE", debt[1] > debt[0])
    return out
