"""The question in numbers: which revenue line is scored, the change it has to beat, and the changes reported since.

The label is "yes" if (T - T-4) - (T-4 - T-8) > 0, so the figure to beat is the change of T-4 over T-8. Both are
public long before T-1. This module takes them from the case's own statement facts, on the revenue line the label uses,
and every arm is given the same sentence: the arms must differ in how they see the evidence, not in whether they were
told the question. Result facts are never read.
"""
from __future__ import annotations

from collections import defaultdict

from ..sec.statements import _BANK_LINES, _local_name, _revenue_rank
from ..store import find_case
from ..utils import as_date, fmt_val

_YEAR, _BASE_BEFORE_LATEST, _SLACK = 365, 273, 20      # T-4 ends about nine months before T-1


def _prior(series, d):
    """The figure one year before ``d``: the filing's own comparative, else the one reported at the time."""
    value, prior = series[d]
    if prior is not None:
        return prior
    return next((v for d2, (v, _) in sorted(series.items()) if abs((d - d2).days - _YEAR) <= _SLACK), None)


def _change(now, before):
    return {"value": now, "prior": before, "delta": now - before, "pct": 100 * (now - before) / abs(before) if before else None}


def _fourth_quarter(quarters, years, d):
    """A 10-K reports the year only: its last quarter is the year less the three quarters before it."""
    parts = [q for q in quarters if 0 < (d - q).days <= 290]
    if len(parts) != 3 or _prior(years, d) is None or any(_prior(quarters, q) is None for q in parts):
        return None
    return _change(years[d][0] - sum(quarters[q][0] for q in parts), _prior(years, d) - sum(_prior(quarters, q) for q in parts))


def revenue_question(triples, annual, prev=None, base=None):
    """{concept, family, annual, base_end, bar, since} or None if the statements don't show it. ``annual``: the outcome
    is read from a 10-K, so full years are compared. ``base`` / ``prev``: the T-4 and T-8 figures the label was
    computed from, where the build kept them (targets)."""
    series, latest = defaultdict(dict), None
    for t in triples:
        p = t.get("properties", {})
        if p.get("source") != "statement" or p.get("role") == "result" or p.get("value") is None:
            continue
        d = as_date(p["period_end"])
        latest = d if latest is None else max(latest, d)
        series[(t["object"]["name"], p.get("period_type"))].setdefault(d, (float(p["value"]), p.get("prior_value")))
    if latest is None:
        return None
    is_bank = any(_local_name(name) in _BANK_LINES for name, _ in series)
    found = []
    for (name, span), s in series.items():
        rank = _revenue_rank(_local_name(name), is_bank)
        if rank is None or span != ("annual" if annual else "quarterly"):
            continue
        for d in s:
            if abs((latest - d).days - _BASE_BEFORE_LATEST) <= _SLACK + 5 and _prior(s, d) is not None:
                found.append((base is not None and s[d][0] != base, rank[0], name, d, rank[1]))
    if not found:
        return None
    _, _, name, d0, family = min(found)
    s = series[(name, "annual" if annual else "quarterly")]
    same = base is not None and s[d0][0] == base
    bar = _change(s[d0][0], prev if same and prev is not None else _prior(s, d0))
    quarters, years = series.get((name, "quarterly"), {}), series.get((name, "annual"), {})
    since = {d: _change(quarters[d][0], _prior(quarters, d)) for d in quarters if d > d0 and _prior(quarters, d) is not None}
    if latest in years and latest not in since:
        q4 = _fourth_quarter(quarters, years, latest)
        if q4:
            since[latest] = q4
    return {"concept": name, "family": family, "annual": annual, "base_end": d0, "bar": bar, "since": dict(sorted(since.items()))}


def case_question(c):
    """The question of a stored case (target or precedent), from what was public at its T-1."""
    return revenue_question(c["triples"], (c.get("result_form") or "").upper().startswith("10-K"))


def target_question(ticker, situation_date, cc):
    """The question of a scored target, on the figures its label was computed from."""
    c = find_case(ticker, situation_date) or {}
    sar = cc.get("sar_data") or {}
    return revenue_question(list(cc["sit_tr"]), (c.get("result_form") or "").upper().startswith("10-K"),
                            prev=sar.get("revenue_prev"), base=sar.get("revenue_n"))


def _fmt(ch):
    # the sign goes first: fmt_val writes a fall of 14 million as "-14.00M"
    size = fmt_val(abs(ch["delta"]))
    return f"{'-' if ch['delta'] < 0 else '+'}{size}" + (f" ({ch['pct']:+.1f}%)" if ch["pct"] is not None else "")


def outcome_period(q):
    """"quarter ending about 2025-09": the period the outcome is about, one year after the one to beat. Known at T-1 from
    the calendar. "About", because a fiscal quarter can end a few days into the next month."""
    if q is None:
        return None
    d = q["base_end"]
    return f"{'fiscal year' if q['annual'] else 'quarter'} ending about {d.year + 1}-{d.month:02d}"


def question_line(q):
    """One line, the same in every arm: the change to beat, the period the outcome is about, and the changes reported since.
    Without the period, models took the quarter to beat for the one to forecast ("exactly the change to beat, so not larger")."""
    if q is None:
        return "REVENUE: the change to beat is not in the statements"
    name = q["concept"] + ("" if q["family"] == "revenue" else f" ({q['family']}, the revenue measure used for a bank without a total line)")
    span = "fiscal year" if q["annual"] else "quarter"
    b = q["bar"]
    line = (f"REVENUE [{name}]: change to beat {_fmt(b)} = {span} ended {q['base_end'].isoformat()[:7]}, "
            f"{fmt_val(b['value'])} against {fmt_val(b['prior'])} a year earlier; the outcome is about the {outcome_period(q)}, one year after it")
    since = "; ".join(f"quarter ended {d.isoformat()[:7]} {_fmt(ch)}" for d, ch in q["since"].items())
    return line + (f" | year-over-year changes reported since: {since}" if since else " | no later year-over-year change reported")


def trend_rule(q):
    """Baseline without a model: "yes" if the latest reported year-over-year growth is above the growth to beat."""
    if q is None or not q["since"]:
        return None
    last = q["since"][max(q["since"])]
    if last["pct"] is None or q["bar"]["pct"] is None:
        return None
    return "yes" if last["pct"] > q["bar"]["pct"] else "no"
