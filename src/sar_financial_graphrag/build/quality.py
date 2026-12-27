"""Parse-quality report of a build (proposal, "Construction Pipeline" and "Graph Verification"): model-free
checks, written to ``build_quality.json`` for every build. A report, never a gate."""
from __future__ import annotations

from collections import Counter

from .. import config as cfg
from ..cache import cache_get, case_key
from ..checkpoint import write_json
from ..graph.quant import _STMT_LINE, _case_chunk_text
from ..runtime import say
from ..sec.statements import _local_name, _revenue_rank
from ..state import STATE
from ..store import target_key
from ..utils import as_date


def _is_statement(t):
    return t["properties"].get("source") == "statement"


def numeric_silver_standard(case, tol=0.005):
    """(right, compared): the extractor's figures against the statement lines for the same concept and period
    end. Several period lengths can share an end date, so matching any of them counts as right."""
    truth = {}
    for m in _STMT_LINE.finditer(_case_chunk_text(case["ticker"], case["situation_date"])):
        truth.setdefault((m.group("concept").strip().lower(), m.group("d")), []).append(float(m.group("val").replace(",", "")))
    right = compared = 0
    for t in case["triples"]:
        p = t["properties"]
        want = truth.get((t["object"]["name"].strip().lower(), str(p.get("period_end") or "")[:10]))
        if _is_statement(t) or not want or p.get("value") in (None, ""):
            continue
        try:
            v = float(str(p["value"]).replace(",", ""))
        except ValueError:
            continue
        compared += 1
        right += any(abs(v - w) <= tol * max(abs(w), 1e-9) for w in want)
    return right, compared


def build_quality_report():
    cases = STATE.case_store
    targets = set(STATE.current_cases)
    facts, no_revenue, past = [], [], Counter()
    support, right, compared = Counter(), 0, 0
    for c in cases:
        key = target_key(c["ticker"], c["situation_date"])
        past[c["ticker"]] += key not in targets
        stmt = [t for t in c["triples"] if _is_statement(t) and t["properties"].get("role") == "situation"]
        facts.append(len(stmt))
        names = {_local_name(t["object"]["name"]) for t in stmt}
        bank = bool(names & {"noninterestincome", "interestanddividendincomeoperating"})
        if not any(_revenue_rank(n, bank) for n in names):
            no_revenue.append(key)
        for role in ("situation", "action"):
            ck = case_key(c["ticker"], as_date(c["situation_date"]).isoformat(), f"{role}_triples")
            support.update(cache_get(f"{ck}_support") or {})
        r, n = numeric_silver_standard(c)
        right, compared = right + r, compared + n
    actions = Counter(STATE.case_graph["nodes"][e["v"]]["name"] for e in STATE.case_graph["edges"] if e["predicate"] == "TOOK")
    n_act = sum(actions.values())
    tickers = {cc["ticker"] for cc in STATE.current_cases.values()}
    rep = {
        "n_cases": len(cases), "n_targets": len(targets),
        "statement_facts_per_case": {"min": min(facts, default=0), "mean": sum(facts) / max(len(facts), 1), "max": max(facts, default=0)},
        "cases_without_statement_facts": sum(f == 0 for f in facts),
        "cases_without_revenue_line": no_revenue,
        "historical_windows_missing": {t: cfg.N_HISTORICAL_WINDOWS - past[t] for t in sorted(tickers) if past[t] < cfg.N_HISTORICAL_WINDOWS},
        "support_test": {**support, "rejection_rate": support["rejected"] / support["extracted"] if support["extracted"] else None},
        "numeric_silver_standard": {"right": right, "compared": compared, "precision": right / compared if compared else None},
        "actions": n_act, "other_action_share": actions["OTHER_ACTION"] / n_act if n_act else None,
    }
    path = write_json("build_quality.json", rep)

    def pct(x):
        return "n/a" if x is None else f"{x:.0%}"
    say(f"[quality] statement facts per case: mean {rep['statement_facts_per_case']['mean']:.0f} "
        f"({rep['cases_without_statement_facts']} case(s) with none); no revenue line: {len(no_revenue)}; "
        f"support test rejected {pct(rep['support_test']['rejection_rate'])} of extracted facts; "
        f"extracted figures right: {pct(rep['numeric_silver_standard']['precision'])} of {compared}; "
        f"OTHER_ACTION: {pct(rep['other_action_share'])} -> {path}")
    return rep
