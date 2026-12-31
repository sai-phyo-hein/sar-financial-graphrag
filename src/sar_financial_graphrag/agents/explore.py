"""Graph/text exploration tools over a point-in-time view (notebook section 7c).

Every tool returns compact text lines. ``strip_roles=True`` (the untyped arm) removes the
situation/action role from all output so that arm never learns roles exist.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict, deque

import numpy as np

from ..llm import or_embed
from ..state import STATE
from ..store import case_outcome
from ..utils import as_date, fmt_val


def ticker_node_id(view, ticker):
    """Ticker nodes are found by kind + provenance, not by canonical name."""
    if f"T:{ticker}" in view["nodes"]:
        return f"T:{ticker}"
    for nid, d in view["nodes"].items():
        if str(d.get("kind", "")).lower() == "ticker" and d["name"] == ticker:
            return nid
    for e in view["edges"]:
        if e["properties"].get("ticker") == ticker:
            return e["u"] if str(view["nodes"][e["u"]].get("kind", "")).lower() == "ticker" else e["v"]
    return None


def node_id_by_name(view, name):
    """Exact, then space/case-insensitive, then ticker-by-provenance."""
    if not name:
        return None
    for nid, d in view["nodes"].items():
        if d["name"] == name:
            return nid
    key = re.sub(r"\s+", "", name.lower())
    for nid, d in view["nodes"].items():
        if re.sub(r"\s+", "", d["name"].lower()) == key:
            return nid
    return ticker_node_id(view, name)


def suggest_from(names, name, n=5):
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return [x for x in names if key and key in re.sub(r"[^a-z0-9]", "", x.lower())][:n]


def suggest_names(view, name, n=5):
    return suggest_from([d["name"] for d in view["nodes"].values()], name, n)


# Relation types of the case schema. Their names give the role away (TOOK / ACTS_ON = action,
# RESULTED_IN = result, REPORTS / CITES = situation), so the untyped arm sees them as RELATED_TO.
# Predicates extracted from the filing text (EXPANDED_INTO, CUT_PRICES, ...) are content and stay.
SCHEMA_RELATIONS = frozenset({"SHOWS", "TOOK", "ACTS_ON", "RESULTED_IN", "REPORTS", "REPORTED", "CITES"})
UNTYPED_RELATION = "RELATED_TO"


def pred_label(pred, strip_roles):
    """Edge label as an arm sees it: schema relation types are hidden from the untyped arm."""
    return UNTYPED_RELATION if strip_roles and pred in SCHEMA_RELATIONS else pred


def kind_label(kind, strip_roles):
    """Node type as an arm sees it: the untyped arm sees SituationType and ActionType collapsed into Entity."""
    return "Entity" if strip_roles and str(kind or "").lower() in ("actiontype", "situationtype") else kind


def edge_line(view, e, strip_roles, other_nid=None):
    """One edge as one compact line; ``outcome=`` only when it is legally visible."""
    p = e["properties"]
    other = view["nodes"][other_nid]["name"] if other_nid is not None else ""
    if other == p.get("ticker"):
        other = ""
    parts = [f"{p.get('ticker')} {pred_label(e['predicate'], strip_roles)} {other}".strip()]
    if p.get("value") not in (None, ""):
        parts.append(f"value={fmt_val(p['value'])}")
    if p.get("reference_year") not in (None, ""):
        parts.append(f"year={p['reference_year']}")
    if p.get("file_date"):
        parts.append(f"filed={str(p['file_date'])[:10]}")
    if not strip_roles and p.get("role"):
        parts.append(f"role={p['role']}")
    if "outcome" in p:
        parts.append(f"outcome={p['outcome']}")
    return " | ".join(parts)


def _year_key(e):
    m = re.search(r"(19|20)\d{2}", str(e["properties"].get("reference_year") or e["properties"].get("period_end") or ""))
    return int(m.group(0)) if m else -1


def tool_scan_entities(view, contains=None, sector=None, kind=None, limit=40, offset=0, strip_roles=False):
    """name | kind | sector | n_tickers | n_edges | n_with_known_outcome, cross-ticker hubs first."""
    stats = defaultdict(lambda: {"tickers": set(), "edges": 0, "outcomes": 0})
    for e in view["edges"]:
        for nid in (e["u"], e["v"]):
            s = stats[nid]
            s["tickers"].add(e["properties"].get("ticker"))
            s["edges"] += 1
            if "outcome" in e["properties"]:
                s["outcomes"] += 1
    rows = []
    for nid, d in view["nodes"].items():
        if contains and contains.lower() not in d["name"].lower():
            continue
        if sector and sector.lower() not in (d.get("sector") or "").lower():
            continue
        if kind and str(kind_label(d.get("kind", ""), strip_roles)).lower() != kind.lower():
            continue
        s = stats[nid]
        rows.append((d["name"], d["kind"], d.get("sector"), len(s["tickers"]), s["edges"], s["outcomes"]))
    return render_scan(rows, offset, limit, strip_roles)


def render_scan(rows, offset=0, limit=40, strip_roles=False):
    """rows: (name, kind, sector, n_tickers, n_edges, n_with_outcome)."""
    rows = sorted(rows, key=lambda r: (-r[3], -r[4], r[0]))
    window = rows[offset:offset + limit]
    lines = [f"{len(rows)} matching entities; showing {offset+1}-{offset+len(window)}."
             " Columns: name | kind | sector | n_tickers | n_edges | n_with_known_outcome"]
    lines += [f"{r[0]} | {kind_label(r[1], strip_roles)} | {r[2] or '-'} | {r[3]} | {r[4]} | {r[5]}" for r in window]
    if len(rows) > offset + limit:
        lines.append(f"(more: offset={offset+limit})")
    return "\n".join(lines)


def not_found(view_names, entity, what=""):
    sug = suggest_from(view_names, entity)
    if what == "metric":
        return f"ERROR: metric '{entity}' not in view." + (f" Did you mean: {', '.join(sug)}" if sug else "")
    return (f"ERROR: '{entity}' not in view." + (f" Did you mean: {', '.join(sug)}" if sug else "")
            + " Use scan_entities|contains=<substr> to find the exact name.")


def tool_neighbors(view, entity, strip_roles, ticker=None, year=None, limit=30, offset=0):
    """1-hop edges, newest reference_year first, filterable by ticker=/year=. A TICKER node is
    grouped per metric (year:value table) rather than 30 random rows."""
    nid = node_id_by_name(view, entity)
    if nid is None:
        return not_found([d["name"] for d in view["nodes"].values()], entity)
    edges = []
    for ei in view["adjacency"].get(nid, []):
        e = view["edges"][ei]
        p = e["properties"]
        if ticker and p.get("ticker") != ticker:
            continue
        if year and str(p.get("reference_year"))[:4] != str(year)[:4]:
            continue
        edges.append(e)
    return render_neighbors(view, nid, edges, strip_roles, limit=limit, offset=offset)


def render_neighbors(view, nid, edges, strip_roles, limit=30, offset=0):
    """``edges``: the node's incident edges in the view (already ticker=/year= filtered).
    ``view`` only needs ``nodes`` for the node and its neighbours, plus ``query_ticker``."""
    edges = list(edges)
    edges.sort(key=lambda e: (-_year_key(e), str(e["properties"].get("file_date") or "")))
    total = len(edges)
    node = view["nodes"][nid]
    head = f"{node['name']} ({kind_label(node['kind'], strip_roles)}" + (f", sector={node['sector']}" if node.get("sector") else "") + f"): {total} edges"
    if total == 0:
        return head + ". Try dropping the ticker=/year= filter."
    if str(node["kind"]).lower() == "ticker":
        per_metric = {}
        for e in edges:
            other = e["v"] if e["u"] == nid else e["u"]
            p = e["properties"]
            m = per_metric.setdefault(view["nodes"][other]["name"], {
                "pred": pred_label(e["predicate"], strip_roles), "years": {}, "role": p.get("role"),
                "kind": kind_label(view["nodes"][other].get("kind"), strip_roles),
                "latest": -1, "outcome": p.get("outcome"), "has_outcome": "outcome" in p})
            y, v = p.get("reference_year"), p.get("value")
            if y not in (None, ""):
                m["years"].setdefault(str(y), fmt_val(v) if v not in (None, "") else "(no value)")
                m["latest"] = max(m["latest"], _year_key(e))
            elif v not in (None, ""):
                m["years"].setdefault("n/a", fmt_val(v))
        items = sorted(per_metric.items(), key=lambda kv: -kv[1]["latest"])
        window = items[offset:offset + limit]
        lines = [head + f", {len(items)} distinct metrics; showing {offset+1}-{offset+len(window)}"
                 " (newest first). Format: entity [type] | PREDICATE | year:value ... |" + ("" if strip_roles else " role |") + " outcome"]
        for name, m in window:
            ys = " ".join(f"{y}:{v}" for y, v in sorted(m["years"].items(), reverse=True))
            parts = [f"{name} [{m.get('kind') or '-'}]", m["pred"], ys or "-"]
            if not strip_roles:
                parts.append(f"role={m['role'] or '-'}")
            if m["has_outcome"]:
                parts.append(f"outcome={m['outcome']}")
            lines.append(" | ".join(parts))
        if len(items) > offset + limit:
            lines.append(f"(more: offset={offset+limit})")
        if view.get("query_ticker") == node["name"]:
            lines.append("NOTE: these are the TARGET's current facts -- no outcome is shown for the case being "
                         "predicted. Next: CALL|precedent_metrics|contains=Revenue to see which metrics have "
                         "resolved precedents, then precedents|metric=<exact name>.")
        return "\n".join(lines)
    window = edges[offset:offset + limit]
    lines = [head + f"; showing {offset+1}-{offset+len(window)} (newest first)."]
    # same edges in the same order for both graph arms; only the SAR arm gets the headings and role=
    groups = defaultdict(list)
    for e in window:
        role = e["properties"].get("role")
        groups[role if role in ("situation", "action", "result") else "other"].append(
            edge_line(view, e, strip_roles, e["v"] if e["u"] == nid else e["u"]))
    for role in ("situation", "action", "result", "other"):
        if groups.get(role):
            if not strip_roles:
                lines.append(f"[{role.upper()}]")
            lines.extend(groups[role])
    if total > offset + limit:
        lines.append(f"(more: offset={offset+limit}; or filter with ticker=/year=)")
    return "\n".join(lines)


def _case_key(p):
    """One case of a firm: the day its outcome became public. ``file_date`` is not it: a result fact carries the day
    its result was filed, which is also the situation date of the firm's next case, with another outcome."""
    return p.get("ticker"), str(p.get("result_known_date") or p.get("file_date"))[:10]


def tool_precedents(view, metric, strip_roles, year=None, sector=None, limit=25):
    """For a metric: every case with a point-in-time-legal outcome on it, with a yes/no tally."""
    nid = node_id_by_name(view, metric)
    if nid is None:
        return not_found([d["name"] for d in view["nodes"].values()], metric, "metric")
    return render_precedents(view, nid, [view["edges"][ei] for ei in view["adjacency"].get(nid, [])],
                             strip_roles, year=year, sector=sector, limit=limit)


def render_precedents(view, nid, edges, strip_roles, year=None, sector=None, limit=25):
    """``edges``: the metric node's incident edges in the view. ``view`` needs ``nodes`` for the
    metric and the tickers' ``T:`` nodes (for their sector), plus ``query_ticker``."""
    qt = view.get("query_ticker")
    by_case = {}
    for e in edges:
        p = e["properties"]
        tk = p.get("ticker")
        if "outcome" not in p:
            continue
        if year and str(p.get("reference_year"))[:4] != str(year)[:4]:
            continue
        tnid = ticker_node_id(view, tk)
        sec = view["nodes"][tnid].get("sector") if tnid is not None else None
        if sector and sector.lower() not in (sec or "").lower():
            continue
        row = by_case.setdefault(_case_key(p), {"ticker": tk, "sector": sec, "vals": {}, "outcome": p["outcome"], "roles": set(), "latest": -1})
        row["roles"].add(p.get("role") or "-")
        y, v = p.get("reference_year"), p.get("value")
        if y not in (None, ""):
            row["vals"].setdefault(str(y), fmt_val(v) if v not in (None, "") else "(no value)")
            row["latest"] = max(row["latest"], _year_key(e))
    rows = sorted(by_case.values(), key=lambda r: -r["latest"])
    tally = Counter(r["outcome"] for r in rows)
    n_own = sum(1 for r in rows if r["ticker"] == qt)
    own_txt = f", incl. {n_own} of {qt}'s own earlier windows" if n_own else ""
    lines = [f"Precedents for '{view['nodes'][nid]['name']}' (resolved cases whose outcome was public by T-1{own_txt}): "
             f"{len(rows)} cases -> yes={tally.get('yes', 0)} no={tally.get('no', 0)}"]
    if not rows:
        lines.append("No resolved case touches this metric. Call precedent_metrics|contains=<substr> to see "
                     "which metrics DO have precedents, then use one of those names exactly.")
        return "\n".join(lines)
    lines.append("Format: ticker | sector | year:value ... |" + ("" if strip_roles else " role |") + " outcome")
    for r in rows[:limit]:
        ys = " ".join(f"{y}:{v}" for y, v in sorted(r["vals"].items(), reverse=True))
        parts = [r["ticker"], r["sector"] or "-", ys or "-"]
        if not strip_roles:
            parts.append(f"role={'+'.join(sorted(r['roles'], reverse=True))}")
        parts.append(f"outcome={r['outcome']}")
        lines.append(" | ".join(parts))
    if len(rows) > limit:
        lines.append(f"(+{len(rows)-limit} more; add year=/sector= to narrow)")
    return "\n".join(lines)


def tool_precedent_metrics(view, contains=None, sector=None, limit=25, strip_roles=False):
    """Metrics ranked by how many resolved cases (outcome public by T-1) touch them."""
    qt = view.get("query_ticker")
    stats = {}
    for e in view["edges"]:
        p = e["properties"]
        if "outcome" not in p:
            continue
        for nid in (e["u"], e["v"]):
            d = view["nodes"][nid]
            if str(d.get("kind", "")).lower() in ("ticker", "sector"):
                continue
            if contains and contains.lower() not in d["name"].lower():
                continue
            if sector:
                tnid = ticker_node_id(view, p.get("ticker"))
                if sector.lower() not in ((view["nodes"][tnid].get("sector") if tnid else "") or "").lower():
                    continue
            s = stats.setdefault(nid, {"cases": set(), "tickers": set(), "own": 0, "yes": 0, "no": 0})
            key = _case_key(p)
            if key not in s["cases"]:
                s["cases"].add(key)
                s["tickers"].add(p.get("ticker"))
                if p.get("ticker") == qt:
                    s["own"] += 1
                if p.get("outcome") == "yes":
                    s["yes"] += 1
                else:
                    s["no"] += 1
    rows = [(view["nodes"][nid]["name"], view["nodes"][nid].get("kind"), len(s["cases"]), len(s["tickers"]),
             s["yes"], s["no"], s["own"]) for nid, s in stats.items()]
    return render_precedent_metrics(rows, contains=contains, limit=limit, strip_roles=strip_roles)


def render_precedent_metrics(rows, contains=None, limit=25, strip_roles=False):
    """rows: (name, kind, n_cases, n_tickers, n_yes, n_no, n_own) in first-seen order."""
    rows = sorted(rows, key=lambda r: (-r[3], -r[2]))
    if not rows:
        return "No metric in the current view has a resolved precedent" + (f" matching '{contains}'" if contains else "") + "."
    lines = [f"{len(rows)} metric(s) with resolved precedents; top {min(limit, len(rows))}. "
             "Format: metric [type] | n_cases (n_tickers) | yes/no | of which target's own"]
    for name, kind, n_cases, n_tk, yes, no, own in rows[:limit]:
        lines.append(f"{name} [{kind_label(kind, strip_roles)}] | {n_cases} ({n_tk}) | {yes}/{no} | own={own}")
    return "\n".join(lines)


def tool_path(view, entity_a, entity_b, strip_roles, max_hops=4):
    a, b = node_id_by_name(view, entity_a), node_id_by_name(view, entity_b)
    if a is None or b is None:
        return f"ERROR: entity not found: {entity_a if a is None else entity_b}"
    prev, q, depth = {a: None}, deque([a]), {a: 0}
    while q:
        cur = q.popleft()
        if cur == b:
            break
        if depth[cur] >= max_hops:
            continue
        for ei in view["adjacency"].get(cur, []):
            e = view["edges"][ei]
            other = e["v"] if e["u"] == cur else e["u"]
            if other not in prev:
                prev[other] = (cur, ei)
                depth[other] = depth[cur] + 1
                q.append(other)
    if b not in prev:
        return f"No path from {entity_a} to {entity_b} within {max_hops} hops."
    hops, cur = [], b
    while prev[cur] is not None:
        pcur, ei = prev[cur]
        hops.append((pcur, cur, view["edges"][ei]))
        cur = pcur
    hops.reverse()
    return render_path(view, hops, strip_roles)


def render_path(view, hops, strip_roles):
    """hops: [(from_node_id, to_node_id, edge)] in path order."""
    lines = [f"{view['nodes'][a]['name']} -> {view['nodes'][b]['name']}: " + edge_line(view, e, strip_roles) for a, b, e in hops]
    return f"Path ({len(hops)} hops):\n" + "\n".join(lines)


def tool_get_chunks(entity, query_ticker, query_situation_date, query=None, ticker=None,
                    k=3, offset=0, max_chars=1800, current=False):
    """Raw filing text, same T-1 clamp on filing_date. A chunk shows its case's outcome only if
    that outcome was public by T-1 and the chunk is not the target's."""
    qd = as_date(query_situation_date)
    eligible = [c for c in STATE.chunk_store
                if c.get("filing_date") is not None and as_date(c["filing_date"]) <= qd
                and (not ticker or c["ticker"] == ticker)
                and (not current or (c["ticker"] == query_ticker and as_date(c["filing_date"]) == qd))]
    if not eligible:
        return chunks_none(ticker, qd)
    qtext = (query or entity or "").strip()
    if ticker and not query:
        qtext = f"{qtext} revenue results, growth drivers and outlook"
    qv = or_embed([qtext], category="tool_chunk_query")[0]
    scored = sorted(((float(np.dot(qv, c["vec"])), c) for c in eligible), key=lambda x: x[0], reverse=True)
    best = distinct_passages([{**c, "sim": sim} for sim, c in scored[:(offset + k) * CASES_PER_PASSAGE]])[offset:offset + k]
    window = [(c["sim"], c, case_outcome(c["ticker"], c["filing_date"])) for c in best]
    return render_chunks(window, len(eligible), qtext, query_ticker, qd, ticker, current, offset, k, max_chars)


CASES_PER_PASSAGE = 8      # a filing is part of up to 8 stored windows of its firm


def distinct_passages(ranked):
    """The ranked chunks without repeats: a filing's text is stored for each case that holds the filing, so the best
    passage would otherwise fill the whole answer. The earliest case is kept, whose outcome has been public the longest."""
    seen = set()
    return [c for c in ranked if (key := (c["ticker"], c["text"])) not in seen and not seen.add(key)]


def chunks_none(ticker, qd):
    return f"No chunks for ticker={ticker or 'any'} filed on/before {qd}. Drop the ticker filter or check the ticker spelling."


def render_chunks(window, n_eligible, qtext, query_ticker, qd, ticker, current, offset, k, max_chars):
    """window: [(sim, chunk, (case_result, case_result_known_date) or None)]."""
    lines = [f"{n_eligible} eligible chunks (ticker={ticker or 'any'}{', CURRENT window only' if current else ''}); "
             f"top {offset+1}-{offset+len(window)} for query '{qtext}':"]
    for sim, c, info in window:
        oc = ""
        if info and c["ticker"] != query_ticker and info[1] is not None and as_date(info[1]) <= qd:
            oc = f" outcome={info[0]}"
        elif c["ticker"] == query_ticker:
            oc = " (TARGET's own filing -- no outcome shown)"
        lines.append(f"--- [{c['ticker']} filed {str(c['filing_date'])[:10]} chunk {c.get('chunk_id')} sim={sim:.2f}]{oc}")
        lines.append(c["text"][:max_chars])
    if n_eligible > offset + k:
        lines.append(f"(more: offset={offset+k})")
    return "\n".join(lines)
