"""The exploration tools, answered by Cypher queries on LadybugDB.

Same names, arguments and output text as ``explore.py`` (the in-memory version, kept for
comparison). What moved into the database is the searching: finding the node, the T-1 clamp,
incident edges, aggregation, shortest path and vector similarity. The text rendering is shared,
so both backends print identical results for the same graph.

The point-in-time rule is applied inside every query:

* a FACT is visible only if ``file_date <= T-1``;
* its ``outcome`` is returned only if ``result_known_date <= T-1``.

Role labels are returned by the queries but dropped by the shared renderers when
``strip_roles`` is set, exactly as in memory.
"""
from __future__ import annotations

import re
import threading

from ..graph.ladybug_store import connect, get_meta, rows
from ..llm import or_embed
from ..utils import as_date
from .explore import (
    CASES_PER_PASSAGE,
    chunks_none,
    distinct_passages,
    kind_label,
    not_found,
    render_chunks,
    render_neighbors,
    render_path,
    render_precedent_metrics,
    render_precedents,
    render_scan,
)

_VISIBLE = "f.file_date IS NOT NULL AND f.file_date <= $qd"
_PUBLIC = "f.result_known_date IS NOT NULL AND f.result_known_date <= $qd"
_FACT_COLS = ("f.idx AS idx, a.id AS u, b.id AS v, f.predicate AS predicate, f.ticker AS ticker, f.role AS role, "
              "f.value AS value, f.reference_year AS reference_year, f.period_end AS period_end, f.file_date AS file_date, "
              "f.result_known_date AS result_known_date, "
              f"CASE WHEN {_PUBLIC} THEN f.outcome ELSE NULL END AS outcome, {_PUBLIC} AS outcome_public")

_DBS: dict[str, object] = {}
_DB_LOCK = threading.Lock()
_LOCAL = threading.local()


def get_connection(db_path):
    """One Database per process and one Connection per thread (connections are not shared)."""
    import ladybug
    with _DB_LOCK:
        if db_path not in _DBS:
            _DBS[db_path], _ = connect(db_path)
    conns = getattr(_LOCAL, "conns", None)
    if conns is None:
        conns = _LOCAL.conns = {}
    if db_path not in conns:
        conns[db_path] = ladybug.Connection(_DBS[db_path])
    return conns[db_path]


def close_all():
    with _DB_LOCK:
        _DBS.clear()
    if getattr(_LOCAL, "conns", None):
        _LOCAL.conns.clear()


class LadybugView:
    """A point-in-time view: (database, target ticker, T-1). Nothing is materialised."""

    def __init__(self, db_path, query_ticker, query_situation_date, conn=None, shuffle=None):
        self.db_path = db_path
        self.query_ticker = query_ticker
        self.qd = as_date(query_situation_date)
        self.conn = conn or get_connection(db_path)
        self.shuffle = shuffle   # RoleShuffle for the shuffled-role control arm, else None

    def with_shuffle(self, shuffle):
        return LadybugView(self.db_path, self.query_ticker, self.qd, conn=self.conn, shuffle=shuffle)

    def n_edges(self):
        """Number of FACT edges visible at T-1 (the in-memory view's ``len(view["edges"])``)."""
        return self.q(f"MATCH ()-[f:FACT]->() WHERE {_VISIBLE} RETURN count(f) AS n")[0]["n"]

    def q(self, query, **params):
        return rows(self.conn, query, {"qd": self.qd, **params})


# ---- helpers ---------------------------------------------------------------------------------
def _edge(r):
    props = {"ticker": r["ticker"], "role": r["role"], "value": r["value"], "reference_year": r["reference_year"],
             "period_end": r["period_end"], "file_date": r["file_date"]}
    props = {k: v for k, v in props.items() if v is not None}
    if r["outcome_public"]:
        props["outcome"], props["result_known_date"] = r["outcome"], r["result_known_date"]
    return {"u": r["u"], "v": r["v"], "predicate": r["predicate"], "properties": props}


def _nodes(lv, ids):
    if not ids:
        return {}
    res = lv.q("MATCH (n:FlatNode) WHERE n.id IN $ids RETURN n.id AS id, n.name AS name, n.kind AS kind, n.sector AS sector",
               ids=list(ids))
    return {r["id"]: {k: r[k] for k in ("name", "kind", "sector") if r[k] is not None} for r in res}


def _sub_view(lv, edges, extra_ids=()):
    ids = {e["u"] for e in edges} | {e["v"] for e in edges} | set(extra_ids)
    return {"nodes": _nodes(lv, ids), "edges": [], "query_ticker": lv.query_ticker}


def _typed(lv, view, edges):
    """What the arm may see of the typing: unchanged, or with shuffled roles for the control arm."""
    if lv.shuffle is None:
        return view, edges
    nodes = {i: ({**d, "kind": kind_label(d.get("kind"), True)}) for i, d in view["nodes"].items()}
    return {**view, "nodes": nodes}, [lv.shuffle.edge(e, view["nodes"][e["v"]]["name"]) for e in edges]


def _visible_names(lv):
    return [r["name"] for r in lv.q(f"MATCH (n:FlatNode)-[f:FACT]-() WHERE {_VISIBLE} RETURN DISTINCT n.name AS name")]


def resolve_node(lv, name):
    """Exact name, then space/case-insensitive, then the ticker node -- among nodes in the view."""
    if not name:
        return None
    key = "".join(name.lower().split())
    hits = lv.q(f"MATCH (n:FlatNode)-[f:FACT]-() WHERE {_VISIBLE} AND (n.name = $name OR "
                "regexp_replace(lower(n.name), '[[:space:]]', '', 'g') = $key) "
                "RETURN n.id AS id, n.name = $name AS exact, min(f.idx) AS first ORDER BY exact DESC, first",
                name=name, key=key)
    if hits:
        return hits[0]["id"]
    t = lv.q(f"MATCH (n:FlatNode {{id: $id}})-[f:FACT]-() WHERE {_VISIBLE} RETURN n.id AS id LIMIT 1", id=f"T:{name}")
    return t[0]["id"] if t else None


def _incident(lv, nid, extra_where="", **params):
    return [_edge(r) for r in lv.q(
        f"MATCH (a:FlatNode)-[f:FACT]->(b:FlatNode) WHERE (a.id = $nid OR b.id = $nid) AND {_VISIBLE} {extra_where} "
        f"RETURN {_FACT_COLS} ORDER BY f.idx", nid=nid, **params)]


# ---- tools -----------------------------------------------------------------------------------
def tool_scan_entities(lv, contains=None, sector=None, kind=None, limit=40, offset=0, strip_roles=False):
    where = [_VISIBLE]
    if contains:
        where.append("lower(n.name) CONTAINS $contains")
    if sector:
        where.append("n.sector IS NOT NULL AND lower(n.sector) CONTAINS $sector")
    if kind:
        # the untyped arm sees ActionType as Entity, so it filters on that collapsed type too
        where.append("(CASE WHEN $strip AND lower(n.kind) IN ['actiontype', 'situationtype'] THEN 'entity' ELSE lower(n.kind) END) = $kind")
    res = lv.q(f"MATCH (n:FlatNode)-[f:FACT]-(:FlatNode) WHERE {' AND '.join(where)} "
               "RETURN n.name AS name, n.kind AS kind, n.sector AS sector, count(DISTINCT f.ticker) AS n_tk, "
               f"count(f) AS n_edges, sum(CASE WHEN {_PUBLIC} THEN 1 ELSE 0 END) AS n_out",
               contains=(contains or "").lower(), sector=(sector or "").lower(), kind=(kind or "").lower(), strip=bool(strip_roles))
    return render_scan([(r["name"], r["kind"], r["sector"], r["n_tk"], r["n_edges"], r["n_out"]) for r in res], offset, limit,
                       strip_roles)


def tool_neighbors(lv, entity, strip_roles, ticker=None, year=None, limit=30, offset=0):
    nid = resolve_node(lv, entity)
    if nid is None:
        return not_found(_visible_names(lv), entity)
    extra = ""
    if ticker:
        extra += " AND f.ticker = $ticker"
    if year:
        extra += " AND substring(f.reference_year, 1, 4) = $year"
    edges = _incident(lv, nid, extra, ticker=ticker or "", year=str(year)[:4] if year else "")
    view, edges = _typed(lv, _sub_view(lv, edges, [nid]), edges)
    return render_neighbors(view, nid, edges, strip_roles, limit=limit, offset=offset)


def tool_precedents(lv, metric, strip_roles, year=None, sector=None, limit=25):
    nid = resolve_node(lv, metric)
    if nid is None:
        return not_found(_visible_names(lv), metric, "metric")
    edges = _incident(lv, nid, f"AND {_PUBLIC}")
    tickers = {e["properties"].get("ticker") for e in edges}
    view, edges = _typed(lv, _sub_view(lv, edges, [nid] + [f"T:{t}" for t in tickers if t]), edges)
    return render_precedents(view, nid, edges, strip_roles,
                             year=year, sector=sector, limit=limit)


def tool_precedent_metrics(lv, contains=None, sector=None, limit=25, strip_roles=False):
    where = [_VISIBLE, _PUBLIC, "NOT lower(n.kind) IN ['ticker', 'sector']"]
    if contains:
        where.append("lower(n.name) CONTAINS $contains")
    tks = []
    if sector:
        tks = [r["tk"] for r in lv.q("MATCH (t:FlatNode) WHERE t.id STARTS WITH 'T:' AND t.sector IS NOT NULL "
                                       "AND lower(t.sector) CONTAINS $sector RETURN substring(t.id, 3, size(t.id)) AS tk",
                                       sector=sector.lower())]
        where.append("f.ticker IN $tks")
    res = lv.q(f"MATCH (n:FlatNode)-[f:FACT]-(:FlatNode) WHERE {' AND '.join(where)} "
               "WITH n, f.ticker AS tk, f.result_known_date AS rk, f.outcome AS oc, min(f.idx) AS i "
               "RETURN n.name AS name, n.kind AS kind, count(*) AS n_cases, count(DISTINCT tk) AS n_tk, "
               "sum(CASE WHEN oc = 'yes' THEN 1 ELSE 0 END) AS yes, sum(CASE WHEN oc = 'yes' THEN 0 ELSE 1 END) AS no, "
               "sum(CASE WHEN tk = $qt THEN 1 ELSE 0 END) AS own, min(i) AS first ORDER BY first",
               contains=(contains or "").lower(), tks=tks, qt=lv.query_ticker)
    return render_precedent_metrics([(r["name"], r["kind"], r["n_cases"], r["n_tk"], r["yes"], r["no"], r["own"]) for r in res],
                                    contains=contains, limit=limit, strip_roles=strip_roles)


def tool_path(lv, entity_a, entity_b, strip_roles, max_hops=4):
    a, b = resolve_node(lv, entity_a), resolve_node(lv, entity_b)
    if a is None or b is None:
        return f"ERROR: entity not found: {entity_a if a is None else entity_b}"
    if a == b:
        return render_path({"nodes": {}}, [], strip_roles)
    res = lv.q(f"MATCH (x:FlatNode {{id: $a}})-[e:FACT* SHORTEST 1..{int(max_hops)} (f, n | WHERE {_VISIBLE})]-(y:FlatNode {{id: $b}}) "
               "RETURN properties(nodes(e), 'id') AS mids, properties(rels(e), 'idx') AS idxs LIMIT 1", a=a, b=b)
    if not res:
        return f"No path from {entity_a} to {entity_b} within {max_hops} hops."
    path_ids = [a] + list(res[0]["mids"]) + [b]
    edges = {r["idx"]: _edge(r) for r in lv.q(
        f"MATCH (a:FlatNode)-[f:FACT]->(b:FlatNode) WHERE f.idx IN $idxs RETURN {_FACT_COLS}", idxs=list(res[0]["idxs"]))}
    found = [edges[ix] for ix in res[0]["idxs"]]
    view, found = _typed(lv, _sub_view(lv, found), found)
    return render_path(view, [(path_ids[i], path_ids[i + 1], e) for i, e in enumerate(found)], strip_roles)


def _chunk_dim(lv):
    d = get_meta(lv.conn, "chunk_dim")
    if d is None:
        raise RuntimeError("no chunks stored in the LadybugDB file")
    return int(d)


_CHUNK_OUT = ("c.id AS id, c.ticker AS ticker, c.filing_date AS filing_date, c.chunk_id AS chunk_id, c.text AS text, "
              "s.id AS case_id, s.outcome AS case_outcome, s.result_known_date AS case_rk")


def tool_get_chunks(lv, entity, query=None, ticker=None, k=3, offset=0, max_chars=1800, current=False):
    """Raw filing text, ranked by cosine similarity inside the database."""
    where = ["c.filing_date IS NOT NULL AND c.filing_date <= $qd"]
    if ticker:
        where.append("c.ticker = $ticker")
    if current:
        where.append("c.ticker = $qt AND c.filing_date = $qd")
    w = " AND ".join(where)
    n_eligible = lv.q(f"MATCH (c:Chunk) WHERE {w} RETURN count(*) AS n", ticker=ticker or "", qt=lv.query_ticker)[0]["n"]
    if not n_eligible:
        return chunks_none(ticker, lv.qd)
    qtext = (query or entity or "").strip()
    if ticker and not query:
        qtext = f"{qtext} revenue results, growth drivers and outlook"
    qv = [float(x) for x in or_embed([qtext], category="tool_chunk_query")[0]]
    dim = _chunk_dim(lv)
    # Two steps: joining the cases first carries every vector through the join, minutes per call on a full study.
    ranked = lv.q(f"MATCH (c:Chunk) WHERE {w} "
                  f"RETURN c.id AS id, array_cosine_similarity(CAST(c.vec AS DOUBLE[{dim}]), CAST($qv AS DOUBLE[{dim}])) AS sim "
                  "ORDER BY sim DESC, id LIMIT $lim",
                  ticker=ticker or "", qt=lv.query_ticker, qv=qv, lim=(int(offset) + int(k)) * CASES_PER_PASSAGE)
    found = {r["id"]: r for r in lv.q("MATCH (c:Chunk) WHERE c.id IN $ids "
                                      "OPTIONAL MATCH (s:SarCase) WHERE s.ticker = c.ticker AND s.situation_date = c.filing_date "
                                      f"RETURN {_CHUNK_OUT}", ids=[r["id"] for r in ranked])}
    res = distinct_passages([{**found[r["id"]], "sim": r["sim"]} for r in ranked])[int(offset):int(offset) + int(k)]
    window = [(r["sim"], r, (r["case_outcome"], r["case_rk"]) if r["case_id"] is not None else None) for r in res]
    return render_chunks(window, n_eligible, qtext, lv.query_ticker, lv.qd, ticker, current, offset, k, max_chars)


def case_chunks(conn, ticker, situation_date, query_vec, per_case):
    """The ``per_case`` chunks of one case most similar to ``query_vec`` (plaintext arm's precedent text)."""
    dim = get_meta(conn, "chunk_dim")
    if dim is None:
        return []
    return rows(conn, f"MATCH (c:Chunk) WHERE c.ticker = $tk AND c.filing_date = $sd "
                      f"RETURN c.text AS text, array_cosine_similarity(CAST(c.vec AS DOUBLE[{int(dim)}]), "
                      f"CAST($qv AS DOUBLE[{int(dim)}])) AS sim ORDER BY sim DESC, c.id LIMIT $k",
                {"tk": ticker, "sd": as_date(situation_date), "qv": [float(x) for x in query_vec], "k": int(per_case)})


def text_precedents(conn, query_ticker, qd, k, query_vec, passages=4):
    """The ``k`` resolved cases whose filing text is most similar to the target's own: [(similarity, case id)]. Nothing from
    the graph is used. The target's ``passages`` best passages for ``query_vec`` are the query, and every case counts with
    its best passage. The cases of one company share filings, so a passage counts once, for the oldest case that has it:
    there it was new."""
    dim = get_meta(conn, "chunk_dim")
    if dim is None:
        return []
    dim, qd = int(dim), as_date(qd)
    cosine = f"array_cosine_similarity(CAST(c.vec AS DOUBLE[{dim}]), CAST($qv AS DOUBLE[{dim}])) AS sim"
    own = rows(conn, f"MATCH (c:Chunk) WHERE c.ticker = $tk AND c.filing_date = $qd RETURN c.vec AS vec, {cosine} ORDER BY sim DESC, c.id LIMIT $n",
               {"tk": query_ticker, "qd": qd, "qv": [float(x) for x in query_vec], "n": int(passages)})
    if not own:
        return []
    vecs = [[x / (sum(y * y for y in r["vec"]) ** 0.5 or 1.0) for x in r["vec"]] for r in own]
    query = [sum(col) / len(vecs) for col in zip(*vecs)]
    limit, best = 60 * k, {}
    while True:
        found = rows(conn, "MATCH (c:Chunk) WHERE c.result_known_date IS NOT NULL AND c.result_known_date <= $qd "
                           f"RETURN c.id AS id, c.ticker AS ticker, c.filing_date AS fd, c.text AS text, {cosine} ORDER BY sim DESC, id LIMIT $n",
                     {"qd": qd, "qv": query, "n": limit})
        oldest = {}
        for r in found:
            key = (r["ticker"], r["text"])
            if key not in oldest or r["fd"] < oldest[key]["fd"]:
                oldest[key] = r
        best = {}
        for r in oldest.values():
            cid = f"C:{r['ticker']}@{as_date(r['fd'])}"
            best[cid] = max(best.get(cid, -1.0), r["sim"])
        if len(best) >= k or len(found) < limit:
            return sorted(((s, c) for c, s in best.items()), key=lambda x: (-x[0], x[1]))[:k]
        limit *= 4


# ---- meta-path precedent retrieval on the case tables ------------------------------------------
def case_profiles(conn, qd, case_ids=None):
    """Meta-path features of every case visible at T-1 (situation_date <= T-1, known_at clamp):
    REPORTS metrics with the sign of their latest YoY, SHOWS situation types, TOOK action types, CITES entities."""
    from collections import defaultdict
    qd = as_date(qd)
    filt = "c.situation_date <= $qd" + (" AND c.id IN $ids" if case_ids is not None else "")
    params = {"qd": qd, "ids": list(case_ids or [])}
    prof = {r["id"]: {"metrics": {}, "situations": set(), "actions": set(), "cites": set(), "sector": r["sector"],
                      "target_quarter": r["tq"], "result_form": r["rf"], "ticker": r["ticker"],
                      "outcome_public": r["rk"] is not None and r["rk"] <= qd,
                      "outcome": r["oc"] if r["rk"] is not None and r["rk"] <= qd else None, "date": r["sd"]}
            for r in rows(conn, f"MATCH (c:SarCase) WHERE {filt} RETURN c.id AS id, c.ticker AS ticker, c.sector AS sector, "
                                "c.target_quarter AS tq, c.result_form AS rf, c.result_known_date AS rk, c.outcome AS oc, "
                                "c.situation_date AS sd", params)}
    latest = defaultdict(dict)
    for r in rows(conn, f"MATCH (c:SarCase)-[r:REPORTS]->(m:Entity) WHERE {filt} AND (r.known_at IS NULL OR r.known_at <= $qd) "
                        "AND r.yoy_pct IS NOT NULL RETURN c.id AS cid, m.id AS mid, r.yoy_pct AS yoy, r.period_end AS pe "
                        "ORDER BY r.idx", params):
        cur = latest[r["cid"]].get(r["mid"])
        if cur is None or str(r["pe"] or "") > str(cur[1] or ""):
            latest[r["cid"]][r["mid"]] = (1 if r["yoy"] > 0 else -1, r["pe"])
    for cid, m in latest.items():
        if cid in prof:
            prof[cid]["metrics"] = m
    for rel, key in (("SHOWS", "situations"), ("TOOK", "actions"), ("CITES", "cites")):
        for r in rows(conn, f"MATCH (c:SarCase)-[:{rel}]->(x) WHERE {filt} RETURN c.id AS cid, x.id AS xid", params):
            if r["cid"] in prof:
                prof[r["cid"]][key].add(r["xid"])
    return prof


def case_cosines(conn, target_cid, qd):
    dim = get_meta(conn, "case_dim")
    if dim is None:
        return {}
    res = rows(conn, f"MATCH (t:SarCase {{id: $tid}}), (c:SarCase) WHERE c.id <> t.id AND c.situation_date <= $qd "
                     "AND t.embedding IS NOT NULL AND c.embedding IS NOT NULL "
                     f"RETURN c.id AS id, array_cosine_similarity(CAST(t.embedding AS DOUBLE[{int(dim)}]), "
                     f"CAST(c.embedding AS DOUBLE[{int(dim)}])) AS cos", {"tid": target_cid, "qd": as_date(qd)})
    return {r["id"]: r["cos"] for r in res}


def metapath_precedents(conn, query_ticker, qd, target_cid, k=5, sector=None, include_own=True, weights=None):
    """Same scoring as ``graph.case_graph.metapath_precedents``, with the features and the cosine
    computed by the database. Returns [(score, case_id, parts)]."""
    from ..graph.case_graph import score_metapath
    prof = case_profiles(conn, qd)
    if target_cid not in prof:
        return None
    cos = case_cosines(conn, target_cid, qd)
    cands = []
    for cid, p in prof.items():
        if cid == target_cid or not p["outcome_public"]:
            continue
        if not include_own and p["ticker"] == query_ticker:
            continue
        if sector and sector.lower() not in (p["sector"] or "").lower():
            continue
        cands.append((cid, p, cos.get(cid)))
    return score_metapath(prof[target_cid], cands, k=k, weights=weights)


# ---- paths: situation -> action -> result across companies ---------------------------------------
def _tally(cases):
    yes = sum(p["outcome"] == "yes" for p in cases.values())
    return f"yes {yes}, no {len(cases) - yes}"


def tool_paths(lv, strip_roles, start=None, through=None, shuffle=None, max_actions=8, examples=3):
    """Paths in the case graph: a node the target shares (a situation type), through a second one (an action type), to
    the outcomes of the resolved cases that have both, whatever the company. Both graph arms get the same lines; the
    SAR arm also gets the role of each node."""
    prof = case_profiles(lv.conn, lv.qd)
    target = prof.get(f"C:{lv.query_ticker}@{lv.qd}")
    if target is None:
        return f"ERROR: no case for {lv.query_ticker} at {lv.qd}"
    pool = {cid: p for cid, p in prof.items() if p["outcome"] in ("yes", "no")}
    known = {x[2:]: x for p in prof.values() for x in p["situations"] | p["actions"]}
    asked = {}
    for arg, name in (("from", start), ("through", through)):
        if name:
            asked[arg] = known.get(re.sub(r"[^A-Z]+", "_", name.upper()).strip("_"))
            if asked[arg] is None:
                return f"ERROR: '{name}' is not a shared node. Shared nodes: {', '.join(sorted(known))}"

    def has(p, x):
        return x in p["situations"] or x in p["actions"]

    def show(x):
        role = "situation" if x.startswith("X:") else "action"
        if shuffle is not None:
            role = shuffle.role(lv.query_ticker, x[2:], role)
        return x[2:] if strip_roles else f"[{role.upper()}] {x[2:]}"
    result = "outcomes" if strip_roles else "[RESULT] outcomes"

    def line(nodes, versus=""):
        hits = {cid: p for cid, p in pool.items() if all(has(p, x) for x in nodes)}
        if not hits:
            return " -> ".join(map(show, nodes)) + f" -> {result}: no resolved case yet"
        near = sorted(hits.items(), key=lambda kv: (-len(kv[1]["situations"] & target["situations"]) - len(kv[1]["actions"] & target["actions"]),
                                                    -kv[1]["date"].toordinal(), kv[0]))
        # different companies: the same one several times is one example
        picked = list({p["ticker"]: p for _, p in reversed(near)}.values())[::-1][:examples]
        return (" -> ".join(map(show, nodes)) + f" -> {result}: {_tally(hits)} ({len(hits)} cases, {len({p['ticker'] for p in hits.values()})} companies)"
                + versus + " | closest: " + "; ".join(f"{p['ticker']} filed {p['date']} outcome={p['outcome']}" for p in picked))
    states = sorted(target["situations"], key=lambda x: (not x.startswith("X:GROWTH"), x))
    first = asked.get("from") or (states[0] if states else None)
    lines = [f"PATHS through shared nodes to the outcomes of the resolved cases (public by {lv.qd}). yes = the revenue change beat its bar."]
    if asked:
        lines.append(line([x for x in (first, asked.get("through")) if x]))
        return "\n".join(lines)
    lines += [line([x]) for x in states]
    if first:
        acts = sorted(target["actions"], key=lambda a: (-sum(has(p, first) and has(p, a) for p in pool.values()), a))[:max_actions]
        for a in acts:
            rest = {cid: p for cid, p in pool.items() if has(p, first) and not has(p, a)}
            lines.append(line([first, a], f"; without {a[2:]}: {_tally(rest)}"))
    return "\n".join(lines)
