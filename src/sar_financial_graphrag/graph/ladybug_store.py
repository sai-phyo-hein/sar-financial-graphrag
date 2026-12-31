"""LadybugDB persistence (embedded Cypher graph database, ``pip install ladybug``).

Three things are stored, all from the same run:

* the **case graph** (the HIN under study), in typed tables::

    (Company)-[:IN_SECTOR]->(Sector)
    (Company)-[:HAS_CASE]->(SarCase)
    (SarCase)-[:PRECEDES]->(SarCase)
    (SarCase)-[:REPORTS | :RESULTED_IN | :CITES | :ACTS_ON]->(Entity)
    (SarCase)-[:SHOWS]->(SituationType)
    (SarCase)-[:TOOK]->(ActionType)

  (``Case`` is a reserved word in Cypher, so the case node table is ``SarCase``.)

* the **flat projection** the exploration tools walk: ``(FlatNode)-[:FACT]->(FlatNode)``, one FACT per
  Ticker -> Entity edge with its ``file_date``, ``result_known_date`` and ``outcome``;

* the **text chunks** with their embeddings: ``Chunk``.

Every relationship keeps ``idx``, its position in the in-memory graph, so query results can be
ordered exactly like the in-memory tools order them. Vectors are stored as ``DOUBLE[]`` lists and
cast to fixed-size arrays at query time (dimensions are kept in the ``Meta`` table).
"""
from __future__ import annotations

import os
import shutil

from ..runtime import log_only, say, warn
from ..utils import as_date

NODE_TABLES = {
    "Company": "id STRING PRIMARY KEY, name STRING, sector STRING",
    "Sector": "id STRING PRIMARY KEY, name STRING",
    "SarCase": ("id STRING PRIMARY KEY, ticker STRING, situation_date DATE, result_known_date DATE, outcome STRING, "
                "sector STRING, fiscal STRING, target_year INT64, target_quarter INT64, result_form STRING, "
                "situation_form STRING, embedding DOUBLE[]"),
    "Entity": "id STRING PRIMARY KEY, name STRING, kind STRING",
    "ActionType": "id STRING PRIMARY KEY, name STRING",
    "SituationType": "id STRING PRIMARY KEY, name STRING",
    "FlatNode": "id STRING PRIMARY KEY, name STRING, kind STRING, sector STRING",
    "Chunk": ("id INT64 PRIMARY KEY, ticker STRING, filing_date DATE, chunk_id INT64, text STRING, "
              "result_known_date DATE, vec DOUBLE[]"),
    "Meta": "key STRING PRIMARY KEY, value INT64",
}
_FACT_PROPS = ("idx INT64, ticker STRING, value DOUBLE, period_end STRING, reference_year STRING, prior_value DOUBLE, "
               "yoy_pct DOUBLE, source STRING, known_at DATE, original_predicate STRING")
REL_TABLES = {
    "IN_SECTOR": ("Company", "Sector", "idx INT64, ticker STRING"),
    "HAS_CASE": ("Company", "SarCase", "idx INT64, ticker STRING, situation_date DATE"),
    "PRECEDES": ("SarCase", "SarCase", "idx INT64, ticker STRING, gap_days INT64"),
    "REPORTS": ("SarCase", "Entity", _FACT_PROPS),
    "RESULTED_IN": ("SarCase", "Entity", _FACT_PROPS),
    "SHOWS": ("SarCase", "SituationType", "idx INT64, ticker STRING"),
    "TOOK": ("SarCase", "ActionType", "idx INT64, ticker STRING, description STRING, target STRING, target_kind STRING, "
                                      "date STRING, original_predicate STRING"),
    "ACTS_ON": ("SarCase", "Entity", "idx INT64, ticker STRING, action_type STRING"),
    "CITES": ("SarCase", "Entity", "idx INT64, ticker STRING, original_predicate STRING, date STRING"),
    "FACT": ("FlatNode", "FlatNode", "idx INT64, predicate STRING, ticker STRING, role STRING, value STRING, "
                                     "reference_year STRING, period_end STRING, file_date DATE, result_known_date DATE, "
                                     "outcome STRING"),
}
CASE_RELS = ("IN_SECTOR", "HAS_CASE", "PRECEDES", "REPORTS", "RESULTED_IN", "SHOWS", "TOOK", "ACTS_ON", "CITES")
_KIND_TO_TABLE = {"Company": "Company", "Sector": "Sector", "Case": "SarCase", "ActionType": "ActionType", "SituationType": "SituationType"}


def _ladybug():
    import ladybug
    return ladybug


def table_of(node):
    return _KIND_TO_TABLE.get(node.get("kind"), "Entity")


def _date_or_none(x):
    if x in (None, ""):
        return None
    try:
        return as_date(x)
    except Exception:
        return None


def _float_or_none(x):
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def _str_or_none(x):
    return None if x in (None, "") else str(x)


def check_file_path(db_path):
    """The database must be a file on disk: an empty path or ``:memory:`` would open LadybugDB's
    in-memory mode, which this package never uses."""
    p = (db_path or "").strip() if isinstance(db_path, str) else db_path
    if not p or str(p).strip().lower() == ":memory:":
        raise ValueError(f"LadybugDB must be a file on disk, got {db_path!r}: set LADYBUG_DB_PATH to a file path "
                         "or leave it unset for OUTPUT_DIR/RUN_ID/case_graph.lbdb")
    return str(p)


def connect(db_path, fresh=False):
    """Open (or create) the database file; ``fresh=True`` deletes an existing one first."""
    db_path = check_file_path(db_path)
    lb = _ladybug()
    if fresh:
        for p in (db_path, db_path + ".wal", db_path + ".shadow"):
            if os.path.isdir(p):
                shutil.rmtree(p)
            elif os.path.exists(p):
                os.remove(p)
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    db = lb.Database(db_path)
    return db, lb.Connection(db)


def rows(conn, query, params=None):
    """Run a query and return a list of dicts."""
    res = conn.execute(query, params or {})
    cols = res.get_column_names()
    out = []
    while res.has_next():
        out.append(dict(zip(cols, res.get_next())))
    return out


def create_schema(conn):
    for name, cols in NODE_TABLES.items():
        conn.execute(f"CREATE NODE TABLE IF NOT EXISTS {name}({cols})")
    for name, (src, dst, cols) in REL_TABLES.items():
        conn.execute(f"CREATE REL TABLE IF NOT EXISTS {name}(FROM {src} TO {dst}, {cols})")


def _columns(table, is_rel):
    spec = REL_TABLES[table][2] if is_rel else NODE_TABLES[table]
    return [c.strip().split()[0] for c in spec.split(",") if c.strip() and not c.strip().startswith("PRIMARY")]


def _bulk_insert(conn, table, data, is_rel=False):
    """COPY from a DataFrame (fast); falls back to parameterised CREATEs (robust to all-NULL columns)."""
    if not data:
        return
    import pandas as pd
    cols = (["from", "to"] if is_rel else []) + _columns(table, is_rel)
    data = [{c: r.get(c) for c in cols} for r in data]
    try:
        df = pd.DataFrame(data, columns=cols)  # noqa: F841 -- read by name inside the COPY statement
        conn.execute(f"COPY {table} FROM df")
        return
    except Exception as e:
        log_only(f"[ladybug] COPY {table} failed ({str(e)[:120]}); inserting row by row")
    if is_rel:
        src, dst, _ = REL_TABLES[table]
        props = cols[2:]
        q = (f"MATCH (a:{src} {{id: $from}}), (b:{dst} {{id: $to}}) "
             f"CREATE (a)-[:{table} {{{', '.join(f'{k}: ${k}' for k in props)}}}]->(b)")
    else:
        q = f"CREATE (:{table} {{{', '.join(f'{k}: ${k}' for k in cols)}}})"
    for r in data:
        conn.execute(q, r)


def _set_meta(conn, key, value):
    conn.execute("MERGE (m:Meta {key: $k}) SET m.value = $v", {"k": key, "v": int(value)})


def get_meta(conn, key):
    r = rows(conn, "MATCH (m:Meta {key: $k}) RETURN m.value AS v", {"k": key})
    return r[0]["v"] if r else None


# ---- writers ----------------------------------------------------------------------------------
def _node_row(nid, d):
    t = table_of(d)
    if t == "Company":
        return t, {"id": nid, "name": d.get("name"), "sector": d.get("sector")}
    if t in ("Sector", "ActionType", "SituationType"):
        return t, {"id": nid, "name": d.get("name")}
    if t == "SarCase":
        tl = d.get("target_label")
        emb = d.get("embedding")
        return t, {"id": nid, "ticker": d.get("ticker"), "situation_date": _date_or_none(d.get("situation_date")),
                   "result_known_date": _date_or_none(d.get("result_known_date")), "outcome": d.get("outcome"),
                   "sector": d.get("sector"), "fiscal": d.get("fiscal"),
                   "target_year": int(tl[0]) if tl else None, "target_quarter": int(tl[1]) if tl else None,
                   "result_form": d.get("result_form"), "situation_form": d.get("situation_form"),
                   "embedding": [float(x) for x in emb] if emb is not None else None}
    return t, {"id": nid, "name": d.get("name"), "kind": d.get("kind")}


def _case_rel_row(i, e):
    p = e["properties"]
    pred = e["predicate"]
    row = {"from": e["u"], "to": e["v"], "idx": i, "ticker": p.get("ticker")}
    if pred == "HAS_CASE":
        row["situation_date"] = _date_or_none(p.get("situation_date"))
    elif pred == "PRECEDES":
        row["gap_days"] = p.get("gap_days")
    elif pred in ("REPORTS", "RESULTED_IN"):
        row.update({"value": _float_or_none(p.get("value")), "period_end": _str_or_none(p.get("period_end")),
                    "reference_year": _str_or_none(p.get("reference_year")), "prior_value": _float_or_none(p.get("prior_value")),
                    "yoy_pct": _float_or_none(p.get("yoy_pct")), "source": p.get("source"),
                    "known_at": _date_or_none(p.get("known_at")), "original_predicate": p.get("original_predicate")})
    elif pred == "TOOK":
        row.update({"description": p.get("description"), "target": p.get("target"), "target_kind": p.get("target_kind"),
                    "date": _str_or_none(p.get("date")), "original_predicate": p.get("original_predicate")})
    elif pred == "ACTS_ON":
        row["action_type"] = p.get("action_type")
    elif pred == "CITES":
        row.update({"original_predicate": p.get("original_predicate"), "date": _str_or_none(p.get("date"))})
    return row


def write_case_graph(cg, conn):
    nodes_by_table, rels_by_table = {}, {}
    for nid, d in cg["nodes"].items():
        t, row = _node_row(nid, d)
        nodes_by_table.setdefault(t, []).append(row)
    for i, e in enumerate(cg["edges"]):
        if e["predicate"] in CASE_RELS:
            rels_by_table.setdefault(e["predicate"], []).append(_case_rel_row(i, e))
    for t, data in nodes_by_table.items():
        _bulk_insert(conn, t, data)
    for t, data in rels_by_table.items():
        _bulk_insert(conn, t, data, is_rel=True)
        stored = rows(conn, f"MATCH ()-[r:{t}]->() RETURN count(r) AS n")[0]["n"]
        if stored != len(data):          # an edge to a node of another table is dropped without an error
            warn(f"[ladybug] {t}: only {stored} of {len(data)} edges were stored")
    dims = [len(d["embedding"]) for d in cg["nodes"].values() if d.get("kind") == "Case" and d.get("embedding") is not None]
    if dims:
        _set_meta(conn, "case_dim", dims[0])
    return {t: len(r) for t, r in {**nodes_by_table, **rels_by_table}.items()}


def write_flat_graph(fg, conn):
    """The Ticker -> Entity projection (``project_flat``) that the exploration tools walk."""
    nodes = [{"id": nid, "name": d.get("name"), "kind": d.get("kind"), "sector": d.get("sector")} for nid, d in fg["nodes"].items()]
    facts = []
    for i, e in enumerate(fg["edges"]):
        p = e["properties"]
        facts.append({"from": e["u"], "to": e["v"], "idx": i, "predicate": e["predicate"], "ticker": p.get("ticker"),
                      "role": p.get("role"), "value": _str_or_none(p.get("value")),
                      "reference_year": _str_or_none(p.get("reference_year")), "period_end": _str_or_none(p.get("period_end")),
                      "file_date": _date_or_none(p.get("file_date")), "result_known_date": _date_or_none(p.get("result_known_date")),
                      "outcome": p.get("outcome")})
    _bulk_insert(conn, "FlatNode", nodes)
    _bulk_insert(conn, "FACT", facts, is_rel=True)
    return {"FlatNode": len(nodes), "FACT": len(facts)}


def write_chunks(chunk_store, conn):
    batch = 5000                  # a vector as a Python list takes eight times its size: never all of them at once
    for start in range(0, len(chunk_store), batch):
        _bulk_insert(conn, "Chunk", [{"id": i, "ticker": c["ticker"], "filing_date": _date_or_none(c.get("filing_date")), "chunk_id": c.get("chunk_id"),
                                      "text": c["text"], "result_known_date": _date_or_none(c.get("result_known_date")),
                                      "vec": [float(x) for x in c["vec"]]}
                                     for i, c in enumerate(chunk_store[start:start + batch], start)])
    if chunk_store:
        _set_meta(conn, "chunk_dim", len(chunk_store[0]["vec"]))
    return {"Chunk": len(chunk_store)}


def write_run(db_path, case_graph, flat_graph=None, chunk_store=None, fresh=True):
    """Write everything the agents need into one database. Returns per-table counts."""
    db, conn = connect(db_path, fresh=fresh)
    create_schema(conn)
    counts = write_case_graph(case_graph, conn)
    if flat_graph is not None:
        counts.update(write_flat_graph(flat_graph, conn))
    if chunk_store:
        counts.update(write_chunks(chunk_store, conn))
    say(f"[ladybug] wrote {db_path}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return db, counts


def write_case_graph_file(cg, db_path, fresh=True):
    """Case graph only (kept for callers that just want the HIN on disk)."""
    _, counts = write_run(db_path, cg, fresh=fresh)
    return counts


def read_case_graph(db_path):
    """Rebuild the dict-form case graph (nodes / edges / adjacency) from LadybugDB."""
    _, conn = connect(db_path)
    g = {"nodes": {}, "edges": [], "adjacency": {}, "entity_vecs": {}, "kind": "case_graph"}
    kind_of_table = {"Company": "Company", "Sector": "Sector", "SarCase": "Case", "ActionType": "ActionType", "SituationType": "SituationType"}
    for t in ("Company", "Sector", "SarCase", "Entity", "ActionType", "SituationType"):
        for r in rows(conn, f"MATCH (n:{t}) RETURN n.*"):
            d = {k.split(".", 1)[1]: v for k, v in r.items()}
            nid = d.pop("id")
            if t == "SarCase":
                ty, tq = d.pop("target_year", None), d.pop("target_quarter", None)
                d["target_label"] = (ty, tq) if ty is not None else None
                d["target_quarter"] = tq
                d["name"] = f"{d.get('ticker')} {d.get('situation_date')}"
            node = {k: v for k, v in d.items() if v is not None}
            node["kind"] = kind_of_table.get(t, d.get("kind") or "Entity")
            g["nodes"][nid] = node
    edges = []
    for rel in CASE_RELS:
        src, dst, _ = REL_TABLES[rel]
        for r in rows(conn, f"MATCH (a:{src})-[e:{rel}]->(b:{dst}) RETURN a.id AS u, b.id AS v, e"):
            props = {k: v for k, v in (r["e"] or {}).items() if not k.startswith("_") and v is not None}
            edges.append((props.pop("idx", len(edges)), {"u": r["u"], "v": r["v"], "predicate": rel, "properties": props}))
    for _, e in sorted(edges, key=lambda x: x[0]):
        i = len(g["edges"])
        g["edges"].append(e)
        g["adjacency"].setdefault(e["u"], []).append(i)
        g["adjacency"].setdefault(e["v"], []).append(i)
    return g


# ---- example point-in-time queries ------------------------------------------------------------
def resolved_precedents(conn, query_ticker, t_minus_1, include_own=True):
    """Cases whose outcome was public by T-1 (the precedent pool), newest first."""
    q = ("MATCH (c:SarCase) WHERE c.situation_date <= $qd AND c.result_known_date <= $qd "
         + ("" if include_own else "AND c.ticker <> $tk ")
         + "RETURN c.id AS id, c.ticker AS ticker, c.situation_date AS situation_date, "
           "c.result_known_date AS result_known_date, c.outcome AS outcome, c.sector AS sector "
           "ORDER BY c.situation_date DESC")
    params = {"qd": as_date(t_minus_1)}
    if not include_own:
        params["tk"] = query_ticker
    return rows(conn, q, params)


def shared_metric_sign_matches(conn, target_case_id, t_minus_1):
    """Case-Metric-Case meta-path: resolved cases reporting a metric with the same YoY sign as the
    target, counted per precedent (known_at clamp on both sides)."""
    q = ("MATCH (t:SarCase {id: $cid})-[r1:REPORTS]->(m:Entity)<-[r2:REPORTS]-(p:SarCase) "
         "WHERE p.id <> t.id AND p.result_known_date <= $qd AND r1.yoy_pct IS NOT NULL AND r2.yoy_pct IS NOT NULL "
         "AND (r1.known_at IS NULL OR r1.known_at <= $qd) AND (r2.known_at IS NULL OR r2.known_at <= $qd) "
         "AND ((r1.yoy_pct > 0 AND r2.yoy_pct > 0) OR (r1.yoy_pct <= 0 AND r2.yoy_pct <= 0)) "
         "RETURN p.id AS precedent, p.ticker AS ticker, p.outcome AS outcome, count(DISTINCT m) AS shared_same_sign "
         "ORDER BY shared_same_sign DESC")
    return rows(conn, q, {"cid": target_case_id, "qd": as_date(t_minus_1)})


def default_db_path():
    from .. import config as cfg
    if (cfg.LADYBUG_DB_PATH or "").strip():
        return check_file_path(cfg.LADYBUG_DB_PATH)
    return os.path.join(cfg.run_dir(), "case_graph.lbdb")
