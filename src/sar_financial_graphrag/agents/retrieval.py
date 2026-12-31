"""Precedent-case retrieval. The graph arms share one query on the case graph; the text arm searches the filing text
(``retrieve_text_precedents``) and uses nothing from the graph; the analogical arm has its own (``analogical.py``).

Graph arms: a meta-path query on the point-in-time case graph (notebook 7e). Fallback: cosine
similarity of the case-text embeddings (7d), used when the case graph is absent or the target
case is not in it.
"""
from __future__ import annotations

import numpy as np

from .. import config as cfg
from ..graph.case_graph import case_id, case_view, metapath_precedents
from ..llm import or_embed
from ..state import STATE
from ..store import find_case, get_target
from ..utils import as_date


def target_case(query_ticker, query_situation_date):
    cc = get_target(query_ticker, query_situation_date)
    c = find_case(query_ticker, query_situation_date)
    emb = c.get("embedding") if c else None
    if emb is None:
        emb = or_embed([cc["case_text"][:cfg.MAX_CONTEXT_CHARS]], category="embed_query")[0]
    return cc, np.asarray(emb, dtype=np.float32)


def retrieve_precedent_cases_embedding(query_ticker, query_situation_date, k=None, sector=None, include_own=True):
    """Top-k RESOLVED cases by cosine of case text. Eligible: result_known_date <= T-1, any
    ticker (the target's own earlier windows included unless include_own=False)."""
    k = cfg.K_PRECEDENT_CASES if k is None else k
    qd = as_date(query_situation_date)
    _, q = target_case(query_ticker, query_situation_date)
    q = q / (np.linalg.norm(q) + 1e-9)
    scored = []
    for c in STATE.case_store:
        if c.get("result") is None or c.get("embedding") is None:
            continue
        if c["ticker"] == query_ticker and as_date(c["situation_date"]) == qd:
            continue
        if c["result_known_date"] is None or as_date(c["result_known_date"]) > qd:
            continue
        if not include_own and c["ticker"] == query_ticker:
            continue
        if sector and sector.lower() not in (c.get("sector") or "").lower():
            continue
        v = np.asarray(c["embedding"], dtype=np.float32)
        scored.append((float(np.dot(q, v / (np.linalg.norm(v) + 1e-9))), c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]


def ladybug_db():
    """The LadybugDB file the agents query. It is required: raises if this run has none."""
    import os

    from ..graph.ladybug_store import default_db_path
    p = default_db_path()
    if not os.path.exists(p):
        raise FileNotFoundError(f"no LadybugDB file at {p}: run `sar-graphrag build` for this RUN_ID first")
    return p


def _retrieve_ladybug(db_path, query_ticker, query_situation_date, k, sector, include_own):
    from .explore_ladybug import get_connection
    from .explore_ladybug import metapath_precedents as lb_metapath
    hits = lb_metapath(get_connection(db_path), query_ticker, query_situation_date, case_id(query_ticker, query_situation_date),
                       k=k, sector=sector, include_own=include_own)
    if hits is None:
        return None
    out = []
    for score, cid, parts in hits:
        tk, sd = cid[2:].split("@", 1)
        c = find_case(tk, sd)
        if c is None:
            continue
        c = dict(c)
        c["_metapath"] = parts
        out.append((score, c))
    return out


def retrieve_precedent_cases(query_ticker, query_situation_date, k=None, sector=None, include_own=True):
    """Top-k resolved cases by META-PATH overlap at T-1. [(score, case)]
    The meta-path matches and the text cosine come from Cypher queries on the LadybugDB file. When the
    target case isn't in the database, falls back to plain embedding similarity."""
    k = cfg.K_PRECEDENT_CASES if k is None else k
    out = _retrieve_ladybug(ladybug_db(), query_ticker, query_situation_date, k, sector, include_own)
    if out is not None:
        return out
    return retrieve_precedent_cases_embedding(query_ticker, query_situation_date, k=k, sector=sector, include_own=include_own)


def retrieve_text_precedents(query_ticker, query_situation_date, query_vec, k=None):
    """Top-k resolved cases by similarity of the filing text alone. [(similarity, case)]"""
    from .explore_ladybug import get_connection, text_precedents
    hits = []
    for sim, cid in text_precedents(get_connection(ladybug_db()), query_ticker, query_situation_date,
                                    cfg.K_PRECEDENT_CASES if k is None else k, query_vec):
        tk, sd = cid[2:].split("@", 1)
        c = find_case(tk, sd)
        if c is not None:
            hits.append((sim, c))
    return hits


def retrieve_precedent_cases_memory(query_ticker, query_situation_date, k=None, sector=None, include_own=True):
    """Reference implementation on the in-memory case graph. No run uses it: the tests compare the
    LadybugDB retrieval against it on the same cases."""
    k = cfg.K_PRECEDENT_CASES if k is None else k
    cg = STATE.case_graph
    if cg is None:
        return retrieve_precedent_cases_embedding(query_ticker, query_situation_date, k=k, sector=sector, include_own=include_own)
    cv = case_view(cg, query_ticker, query_situation_date)
    tcid = case_id(query_ticker, query_situation_date)
    if tcid not in cv["nodes"]:
        return retrieve_precedent_cases_embedding(query_ticker, query_situation_date, k=k, sector=sector, include_own=include_own)
    out = []
    for score, cid, parts in metapath_precedents(cv, tcid, k=k, sector=sector, include_own=include_own):
        d = cv["nodes"][cid]
        c = find_case(d["ticker"], d["situation_date"])
        if c is None:
            continue
        c = dict(c)
        c["_metapath"] = parts
        out.append((score, c))
    return out


def case_header(c, sim, query_ticker, strip_roles=False):
    """``strip_roles``: the untyped arm must not learn from the header that some facts are actions."""
    own = " (target's own earlier window)" if c["ticker"] == query_ticker else ""
    mp = c.get("_metapath")
    tl = c.get("target_label")
    tq = (f" | target FY{tl[0]} Q{tl[1]}" + (f" ({c.get('result_form')})" if c.get("result_form") else "")) if tl else ""
    why = ""
    if mp:                              # the links themselves, not a score per kind of link
        shared = ([f"{'' if strip_roles else '[SITUATION] '}{', '.join(mp['situations'])}"] if mp["situations"] else []) + \
                 ([f"{'' if strip_roles else '[ACTION] '}{', '.join(mp['actions'])}"] if mp["actions"] else [])
        shared.append(f"{mp['shared_metrics']} metrics ({mp['metric']:.0%} moving the same way)")
        why = (f" | linked to the target by: {'; '.join(shared)}"
               + (f"; {mp['shared_entities']} other entities" if mp["shared_entities"] else "") + ("; same sector" if mp["sector"] else ""))
    return (f"PRECEDENT {c['ticker']}{own}{tq} | sector={c.get('sector') or '-'} | {'filed' if strip_roles else 'situation filed'} {str(c['situation_date'])[:10]} "
            f"| resolved {str(c['result_known_date'])[:10]} | score={sim:.2f}{why}")
