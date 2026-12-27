"""Case store and chunk store (in memory on ``STATE``). Everything that costs money to make is cached
piece by piece (extraction, chunk layouts, embeddings), so a re-run rebuilds both for free."""
from __future__ import annotations

import numpy as np

from . import config as cfg
from .cache import cache_get, cache_set
from .extraction.chunking import chunk_document_two_stage
from .llm import or_embed
from .state import STATE
from .utils import as_date


def drop_unpaired():
    """Keep only cases that have text chunks, and chunks that belong to a stored case or a target: a case
    that failed halfway must not reach some arms and not others."""
    def key(x, d):
        return x["ticker"], as_date(x[d])
    with_text = {key(ch, "filing_date") for ch in STATE.chunk_store}
    STATE.case_store[:] = [c for c in STATE.case_store if key(c, "situation_date") in with_text]
    wanted = {key(c, "situation_date") for c in [*STATE.case_store, *STATE.current_cases.values()]}
    STATE.chunk_store[:] = [ch for ch in STATE.chunk_store if key(ch, "filing_date") in wanted]
    STATE.case_outcome_index = None

def sort_stores():
    """Order cases, targets and chunks by (ticker, date), so a rebuild gives the same graph."""
    STATE.case_store.sort(key=lambda c: (c["ticker"], as_date(c["situation_date"])))
    STATE.chunk_store.sort(key=lambda c: (c["ticker"], as_date(c["filing_date"])))   # stable: chunks keep their order
    ordered = sorted(STATE.current_cases.items())
    STATE.current_cases.clear()
    STATE.current_cases.update(ordered)
    STATE.case_outcome_index = None

def case_exists(ticker, situation_date):
    return any(c["ticker"] == ticker and c["situation_date"] == situation_date for c in STATE.case_store)

def target_key(ticker, situation_date):
    """Key of a scored target in STATE.current_cases (a firm can have several targets)."""
    return f"{ticker}@{as_date(situation_date)}"

def get_target(ticker, situation_date):
    cc = STATE.current_cases.get(target_key(ticker, situation_date))
    if cc is None: # tolerate ticker-keyed entries from older builds
        cc = STATE.current_cases.get(ticker)
    if cc is None:
        raise KeyError(f"no target case for {ticker} @ {situation_date}")
    return cc

def find_case(ticker, situation_date):
    sd = as_date(situation_date)
    for c in STATE.case_store:
        if c["ticker"] == ticker and as_date(c["situation_date"]) == sd:
            return c
    return None

def add_case(ticker, case_text, triples, result,situation_date, result_known_date):
    """Embed case_text and store it with its triples (role-tagged). Skips cases with no result
    and (ticker, situation_date) pairs already present. The embedding
    call runs outside the lock; the existence check is repeated inside it."""
    if result is None or case_exists(ticker, situation_date):
        return
    emb = or_embed([case_text[:cfg.MAX_CONTEXT_CHARS]], category="embed_store")[0]
    with STATE.case_store_lock:
        if case_exists(ticker, situation_date):
            return
        STATE.case_store.append({
            "ticker": ticker, "case_text": case_text, "triples": triples, "result": result,
            "situation_date": as_date(situation_date), "result_known_date": as_date(result_known_date),
            "sector": STATE.sector_by_ticker.get(ticker),
            "embedding": emb
        })
        STATE.case_outcome_index = None

def case_outcome(ticker, filing_date):
    """(ticker, situation_date) -> (result, result_known_date)"""
    if STATE.case_outcome_index is None or len(STATE.case_outcome_index) != len(STATE.case_store):
        STATE.case_outcome_index = {(c["ticker"], as_date(c["situation_date"])): (c["result"], as_date(c["result_known_date"]))
                                    for c in STATE.case_store}
    return STATE.case_outcome_index.get((ticker, as_date(filing_date)))

def add_chunks_for_case(ticker, filing_date, result_known_date, text, cache_key=None):
    """Chunk a case's text (reusing the cached layout) and embed each chunk. Each chunk keeps
    ticker + filing_date so text tools apply the same T-1 clamp as the graph tools."""
    chunks = chunk_document_two_stage(text, cache_key=f"{cache_key}_chunks" if cache_key else None)
    if not chunks:
        return
    emb_ck = f"{cache_key}_chunk_embs_{cfg.EMBED_MODEL}" if cache_key else None
    cached = cache_get(emb_ck) if emb_ck else None
    if cached is not None:
        vecs = [np.asarray(v, dtype=np.float32) for v in cached]
    else:
        vecs = [np.asarray(v, dtype=np.float32)
                for v in or_embed([c["content"][:cfg.MAX_CONTEXT_CHARS] for c in chunks], category="chunk_embed")]
        if emb_ck:
            cache_set(emb_ck, [[float(x) for x in v] for v in vecs])
    with STATE.chunk_store_lock:
        for c, v in zip(chunks, vecs):
            STATE.chunk_store.append({
                "text": c["content"],
                "vec": v,
                "ticker": ticker,
                "filing_date": filing_date,
                "chunk_id": c.get("chunk_id"),
                "result_known_date": result_known_date
            })
