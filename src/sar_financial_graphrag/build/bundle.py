"""The hand-off from building to measuring.

``save_build()`` writes ``runs/<RUN_ID>/build_state.pkl`` with everything the measurement side
reads: the case store (with embeddings), the target cases, the chunk store (with vectors), sectors,
the entity registries, the case graph and its flat projection. The LadybugDB file next to it
(``case_graph.lbdb``) is written by ``build_graph``. ``load_build()`` restores both into ``STATE``
so ``sar-graphrag measure`` can run in a new process without touching EDGAR or re-extracting.

The file is a pickle: only load runs you built yourself.
"""
from __future__ import annotations

import os
import pickle
import time

from .. import config as cfg
from ..runtime import say, warn
from ..state import STATE

FORMAT = 2
_PLAIN = (str, int, float, bool, type(None))


def bundle_path(run_id=None):
    if run_id:
        return os.path.join(cfg.OUTPUT_DIR, run_id, "build_state.pkl")
    return os.path.join(cfg.run_dir(), "build_state.pkl")


def latest_build():
    """RUN_ID of the most recently saved build under OUTPUT_DIR, or None."""
    import glob
    found = glob.glob(os.path.join(cfg.OUTPUT_DIR, "*", "build_state.pkl"))
    return os.path.basename(os.path.dirname(max(found, key=os.path.getmtime))) if found else None


def _target(cc):
    out = {k: v for k, v in cc.items() if k != "sar_data"}
    out["sar_data"] = {k: v for k, v in (cc.get("sar_data") or {}).items() if isinstance(v, _PLAIN)}
    return out


def save_build(path=None):
    path = path or bundle_path()
    data = {
        "format": FORMAT, "run_id": cfg.RUN_ID, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tickers": list(cfg.PILOT_TICKERS), "chat_model": cfg.CHAT_MODEL, "embed_model": cfg.EMBED_MODEL,
        "case_store": STATE.case_store, "chunk_store": STATE.chunk_store,
        "current_cases": {tk: _target(cc) for tk, cc in STATE.current_cases.items()},
        "sector_by_ticker": STATE.sector_by_ticker, "registries": STATE._registries,
        "case_graph": STATE.case_graph, "unified_graph": STATE.unified_graph,
        "cohorts": STATE.cohorts,
        "plans": [{**{k: v for k, v in p.items() if k != "targets"},
                   "targets": [{k: v for k, v in tg.items() if k != "chain"} for tg in p.get("targets") or []]}
                  for p in STATE.plans],
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    say(f"[build] saved build state for measurement -> {path}")
    return path


def load_build(run_id=None, path=None):
    """Restore a saved build into STATE and point RUN_ID / outputs at that run."""
    if path is None and run_id is None:
        run_id = cfg.RUN_ID if os.path.exists(bundle_path(cfg.RUN_ID)) else latest_build()
        if run_id is None:
            raise FileNotFoundError(f"no saved build under {cfg.OUTPUT_DIR}: run `sar-graphrag build` first")
    path = path or bundle_path(run_id)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no saved build at {path}: run `sar-graphrag build` for this RUN_ID first")
    with open(path, "rb") as f:
        data = pickle.load(f)
    if data.get("format") != FORMAT:
        raise RuntimeError(f"{path} was saved by an incompatible version (format {data.get('format')}, expected {FORMAT})")
    cfg.RUN_ID = data["run_id"]
    # queries must be embedded, and cached source text looked up, with the models the build used
    for name, saved in (("CHAT_MODEL", data.get("chat_model")), ("EMBED_MODEL", data.get("embed_model"))):
        if saved and saved != getattr(cfg, name):
            warn(f"[measure] {name}: using the build's {saved}, not {getattr(cfg, name)} (AGENT_MODEL is {cfg.AGENT_MODEL})")
            setattr(cfg, name, saved)
    if data.get("tickers"):
        cfg.PILOT_TICKERS = data["tickers"]
    STATE.reset()
    STATE.case_store.extend(data["case_store"])
    STATE.chunk_store.extend(data["chunk_store"])
    STATE.current_cases.update(data["current_cases"])
    STATE.sector_by_ticker.update(data["sector_by_ticker"])
    if data.get("registries") is not None:
        STATE.registries = data["registries"]
    STATE.case_graph, STATE.unified_graph = data["case_graph"], data["unified_graph"]
    STATE.plans = data.get("plans") or []
    STATE.cohorts.update(data.get("cohorts") or {})
    from ..graph.ladybug_store import default_db_path
    if not os.path.exists(default_db_path()):
        raise FileNotFoundError(f"build {data['run_id']} has no LadybugDB file at {default_db_path()}: "
                                "the agents need it -- rebuild with `sar-graphrag build`")
    say(f"[measure] loaded build {data['run_id']} (saved {data['saved_at']}): {len(STATE.case_store)} cases, "
        f"{len(STATE.current_cases)} targets, {len(STATE.chunk_store)} chunks")
    return data
