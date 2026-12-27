"""Artifacts: snapshot everything that exists so far, locally and (optionally) to Hugging Face.

``checkpoint(stage)`` writes a snapshot into ``OUTPUT_DIR/RUN_ID/checkpoints/<stage>/`` and, when
HF_TOKEN and HF_REPO_ID are set, pushes it as one commit to ``HF_EXPERIMENT_DIR/RUN_ID/``.
``restore_cache_from_hf(run_id)`` pulls a previous run's cache tarball so nothing is re-extracted.
"""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import tempfile
import time

from huggingface_hub import HfApi, hf_hub_download

from . import config as cfg
from .graph.flat import largest_component_fraction
from .runtime import API, BUILD_LOG, RUN_T0, USAGE, Stage, log_only, say, warn
from .state import STATE

_STAGES_DONE: list[str] = []


def pushing():
    return bool(cfg.HF_TOKEN and cfg.HF_REPO_ID)


def _dump(dirpath, name, obj):
    with open(os.path.join(dirpath, name), "w") as f:
        json.dump(obj, f, default=str)


def _graph_json(g, drop=("embedding",)):
    return {"nodes": {str(k): {kk: vv for kk, vv in v.items() if kk not in drop} for k, v in g["nodes"].items()},
            "edges": [{"u": e["u"], "v": e["v"], "predicate": e["predicate"],
                        "properties": {pk: str(pv) for pk, pv in e["properties"].items()}} for e in g["edges"]],
            "n_nodes": len(g["nodes"]),
            "n_edges": len(g["edges"])}

def write_json(name, obj, indent=2):
    """Write ``runs/<RUN_ID>/<name>`` and register it so the next checkpoint picks it up."""
    path = os.path.join(cfg.run_dir(), name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=str)
    STATE.artifacts[name] = path
    return path

_BUILD_STAGES = ("populate", "graph")


def _dump_build(out):
    if STATE.plans:
        _dump(out, "plans.json", [{k: v for k, v in p.items() if k not in ("targets", "cmeta")}
                                    | {"cmeta": p.get("cmeta"),
                                        "targets": [{k: v for k, v in tg.items() if k!= "chain"} for tg in p.get("targets") or []]}
                                    for p in STATE.plans])
    if STATE.current_cases:
        _dump(out, "sar_texts.json", {
            tk: {"situation_date": cc.get("situation_date"), "result_known_date": cc.get("result_known_date"),
                "actual": cc.get("actual"),
                **{k: v for k, v in (cc.get("sar_data") or {}).items() if isinstance(v, (str, int, float, type(None)))}}
            for tk, cc in STATE.current_cases.items()
        })
    if STATE.case_store:
        _dump(out, "case_store.json", [{k: v for k, v in c.items() if k != "embedding"} for c in STATE.case_store])
        _dump(out, "triples.json", [{"ticker": c["ticker"], "situation_date": c.get("situation_date"),
                                     "result_known_date": c.get("result_known_date"), "result": c.get("result"),
                                     "sector": c.get("sector"), "triples": c.get("triples", [])} for c in STATE.case_store])
    if STATE.chunk_store:
        _dump(out, "chunks.json", [{k: v for k, v in c.items() if k != "vec"} for c in STATE.chunk_store])
    if STATE._registries:
        try:
            _dump(out, "resolver.json", {k:r.export() for k, r in STATE._registries.items()})
        except Exception as e:
            log_only(f"[checkpoint] registry export failed: {e}")
    if STATE.case_graph and STATE.case_graph.get("edges"):
        _dump(out, "case_graph.json", _graph_json(STATE.case_graph))
    ug = STATE.unified_graph
    if ug and ug.get("edges"):
        _dump(out, "graph.json", _graph_json(ug))
        if pushing() and ug.get("entity_vecs"):   # build_state.pkl has them
            _dump(out, "graph_embeddings.json", {str(k): [float(x) for x in v] for k, v in ug["entity_vecs"].items()})
        try:
            _dump(out, "connectivity.json", largest_component_fraction(ug))
        except Exception as e:
            log_only(f"[checkpoint] connectivity export failed: {e}")

def snapshot_artifacts(stage, out):
    with open(os.path.join(out, "build_log.txt"), "w", encoding="utf-8") as f:
        f.write(BUILD_LOG.getvalue())
    # the cache (gigabytes on a study run) goes in only to restore it from Hugging Face; here it is on disk already
    if pushing() and os.path.isdir(cfg.CACHE_DIR):
        os.makedirs(os.path.join(out, "cache"), exist_ok=True)
        with tarfile.open(os.path.join(out, "cache", "concept_cache.tgz"), "w:gz") as tar:
            tar.add(cfg.CACHE_DIR, arcname="concept_cache")
    if stage in _BUILD_STAGES:   # measuring changes none of this, and the graph snapshot has it
        _dump_build(out)
    if STATE.verify_report:
        _dump(out, "verification.json", STATE.verify_report)
    for name, path in STATE.artifacts.items():
        if path and os.path.exists(path) and os.path.isfile(path):
            shutil.copy(path, os.path.join(out, name))
    _dump(out, f"stage_{stage}.json", {
        "stage": stage, "run_id": cfg.RUN_ID, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - RUN_T0), "stages_done": _STAGES_DONE + [stage],
        "api_calls": API["calls"], "usage": USAGE.as_dict(),
        "tickers": cfg.PILOT_TICKERS, "chat_model": cfg.CHAT_MODEL, "embed_model": cfg.EMBED_MODEL,
        "files": sorted(os.listdir(out))
    })

def checkpoint(stage):
    """Snapshot locally; push to HF in one commit when configured. Never raises."""
    out = os.path.join(cfg.run_dir(), "checkpoints", stage)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    try:
        with Stage(f"checkpoint '{stage}'", heartbeat=20):
            snapshot_artifacts(stage, out)
            size_mb = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs) / 1e6
            say(f" snapshot: {len(os.listdir(out))} files, {size_mb:.1f} MB -> {out}")
            if pushing():
                api = HfApi(token=cfg.HF_TOKEN)
                api.create_repo(repo_id=cfg.HF_REPO_ID, repo_type=cfg.HF_REPO_TYPE, private=True, exist_ok=True)
                api.upload_folder(folder_path=out, path_in_repo=f"{cfg.HF_EXPERIMENT_DIR}/{cfg.RUN_ID}",
                                    repo_id=cfg.HF_REPO_ID, repo_type=cfg.HF_REPO_TYPE,
                                    commit_message=f"{cfg.RUN_ID}: checkpoint after {stage}")
                say(f" -> HF {cfg.HF_REPO_ID}/{cfg.HF_EXPERIMENT_DIR}/{cfg.RUN_ID}")
            else:
                log_only(" HF_TOKEN/ HF_REPO_ID unset -- local snapshot only")
        _STAGES_DONE.append(stage)
    except Exception as e:
        warn(f"[checkpoint] '{stage}' failed ({str(e)[:200]}) -- partial snapshot in {out}")

def restore_cache_from_hf(run_id):
    """Fresh machine: pull a previous run's cache tarball into CACHE_DIR."""
    if not cfg.HF_REPO_ID:
        raise RuntimeError("HF_REPO_ID is not set")
    p = hf_hub_download(repo_id=cfg.HF_REPO_ID, repo_type=cfg.HF_REPO_TYPE, token=cfg.HF_TOKEN or None,
                        filename=f"{cfg.HF_EXPERIMENT_DIR}/{run_id}/cache/concept_cache.tgz")
    tmp = tempfile.mkdtemp(prefix="hf_restore_")
    with tarfile.open(p) as tar:
        tar.extractall(tmp, filter="data")
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    src = os.path.join(tmp, "concept_cache")
    for f in os.listdir(src):
        shutil.move(os.path.join(src, f), os.path.join(cfg.CACHE_DIR, f))
    shutil.rmtree(tmp, ignore_errors=True)
    say(f"[HF] restore cache from {run_id} into {cfg.CACHE_DIR} ({len(os.listdir(cfg.CACHE_DIR))} files)")
