"""Disk cache for expensive per-stage results (extraction, embeddings, chunk layouts, case store).

A run that dies partway must not lose completed API calls, and a re-run must not pay for the
same work twice. Every expensive stage is cached to a JSON file keyed by ticker + date + stage.
"""
from __future__ import annotations

import json
import os
import re
import threading

from . import config as cfg
from .runtime import say


def _cache_path(key: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", key)
    return os.path.join(cfg.CACHE_DIR, f"{safe}.json")

def cache_get(key: str):
    """Cached object for ``key`` or None. A corrupt/partial file is a miss, not a crash."""
    p = _cache_path(key)
    if not os.path.exists(p):
        return None
    try:
        with open(p) as f:
            return json.load(f)
    except Exception as e:
        say(f" [cache] ignoring unreadable cache file {p}: {e}")
        return None

def cache_set(key: str, value) -> str:
    """Atomic write (temp file + rename): a killed process never leaves a half-written file."""
    os.makedirs(cfg.CACHE_DIR, exist_ok=True)
    p = _cache_path(key)
    tmp_p = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"   # two threads can cache the same text at once
    with open(tmp_p, "w") as f:
        json.dump(value, f)
    os.replace(tmp_p, p)
    return p


# Bump when the text of a case, or how it is chunked or extracted, changes: older entries are then ignored.
CASE_TEXT_VERSION = 8

def case_key(ticker, situation_date, part: str) -> str:
    """Key for one case's cached work. It names the model, so switching CHAT_MODEL never silently
    reuses another model's extraction."""
    return f"{ticker}_{situation_date}_{part}_{cfg.CHAT_MODEL}_v{CASE_TEXT_VERSION}"
