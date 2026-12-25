"""Small shared helpers."""
from __future__ import annotations

import random
from datetime import date, datetime

from . import config as cfg

_RNG: random.Random | None = None

def rng() -> random.Random:
    """Process-wide seeded RNG (seeded from cfg.RANDOM_SEED on first use)."""
    global _RNG
    if _RNG is None:
        _RNG = random.Random(cfg.RANDOM_SEED)
    return _RNG

def reseed(seed: int | None = None) -> None:
    global _RNG
    _RNG = random.Random(seed if seed is not None else cfg.RANDOM_SEED)

def as_date(x) -> date:
    """Convert a datetime or date-like object to a date."""
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    if hasattr(x, "date") and callable(x.date):
        return x.date()
    return date.fromisoformat(str(x)[:10])

def fmt_val(v) -> str:
    """Compact number rendering: 1.23B / 4.56M / 7.8K."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return str(v)
    a = abs(x)
    if a >= 1e9:
        return f"{x/1e9:.2f}B"
    elif a >= 1e6:
        return f"{x/1e6:.2f}M"
    elif a >= 1e3:
        return f"{x/1e3:.1f}K"
    return f"{x:g}"

