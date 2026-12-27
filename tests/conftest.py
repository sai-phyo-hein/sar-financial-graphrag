"""Synthetic, offline fixtures: no network, no API key, no EDGAR."""
from __future__ import annotations

import hashlib
from datetime import date

import numpy as np
import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.graph.registry import new_registries
from sar_financial_graphrag.state import STATE

from .fake_filings import fake_world  # noqa: F401 -- fixture


def fake_embed(names):
    """Deterministic unit vectors; identical strings -> identical vectors, others ~orthogonal."""
    out = []
    for n in names:
        seed = int(hashlib.md5(n.lower().replace(" ", "").encode()).hexdigest()[:8], 16)
        v = np.random.default_rng(seed).normal(size=64).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return out


def fake_profile_chat(system, user, category, max_tokens=0):
    """Factor-profile model stand-in: growth-looking companies (AAA, TGT) rate the first outcome of
    every factor likely, BBB the last, so TGT's nearest analogue is AAA."""
    from sar_financial_graphrag.extraction.profiles import FACTORS, outcomes
    tk = user.split("COMPANY:", 1)[1].split()[0]
    lines = []
    for f in FACTORS:
        os_ = outcomes(f)
        hi = os_[0] if tk in ("AAA", "TGT") else os_[-1]
        lines.append(f"FACTOR|{f}|" + "|".join(f"{o}={'very likely' if o == hi else 'unlikely'}" for o in os_)
                     + f"|{tk} revenue 110 in 2024")
    return "\n".join(lines), "stop"


def never_same(kind, pairs):
    return [(False, "B")] * len(pairs)


def stmt(ticker, metric, value, period_end, file_date, yoy=None, role="situation", known_at=None):
    p = {"value": value, "period_end": period_end, "reference_year": int(period_end[:4]), "role": role,
         "file_date": file_date, "source": "statement", "period_type": "quarterly", "known_at": known_at or file_date}
    if yoy is not None:
        p["yoy_pct"] = yoy
    return {"subject": {"name": ticker, "label": "Ticker"}, "predicate": "REPORTED",
            "object": {"name": metric, "label": "Metric"}, "properties": p}


def action(ticker, pred, obj, file_date, action_type=None):
    p = {"role": "action", "file_date": file_date}
    if action_type:
        p["action_type"] = action_type
    return {"subject": {"name": ticker, "label": "Ticker"}, "predicate": pred,
            "object": {"name": obj, "label": "Market"}, "properties": p}


def make_case(ticker, sd, rk, result, triples, sector="Chemicals", emb_seed=0, tq=2):
    v = np.random.default_rng(emb_seed).normal(size=16).astype(np.float32)
    return {"ticker": ticker, "case_text": f"{ticker} {sd}", "triples": triples, "result": result,
            "situation_date": sd, "result_known_date": rk, "sector": sector, "embedding": v / np.linalg.norm(v),
            "target_label": [sd.year + 1, tq], "result_form": "10-Q", "situation_form": "10-Q"}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three companies; two resolved precedents before the target's T-1 and one resolved after it."""
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cfg, "OUTPUT_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr("sar_financial_graphrag.extraction.profiles.or_chat", fake_profile_chat)
    monkeypatch.setattr("sar_financial_graphrag.agents.case_tools.or_embed", lambda texts, category="": fake_embed(texts))
    STATE.reset()
    STATE.registries = new_registries(embed=fake_embed, decide=never_same)
    t1 = date(2025, 8, 1)   # target's T-1
    cases = [
        make_case("AAA", date(2024, 5, 1), date(2025, 5, 1), "yes",
                  [stmt("AAA", "Revenues", 110.0, "2024-03-31", "2024-05-01", yoy=10.0),
                   action("AAA", "EXPANDED_INTO", "new region", "2024-05-01", "MARKET_ENTRY")], emb_seed=1),
        make_case("BBB", date(2024, 6, 1), date(2025, 6, 1), "no",
                  [stmt("BBB", "Revenues", 90.0, "2024-03-31", "2024-06-01", yoy=-5.0),
                   action("BBB", "CUT_PRICES", "discount program", "2024-06-01", "PRICE_DECREASE")],
                  sector="Utilities", emb_seed=2),
        # resolved only AFTER the target's T-1: its outcome must stay hidden
        make_case("BBB", date(2025, 6, 1), date(2026, 6, 1), "yes",
                  [stmt("BBB", "Revenues", 95.0, "2025-03-31", "2025-06-01", yoy=5.5)], sector="Utilities", emb_seed=3),
        # the target case itself (outcome hidden at T-1)
        make_case("TGT", t1, date(2026, 8, 1), "yes",
                  [stmt("TGT", "Revenues", 200.0, "2025-06-30", "2025-08-01", yoy=12.0),
                   action("TGT", "ENTERED", "new market", "2025-08-01", "MARKET_ENTRY")], emb_seed=4),
    ]
    for c in cases:
        c["sector"] = c["sector"]
        STATE.sector_by_ticker[c["ticker"]] = c["sector"]
    STATE.case_store.extend(cases)
    tgt = cases[-1]
    STATE.current_cases[f"TGT@{t1}"] = {"ticker": "TGT", "case_text": tgt["case_text"], "sit_tr": [tgt["triples"][0]], "act_tr": [tgt["triples"][1]],
                                  "situation_date": t1, "result_known_date": tgt["result_known_date"], "actual": "yes"}
    yield {"t1": t1, "cases": cases}
    STATE.reset()
