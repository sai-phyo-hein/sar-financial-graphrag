"""Fake EDGAR filings and a fake model, for the offline tests of the whole build."""
import hashlib
import re
from datetime import date, timedelta
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.sec import filings as sf
from sar_financial_graphrag.state import STATE

REV = "us-gaap_Revenues"


def _filing(year, q, scale):
    """Quarterly 10-Qs and a full-year 10-K, with edgartools' column names."""
    end = [date(year, 3, 31), date(year, 6, 30), date(year, 9, 30), date(year, 12, 31)][q - 1]
    tag, size = ("FY", 4) if q == 4 else (f"Q{q}", 1)
    def rev(y):
        return scale * size * (100 + (y - 2015) ** 2 + q)
    cols = {f"{end} ({tag})": [rev(year), 1.0], f"{end.replace(year=year - 1)} ({tag})": [rev(year - 1), 1.0]}
    income = pd.DataFrame({"concept": [REV, "us-gaap_NetIncomeLoss"], **cols})
    balance = pd.DataFrame({"concept": ["us-gaap_Assets"], str(end): [scale * 1000.0]})
    rep = NS(financials=NS(income_statement=lambda: income, balance_sheet=lambda: balance),
             doc=NS(text=lambda: f"Item 2. Management's Discussion\nWe opened a new plant in {end}.\n"))
    return NS(period_of_report=end, filing_date=end + timedelta(days=40), form="10-K" if q == 4 else "10-Q",
              accession_no=f"{int(scale)}-{year}{q}", obj=lambda: rep)


class _Filings(list):
    def latest(self, n):
        return _Filings(self[:n])


def _company(ticker):
    scale = {"AAA": 1.0, "BBB": 2.0}[ticker]
    fs = [_filing(y, q, scale) for y in range(2017, 2027) for q in (1, 2, 3, 4) if (y, q) <= (2026, 3)]
    return NS(name=ticker, industry="Chemicals", fiscal_year_end="1231", get_filings=lambda **_: _Filings(reversed(fs)))


def _chat(system, user, category, max_tokens=0, **_):
    if category == "extract":
        return "A|CAPACITY_EXPANSION|OPENED|new plant|Facility|We opened a new plant\n<END>", "stop"
    if "Tool result:" in user:
        return "NOTE|" + " ".join(user.split("Tool result:", 1)[1].split())[:300], "stop"
    if category.startswith("agent_"):
        tk = re.search(r"predicting company (\w+)", system).group(1)
        return f"DECIDE|yes|{tk} 2025 resolved yes, like AAA and BBB with 5 of 5 precedents", "stop"
    return "", "stop"


def _embed(texts, category=""):
    out = []
    for t in texts:
        v = np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=16).astype(np.float32)
        out.append(v / np.linalg.norm(v))
    return out


@pytest.fixture
def fake_world(tmp_path, monkeypatch):
    for k, v in {"CACHE_DIR": str(tmp_path / "c"), "OUTPUT_DIR": str(tmp_path / "r"), "RUN_ID": "t", "TARGETS_PER_FIRM": 2,
                 "SAMPLING": "pilot", "PILOT_TICKERS": ["AAA", "BBB"], "DATA_FREEZE_DATE": "2026-12-31",
                 "RUN_VERIFY": False, "RUN_FULLCTX": False}.items():
        monkeypatch.setattr(cfg, k, v)
    monkeypatch.setattr(sf, "company", _company)
    root = "sar_financial_graphrag."
    for m in ("extraction.triples", "extraction.chunking", "extraction.pronouns", "extraction.profiles", "graph.registry"):
        monkeypatch.setattr(root + m + ".or_chat", _chat)
    monkeypatch.setattr(root + "agents.loop.or_agent", _chat)
    for m in ("store", "agents.retrieval", "agents.explore", "agents.explore_ladybug", "agents.case_tools", "graph.registry"):
        monkeypatch.setattr(root + m + ".or_embed", _embed)
    STATE.reset()
    yield
    STATE.reset()
