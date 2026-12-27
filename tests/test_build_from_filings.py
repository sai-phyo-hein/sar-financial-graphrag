"""plan -> populate -> graph -> predict on fake EDGAR filings and a fake model: the only offline test of populate."""
import hashlib
import re
from datetime import date, timedelta
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from sar_financial_graphrag import build, measure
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
              accession_no=f"{year}{q}", obj=lambda: rep)


class _Filings(list):
    def latest(self, n):
        return _Filings(self[:n])


def _company(ticker):
    scale = {"AAA": 1.0, "BBB": 2.0}[ticker]
    fs = [_filing(y, q, scale) for y in range(2017, 2027) for q in (1, 2, 3, 4) if (y, q) <= (2026, 3)]
    return NS(name=ticker, industry="Chemicals", fiscal_year_end="1231", get_filings=lambda **_: _Filings(reversed(fs)))


def _chat(system, user, category, max_tokens=0, **_):
    if category == "extract":
        return "T|OPENED|new plant|Facility|label=ACTION;action_type=CAPACITY_EXPANSION\n<END>", "stop"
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


def test_populate_builds_statement_and_result_facts_and_scores(fake_world):
    build.run_build(["AAA", "BBB"])
    assert len(STATE.current_cases) == 4 and len(STATE.case_store) == 4 + 2 * cfg.N_HISTORICAL_WINDOWS
    for c in STATE.case_store:
        facts = [t["properties"] for t in c["triples"] if t["properties"].get("source") == "statement"]
        assert any(p["role"] == "result" for p in facts), (c["ticker"], c["situation_date"])
        assert any(p["role"] == "situation" and p.get("yoy_pct") is not None for p in facts)
        assert c["result"] == "yes"                                # revenue grows by more every year
    for cc in STATE.current_cases.values():                        # the newest quarter is in the target's facts
        ends = [t["properties"]["period_end"] for t in cc["sit_tr"] if t["properties"].get("source") == "statement"]
        assert 0 < (cc["situation_date"] - date.fromisoformat(max(ends))).days <= 45
        assert not any(t["properties"].get("role") == "result" for t in cc["sit_tr"])
    rows = measure.predict()
    assert len(rows) == 4 and not any(r["errors"] for r in rows)
    assert not any(n for r in rows for n in r["leak_rejections"].values())


def test_a_second_run_does_not_inherit_other_tickers(fake_world):
    build.plan(["AAA"])
    build.populate()
    STATE.reset()
    build.plan(["BBB"])
    build.populate()
    assert {c["ticker"] for c in STATE.case_store} == {"BBB"}


def _ends(case_triples):
    return {date.fromisoformat(t["properties"]["period_end"]) for t in case_triples
            if t["properties"].get("source") == "statement" and t["properties"]["role"] == "situation"}


def test_past_cases_hold_the_same_four_quarters_as_targets(fake_world):
    build.run_build(["AAA"])
    targets = {cc["situation_date"] for cc in STATE.current_cases.values()}
    past = [c for c in STATE.case_store if c["situation_date"] not in targets]
    assert len(past) == cfg.N_HISTORICAL_WINDOWS and len(STATE.case_store) == len(past) + len(targets)
    for c in STATE.case_store:
        sd = c["situation_date"]
        recent = {d for d in _ends(c["triples"]) if (sd - d).days < 365 - 20}
        assert len(recent) == 4 and max(_ends(c["triples"])) < sd < c["result_known_date"]     # T-4..T-1, nothing later
        known = [t["properties"]["period_end"] for t in c["triples"] if t["properties"].get("role") == "result"]
        assert date.fromisoformat(max(known)) > max(recent)                                    # the result is the next quarter
        texts = [ch["text"] for ch in STATE.chunk_store if ch["ticker"] == "AAA" and ch["filing_date"] == sd]
        assert len(set(re.findall(r"=== (FY\d+ Q\d) MD&A", "\n".join(texts)))) == 4
    assert all(c["result_known_date"] < min(targets) for c in past)


def test_historical_windows_skip_gaps_and_out_of_order_filings(monkeypatch):
    fs = {(y, q): _filing(y, q, 1.0) for y in range(2017, 2024) for q in (1, 2, 3, 4)}
    fs[(2022, 2)].filing_date = date(2023, 5, 20)            # filed late, after 2022 Q3, Q4 and 2023 Q1
    del fs[(2020, 4)]
    monkeypatch.setattr(sf, "company", lambda t: NS(get_filings=lambda **_: _Filings(reversed(list(fs.values())))))
    windows = sf.get_historical_windows("AAA", date(2024, 1, 15), 50, "1231")
    labels = [w["target_label"] for w in windows]
    assert labels == sorted(labels)
    for w in windows:
        dates = [f.filing_date for f in w["context_filings"]]
        assert max(dates) == dates[0] < w["target"].filing_date < date(2024, 1, 15)
        assert (2020, 4) not in w["context_labels"] + [w["target_label"], w["n_label"]]
    assert not {(2022, 3), (2022, 4), (2023, 1)} & set(labels) and (2023, 3) in labels
