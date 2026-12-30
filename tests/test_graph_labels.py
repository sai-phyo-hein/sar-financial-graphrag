"""The model may label an entity with the name of one of the graph's own node types."""
import gc
from collections import Counter

import pytest

from sar_financial_graphrag import build
from sar_financial_graphrag.agents import explore_ladybug
from sar_financial_graphrag.extraction import triples as tx
from sar_financial_graphrag.graph import ladybug_store as ls
from sar_financial_graphrag.state import STATE

from .fake_filings import _chat

LABELS = ["Case", "Company", "Sector", "ActionType", "Ticker", "SarCase", "case", "Action Type", "Metric", "Facility"]


@pytest.fixture
def labelled(fake_world, monkeypatch):
    def chat(system, user, category, **kw):
        if category != "extract":
            return _chat(system, user, category, **kw)
        verbs = [("A", "CAPACITY_EXPANSION"), ("F", "DRIVER")]
        return "\n".join(f"{k}|{c}|OPENED|plant {k}{i}|{lab}|We opened a new plant" for i, lab in enumerate(LABELS) for k, c in verbs), "stop"
    monkeypatch.setattr(tx, "or_chat", chat)
    warned = []
    monkeypatch.setattr(ls, "warn", lambda *a: warned.append(" ".join(map(str, a))))
    build.run_build(["AAA", "BBB"])
    return warned


def test_entities_never_pass_for_firms_cases_or_sectors(labelled):
    kinds = Counter((nid.split(":")[0], d["kind"]) for nid, d in STATE.case_graph["nodes"].items())
    assert {k for p, k in kinds if p == "E"}.isdisjoint({"Case", "Company", "Sector", "ActionType", "Ticker", "SarCase"})
    assert kinds["T", "Company"] == 2 and kinds["C", "Case"] == len(STATE.case_store)
    flat = STATE.unified_graph["nodes"]
    assert sorted(d["name"] for d in flat.values() if d["kind"] == "Ticker") == ["AAA", "BBB"]


def test_every_edge_reaches_the_database(labelled):
    assert not labelled
    explore_ladybug.close_all()
    gc.collect()
    stored = ls.read_case_graph(ls.default_db_path())
    want = Counter(e["predicate"] for e in STATE.case_graph["edges"])
    assert want["ACTS_ON"] and Counter(e["predicate"] for e in stored["edges"]) == want


def test_the_steps_after_the_graph_run_too(labelled):
    from sar_financial_graphrag import measure
    measure.run_measure()
    assert STATE.summary and STATE.rows
