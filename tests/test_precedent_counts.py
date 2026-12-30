"""A case counts once in the tallies the graph arms read, under its own outcome."""
import re

import pytest

from sar_financial_graphrag import build
from sar_financial_graphrag.agents import explore, explore_ladybug
from sar_financial_graphrag.graph.flat import point_in_time_view
from sar_financial_graphrag.graph.ladybug_store import default_db_path
from sar_financial_graphrag.state import STATE
from sar_financial_graphrag.utils import as_date


@pytest.mark.parametrize("strip_roles", [False, True])
def test_a_case_with_situation_and_result_facts_counts_once(fake_world, strip_roles):
    build.run_build(["AAA", "BBB"])
    # neighbouring cases of a firm with different outcomes: the first one's result day is the second one's situation day
    cases = sorted((c for c in STATE.case_store if c["ticker"] == "AAA"), key=lambda c: c["situation_date"])
    assert any(as_date(a["result_known_date"]) == as_date(b["situation_date"]) for a in cases for b in cases)
    flip = {(c["ticker"], as_date(c["result_known_date"])): "yes" if i % 2 else "no" for i, c in enumerate(STATE.case_store)}
    for e in STATE.unified_graph["edges"]:
        p = e["properties"]
        if p.get("result_known_date"):
            p["outcome"] = flip[p["ticker"], as_date(p["result_known_date"])]
    from sar_financial_graphrag.graph.ladybug_store import write_run
    explore_ladybug.close_all()
    write_run(default_db_path(), STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    qd = max(as_date(c["situation_date"]) for c in STATE.case_store)
    want = [o for (_, rk), o in flip.items() if rk <= qd]
    view, lv = point_in_time_view(STATE.unified_graph, "AAA", qd), explore_ladybug.LadybugView(default_db_path(), "AAA", qd)
    counts = f"{len(want)} (2) | {want.count('yes')}/{want.count('no')}"
    for tools, v in ((explore, view), (explore_ladybug, lv)):
        assert counts in tools.tool_precedent_metrics(v, contains="us-gaap_Revenues", strip_roles=strip_roles)
        out = tools.tool_precedents(v, "us-gaap_Revenues", strip_roles, limit=99)
        assert f"{len(want)} cases -> yes={want.count('yes')} no={want.count('no')}" in out
        assert ("role=situation+result" in out) is not strip_roles
        assert len(re.findall(r"outcome=yes", out)) == want.count("yes")
