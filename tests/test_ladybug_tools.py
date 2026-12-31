"""The Cypher (LadybugDB) agent tools must print exactly what the in-memory reference tools print, keep
the T-1 clamp, and keep the role-blind arm role-blind. The in-memory versions are not a run option:
LadybugDB is required and every run queries its file; they exist only as the reference these tests
compare against."""
from datetime import date

import pytest

from sar_financial_graphrag.agents import case_tools
from sar_financial_graphrag.agents import explore_ladybug as lbt
from sar_financial_graphrag.agents.loop import execute_tool, run_agent
from sar_financial_graphrag.agents.retrieval import retrieve_precedent_cases, retrieve_precedent_cases_memory
from sar_financial_graphrag.graph.case_graph import build_case_graph, project_flat
from sar_financial_graphrag.graph.flat import point_in_time_view
from sar_financial_graphrag.graph.ladybug_store import default_db_path, write_run
from sar_financial_graphrag.state import STATE

from .conftest import fake_embed
from .test_agent_loop import ScriptedChat


def _chunks():
    out = []
    for i, (tk, fd, rk, text) in enumerate([
            ("AAA", date(2024, 5, 1), date(2025, 5, 1), "AAA revenue grew on new region expansion"),
            ("AAA", date(2024, 5, 1), date(2025, 5, 1), "AAA margins and outlook"),
            ("BBB", date(2024, 6, 1), date(2025, 6, 1), "BBB cut prices, revenue fell"),
            ("BBB", date(2025, 6, 1), date(2026, 6, 1), "BBB recovery quarter"),
            ("TGT", date(2025, 8, 1), date(2026, 8, 1), "TGT entered a new market"),
            ("TGT", date(2025, 9, 1), date(2026, 9, 1), "TGT filing after T-1 must never show")]):
        out.append({"text": text, "vec": fake_embed([text])[0], "ticker": tk, "filing_date": fd, "chunk_id": i % 2,
                    "result_known_date": rk})
    return out


@pytest.fixture
def both(world, monkeypatch):
    monkeypatch.setattr("sar_financial_graphrag.agents.explore.or_embed", lambda texts, category=None: fake_embed(texts))
    monkeypatch.setattr("sar_financial_graphrag.agents.explore_ladybug.or_embed", lambda texts, category=None: fake_embed(texts))
    monkeypatch.setattr("sar_financial_graphrag.agents.case_tools.or_embed", lambda texts, category=None: fake_embed(texts))
    STATE.chunk_store.extend(_chunks())
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    STATE.unified_graph = project_flat(STATE.case_graph)
    lbt.close_all()
    write_run(default_db_path(), STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    mv = point_in_time_view(STATE.unified_graph, "TGT", world["t1"])
    lv = lbt.LadybugView(default_db_path(), "TGT", world["t1"])
    yield mv, lv
    lbt.close_all()


CALLS = [
    ("scan_entities", {}), ("scan_entities", {"contains": "rev"}), ("scan_entities", {"sector": "util"}),
    ("scan_entities", {"kind": "ticker"}),
    ("neighbors", {"entity": "TGT"}), ("neighbors", {"entity": "AAA"}), ("neighbors", {"entity": "Revenues"}),
    ("neighbors", {"entity": "revenues"}), ("neighbors", {"entity": "Revenues", "ticker": "BBB"}),
    ("neighbors", {"entity": "Revenues", "year": "2024"}), ("neighbors", {"entity": "Revenue"}),
    ("precedents", {"metric": "Revenues"}), ("precedents", {"metric": "Revenues", "sector": "chem"}),
    ("precedents", {"metric": "Revenues", "year": "2025"}), ("precedents", {"metric": "nope"}),
    ("precedent_metrics", {}), ("precedent_metrics", {"contains": "rev"}), ("precedent_metrics", {"sector": "util"}),
    ("get_chunks", {"entity": "revenue"}), ("get_chunks", {"entity": "x", "ticker": "AAA"}),
    ("get_chunks", {"entity": "x", "current": "yes"}), ("get_chunks", {"entity": "x", "ticker": "ZZZ"}),
    ("get_chunks", {"entity": "x", "k": "2", "offset": "2"}),
    ("path", {"from": "TGT", "to": "AAA"}), ("path", {"from": "AAA", "to": "AAA"}), ("path", {"from": "nope", "to": "AAA"}),
]
ALL = {name for name, _ in CALLS}


@pytest.mark.parametrize("strip_roles", [False, True])
@pytest.mark.parametrize("name,kv", CALLS)
def test_same_output_as_in_memory(both, world, name, kv, strip_roles):
    mv, lv = both
    a = execute_tool(name, kv, mv, "TGT", world["t1"], strip_roles, ALL, {})
    b = execute_tool(name, kv, lv, "TGT", world["t1"], strip_roles, ALL, {})
    assert not b.startswith("ERROR: ") or a.startswith("ERROR: entity") or "not in view" in a, b
    if name == "path" and a.startswith("Path ("):
        assert a.splitlines()[0] == b.splitlines()[0]          # same hop count (ties may take another route)
    else:
        assert a == b


def test_no_future_facts_or_outcomes(both, world):
    _, lv = both
    out = lbt.tool_neighbors(lv, "Revenues", strip_roles=False, ticker="BBB")
    later = [ln for ln in out.splitlines() if "filed=2025-06-01" in ln]
    earlier = [ln for ln in out.splitlines() if "filed=2024-06-01" in ln]
    assert later and "outcome" not in later[0]                  # later BBB case: fact visible, outcome hidden
    assert earlier and "outcome=no" in earlier[0]
    chunks = lbt.tool_get_chunks(lv, "x", ticker="TGT", k=10)
    assert "must never show" not in chunks
    assert "TARGET's own filing" in chunks and "1 eligible" in chunks
    early = lbt.LadybugView(default_db_path(), "TGT", date(2024, 5, 15))
    assert "BBB" not in lbt.tool_scan_entities(early)            # BBB's first filing is 2024-06-01
    assert "outcome=" not in lbt.tool_neighbors(early, "AAA", strip_roles=False)


def test_role_blind_arm_on_ladybug(both, world):
    _, lv = both
    chat = ScriptedChat("DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes")
    run_agent("simple_graph", lv, "TGT", world["t1"], "test", chat=chat)
    for system, user in chat.prompts:
        for word in ("[SITUATION]", "[ACTION]", "role=", "ROLE"):
            assert word not in system and word not in user
    for name, kv in CALLS:
        out = execute_tool(name, kv, lv, "TGT", world["t1"], True, ALL, {})
        assert "role=" not in out and "[SITUATION]" not in out and "[ACTION]" not in out


def test_metapath_retrieval_matches(both, world, monkeypatch):
    a = retrieve_precedent_cases_memory("TGT", world["t1"])
    b = retrieve_precedent_cases("TGT", world["t1"])
    assert [(c["ticker"], str(c["situation_date"])) for _, c in a] == [(c["ticker"], str(c["situation_date"])) for _, c in b]
    assert [round(s, 6) for s, _ in a] == [round(s, 6) for s, _ in b]
    assert [c["_metapath"] for _, c in a] == [c["_metapath"] for _, c in b]
    assert all(c["ticker"] != "BBB" or c["result"] == "no" for _, c in b)   # the later BBB case is not a precedent


def test_precedent_chunks_match(both, world, monkeypatch):
    b = case_tools.tool_precedent_chunks("revenue", "TGT", world["t1"])
    monkeypatch.setattr(case_tools, "retrieve_precedent_cases", retrieve_precedent_cases_memory)
    monkeypatch.setattr(case_tools, "rank_case_chunks", case_tools.rank_case_chunks_memory)
    assert case_tools.tool_precedent_chunks("revenue", "TGT", world["t1"]) == b


def test_edge_count_matches(both):
    mv, lv = both
    assert lv.n_edges() == len(mv["edges"])


UNTYPED_FORBIDDEN = ("ActionType", "TOOK", "ACTS_ON", "RESULTED_IN", "REPORTED", "CITES", "typed graph")


def test_untyped_arm_sees_no_action_type_or_schema_relations(both, world):
    mv, lv = both
    for view in (lv,):
        chat = ScriptedChat("DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes")
        run_agent("simple_graph", view, "TGT", world["t1"], "test", chat=chat)
        for system, user in chat.prompts:
            for word in UNTYPED_FORBIDDEN:
                assert word not in system and word not in user, word
        for name, kv in CALLS:
            out = execute_tool(name, kv, view, "TGT", world["t1"], True, ALL, {})
            for word in UNTYPED_FORBIDDEN:
                assert word not in out, (name, kv, word)
                assert word not in execute_tool(name, kv, mv, "TGT", world["t1"], True, ALL, {}), (name, kv, word)
    # the SAR arm still sees them
    typed = execute_tool("neighbors", {"entity": "AAA"}, lv, "TGT", world["t1"], False, ALL, {})
    assert "[ActionType]" in typed and "MARKET_ENTRY" in typed
    # same nodes for both: the untyped arm finds the action-type node as an Entity
    assert "MARKET_ENTRY | Entity" in execute_tool("scan_entities", {"kind": "entity"}, lv, "TGT", world["t1"], True, ALL, {})
    assert "0 matching" in execute_tool("scan_entities", {"kind": "actiontype"}, lv, "TGT", world["t1"], True, ALL, {})


def test_plaintext_arm_has_text_tools_only(both, world):
    from sar_financial_graphrag.agents.loop import AGENT_CONFIGS
    assert AGENT_CONFIGS["plaintext"]["allowed"] == {"get_chunks", "precedent_chunks"}
    out = execute_tool("scan_entities", {}, both[1], "TGT", world["t1"], True, AGENT_CONFIGS["plaintext"]["allowed"], {})
    assert out.startswith("ERROR: tool 'scan_entities' is not available")


def test_leak_is_withheld_and_the_run_goes_on(both, world, monkeypatch):
    import sar_financial_graphrag.agents.loop as loop
    real = loop.execute_tool

    def leaky(name, kv, *a, **k):
        out = real(name, kv, *a, **k)
        return out + "\nfiled 2030-01-01" if name == "compare" else out

    monkeypatch.setattr(loop, "execute_tool", leaky)

    class Chat(ScriptedChat):
        def __call__(self, system, user, category, max_tokens=0):
            self.prompts.append((system, user))
            if "Tool result:" in user:
                return "NOTE|" + " ".join(user.split("Tool result:", 1)[1].split())[:300], "stop"
            if not getattr(self, "called", False):        # first free move: the leaky call, then decide
                self.called = True
                return "CALL|compare|metric=Revenues", "stop"
            return self.decide_line, "stop"

    chat = Chat("DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes")
    audit = {}
    d, notes, n = run_agent("sar_graph", both[1], "TGT", world["t1"], "test", chat=chat, audit=audit)
    assert audit["leak_rejections"] == 1 and audit["leaks"][0][0] == "compare"
    assert d == "yes" and n == 4                                   # the run finished; the rejected call still counted
    assert not any("2030" in u for _, u in chat.prompts)          # the leaked text never reached the model
    assert any("REJECTED" in u for _, u in chat.prompts)


def test_graph_arms_see_the_same_facts_and_differ_only_in_typing(both, world):
    """Same seeded calls, same facts: strip the SAR arm's typing from its output and what is left must
    be the untyped arm's output (as a multiset of fact lines)."""
    import re as _re

    from sar_financial_graphrag.agents.cards import case_card
    from sar_financial_graphrag.agents.loop import AGENT_CONFIGS, SEEDED
    assert AGENT_CONFIGS["simple_graph"]["allowed"] == AGENT_CONFIGS["sar_graph"]["allowed"]
    assert SEEDED["simple_graph"] == SEEDED["sar_graph"]

    many = [{"subject": {"name": "X"}, "predicate": "REPORTED", "object": {"name": f"Metric{i}", "label": "Metric"},
             "properties": {"role": "situation", "value": i, "reference_year": 2024, "period_end": "2024-03-31"}}
            for i in range(20)]
    acts = [{"subject": {"name": "X"}, "predicate": f"DID_{i}", "object": {"name": f"thing{i}", "label": "Market"},
             "properties": {"role": "action"}} for i in range(3)]

    def facts(text):
        out = []
        for ln in text.splitlines():
            ln = _re.sub(r" \| role=\w+", "", ln).strip()
            if ln and not ln.startswith(("[", "what followed", "HDR")):
                out.append(ln)
        return sorted(out)

    typed, untyped = case_card(many + acts, False, "HDR"), case_card(many + acts, True, "HDR")
    assert facts(typed) == facts(untyped)
    assert all(f"thing{i}" in untyped for i in range(3))          # actions are not crowded out
