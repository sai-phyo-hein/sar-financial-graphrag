"""The decision check, and the two graph arms differing only in the SAR typing."""
from sar_financial_graphrag.agents.case_tools import tool_precedent_cases
from sar_financial_graphrag.agents.explore import tool_neighbors
from sar_financial_graphrag.agents.loop import decision_is_grounded, run_agent, unsupported_figures
from sar_financial_graphrag.graph.case_graph import build_case_graph, project_flat
from sar_financial_graphrag.graph.flat import point_in_time_view
from sar_financial_graphrag.state import STATE

from .conftest import stmt
from .test_agent_loop import ScriptedChat, _setup

EVIDENCE = ["TGT YoY +12.0% | AAA 1500 YoY -3.0% -> OUTCOME = no | BBB 110234000.0 -> OUTCOME = no"]


def test_citing_a_no_outcome_is_not_a_no_data_rationale():
    for outcome in ("yes", "no"):
        assert decision_is_grounded(f"TGT +12.0%; AAA -3.0% resolved {outcome}, precedent BBB resolved {outcome}", EVIDENCE, ["AAA", "BBB"])
    assert not decision_is_grounded("TGT +12.0%, no comparable precedent, AAA", EVIDENCE, ["AAA"])
    assert not decision_is_grounded("TGT +12.0%, AAA, lack of usable data", EVIDENCE, ["AAA"])


def test_figures_are_matched_whole():
    assert unsupported_figures("TGT up 5% like AAA", EVIDENCE) == ["5"]            # not found inside 1500
    assert unsupported_figures("TGT up 12% in its 10-Q; 2 of 3 precedents, 2 cases", EVIDENCE) == []
    assert unsupported_figures("BBB 110M", EVIDENCE) == [] and unsupported_figures("BBB 112M", EVIDENCE) == ["112"]


def test_ticker_must_be_named_as_a_word():
    assert not decision_is_grounded("a successful TGT grew 12.0%", EVIDENCE, ["FUL"])


def test_a_figure_only_in_the_agents_own_note_is_not_evidence(world):
    view = _setup(world)

    class Chat(ScriptedChat):
        def __call__(self, system, user, category, max_tokens=0):
            return ("NOTE|TGT grew 37.5% like AAA which resolved yes", "stop") if "Tool result:" in user else (self.decide_line, "stop")

    audit = {}
    d, notes, _ = run_agent("sar_graph", view, "TGT", world["t1"], "t", chat=Chat("DECIDE|yes|TGT 37.5% like AAA"), audit=audit)
    assert d is None and audit["grounded"] is False


def test_uncheckable_decision_at_the_cap_is_an_abstention(world):
    audit = {}
    d, _, _ = run_agent("sar_graph", _setup(world), "TGT", world["t1"], "t", chat=ScriptedChat("DECIDE|yes|it looks good"), audit=audit)
    assert d is None and audit["grounded"] is False
    run_agent("sar_graph", _setup(world), "TGT", world["t1"], "t", chat=ScriptedChat("DECIDE|yes|TGT +12.0% like AAA +10.0%"), audit=audit)
    assert audit["grounded"] is True


def test_precedent_header_does_not_tell_the_untyped_arm_about_actions(world):
    _setup(world)
    typed, untyped = (tool_precedent_cases("TGT", world["t1"], s) for s in (False, True))
    assert "linked to the target by: [ACTION] MARKET_ENTRY" in typed and "linked to the target by: MARKET_ENTRY" in untyped
    assert "action" not in untyped.lower() and "situation" not in untyped.lower()


def test_result_facts_reach_the_sar_arm_too(world):
    aaa = world["cases"][0]
    aaa["triples"].append(stmt("AAA", "Revenues", 130.0, "2025-03-31", "2024-05-01", yoy=18.2, role="result", known_at="2025-05-01"))
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    view = point_in_time_view(project_flat(STATE.case_graph), "TGT", world["t1"])
    typed, untyped = (tool_neighbors(view, "Revenues", s) for s in (False, True))
    assert "value=130" in untyped and "[RESULT]" in typed and "value=130" in typed
