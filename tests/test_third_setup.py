"""Third setup: text search for the text arm, typed situations and paths for the graph arms, the reason before the answer."""
from datetime import date

import pytest

from sar_financial_graphrag.agents import explore_ladybug as lbt
from sar_financial_graphrag.agents import loop
from sar_financial_graphrag.agents.cards import case_card
from sar_financial_graphrag.agents.case_tools import tool_precedent_chunks
from sar_financial_graphrag.agents.loop import AGENT_CONFIGS, execute_tool, run_agent, split_decision, unsupported_figures
from sar_financial_graphrag.agents.shuffle import RoleShuffle
from sar_financial_graphrag.extraction import profiles
from sar_financial_graphrag.graph.case_graph import build_case_graph, project_flat
from sar_financial_graphrag.graph.ladybug_store import default_db_path, read_case_graph, write_run
from sar_financial_graphrag.graph.taxonomy import ACTION_TYPES, corrected_type, finer_type
from sar_financial_graphrag.state import STATE

from .conftest import action, fake_embed, stmt
from .test_agent_loop import ScriptedChat
from .test_arms_differ_only_in_tags import untag

ALL = AGENT_CONFIGS["sar_graph"]["allowed"]


@pytest.fixture
def paths_world(world, monkeypatch):
    """AAA and BBB made a loss, as TGT does; AAA entered a market like TGT. BBB's text is the one that reads like TGT's."""
    for c, income in zip(world["cases"], (-5.0, -3.0, 4.0, -1.0)):
        c["triples"].append(stmt(c["ticker"], "us-gaap_NetIncomeLoss", income, "2024-03-31", str(c["situation_date"])))
    world["cases"][1]["triples"].append(action("BBB", "ACQUIRED", "a rival", "2024-06-01", "ACQUISITION"))
    monkeypatch.setattr(lbt, "or_embed", lambda texts, category="": fake_embed(texts))
    texts = {("AAA", date(2024, 5, 1)): ["AAA text"], ("BBB", date(2024, 6, 1)): ["same words", "BBB other"],
             ("BBB", date(2025, 6, 1)): ["same words"], ("TGT", world["t1"]): ["same words"]}
    for c in world["cases"]:
        for i, t in enumerate(texts[(c["ticker"], c["situation_date"])]):
            STATE.chunk_store.append({"text": t, "vec": fake_embed([t])[0], "ticker": c["ticker"], "filing_date": c["situation_date"], "chunk_id": i,
                                      "result_known_date": c["result_known_date"]})
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    STATE.unified_graph = project_flat(STATE.case_graph)
    lbt.close_all()
    write_run(default_db_path(), STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    yield lbt.LadybugView(default_db_path(), "TGT", world["t1"])
    lbt.close_all()


def test_situations_are_shared_typed_nodes(paths_world):
    copy = default_db_path() + ".copy"
    write_run(copy, STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    for g in (STATE.case_graph, read_case_graph(copy)):
        assert g["nodes"]["X:PROFIT_LOSS"]["kind"] == "SituationType"
        assert {e["u"].split("@")[0] for e in g["edges"] if e["v"] == "X:PROFIT_LOSS"} == {"C:AAA", "C:BBB", "C:TGT"}


def test_paths_count_only_public_outcomes_and_both_arms_get_the_same(paths_world, world):
    sar, blind = (execute_tool("paths", {}, paths_world, "TGT", world["t1"], s, ALL, {}) for s in (False, True))
    assert "[SITUATION] PROFIT_LOSS -> [ACTION] MARKET_ENTRY -> [RESULT] outcomes: yes 1, no 0 (1 cases, 1 companies); without MARKET_ENTRY: yes 0, no 1" in sar
    assert "[SITUATION] PROFIT_LOSS -> [RESULT] outcomes: yes 1, no 1 (2 cases, 2 companies)" in sar
    assert untag(sar) == blind and "[" not in blind
    assert loop.tickers_with_outcome(sar) == {"AAA", "BBB"}
    # BBB's later case is resolved after T-1: it is profitable, and nothing may say how it ended
    one = execute_tool("paths", {"from": "profit profitable"}, paths_world, "TGT", world["t1"], True, ALL, {})
    assert "no resolved case yet" in one
    assert "Shared nodes: " in execute_tool("paths", {"through": "nonsense"}, paths_world, "TGT", world["t1"], True, ALL, {})


def test_the_control_arm_gets_random_roles_in_paths(paths_world, world):
    out = {execute_tool("paths", {}, paths_world, "TGT", world["t1"], False, ALL, {}, shuffle=RoleShuffle(share=s)) for s in (0.0, 1.0)}
    assert any("[ACTION] PROFIT_LOSS -> [ACTION] MARKET_ENTRY" in o for o in out) and any("[SITUATION] MARKET_ENTRY" in o for o in out)


def test_cards_name_the_types_under_their_role(paths_world, world):
    sar, blind = (execute_tool("situation", {}, paths_world, "TGT", world["t1"], s, ALL, {}) for s in (False, True))
    assert "[SITUATION]\n    linked to: PROFIT_LOSS" in sar and "[ACTION]\n    linked to: MARKET_ENTRY" in sar
    assert untag(sar) == blind
    many = [action("A", "ACQUIRED", n, "2024-05-01", "ACQUISITION") for n in "abcd"] + [action("A", "CLOSED", "plant", "2024-05-01", "CAPACITY_REDUCTION")]
    assert "linked to CAPACITY_REDUCTION |" in case_card(many, False, "H", max_actions=2)         # one of each type first


def test_text_arm_finds_cases_by_text_and_sees_text_only(paths_world, world, monkeypatch):
    monkeypatch.setattr("sar_financial_graphrag.agents.explore_ladybug.case_profiles", lambda *a, **k: pytest.fail("the text arm used the graph"))
    state = {}
    out = tool_precedent_chunks("revenue", "TGT", world["t1"], k_cases=1, state=state)
    assert [(c["ticker"], str(c["situation_date"])) for _, c in state["precedents"]] == [("BBB", "2024-06-01")]       # not the unresolved one
    assert "same words" in out and "OUTCOME = no" in out and "change to beat" not in out and "linked" not in out


def test_text_agent_runs_end_to_end(paths_world, world):
    chat = ScriptedChat("DECIDE|TGT text says 200 and BBB, with similar text, resolved no|no")
    run_agent("plaintext", paths_world, "TGT", world["t1"], "test", chat=chat)
    assert "OUTCOME = no" in chat.prompts[1][1]


def test_reason_comes_before_the_answer():
    assert split_decision("DECIDE|bar 12%, latest 7%; AAA resolved no|no") == ("no", "bar 12%, latest 7%; AAA resolved no")
    assert split_decision("DECIDE|yes|because") == ("yes", "because")
    assert split_decision("DECIDE|no clear lead, but AAA resolved yes | yes.")[0] == "yes"
    assert loop.parse_agent_line("DECIDE|bar 12%\nlatest 7%\nso below|no") == "DECIDE|bar 12% latest 7% so below|no"
    assert loop.parse_decision("DECIDE|yes growth, yet below the bar|no") == "no"


def test_a_difference_of_two_shown_percentages_is_no_invention():
    seen = ["change to beat +12.0%, since +7.7%"]
    assert unsupported_figures("7.7% is 4.3 points below the 12.0% bar", seen) == []
    assert unsupported_figures("7.7% is 5.9 points below the 12.0% bar", seen) == ["5.9"]


def test_blank_profile_factors_are_asked_again(tmp_path, monkeypatch):
    monkeypatch.setattr(profiles.cfg, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(profiles, "profile_input", lambda triples: "facts")
    good = "\n".join(f"{i}. {f}|" + "|".join(f"{o}: likely" for o in profiles.outcomes(f)) + "|summary=revenue = 110" for i, f in enumerate(profiles.FACTORS, 1))
    answers = iter(["Here is my view: all fine.", good])
    prof = profiles.build_profile("AAA", "2025-01-01", [], chat=lambda *a, **k: (next(answers), "stop"))
    assert profiles.blank_factors(prof) == [] and prof["Supply Chain"]["summary"] == "revenue = 110"


def test_analogous_names_an_own_earlier_window():
    assert loop.decision_is_grounded("TGT's own analogous case with 7% growth was a no", ["growth 7%"], ["TGT"], "TGT")


@pytest.mark.parametrize("verb,name,quote,kind", [
    ("ENTERED", "Fifth Amendment", "the Company entered into the Fifth Amendment", "CONTRACT_CHANGE"),
    ("TERMINATED", "Viridian agreement", "the agreement has been terminated", "CONTRACT_CHANGE"),
    ("REPLACED", "miners", "replaced certain less efficient miners", "CAPEX_INVESTMENT"),
    ("DISPOSED", "quarry", "we disposed of a quarry in North Carolina", "DIVESTITURE"),
    ("COMPLETED", "headquarters", "we completed our relocation to a new corporate headquarters building", "REORGANIZATION"),
    ("SHIFTED", "strategy", "shifted our strategy for transitional lending toward our investment management platform", None),
    ("ENTERED", "agreements", "we have entered into indemnification agreements", None),
    ("ISSUED", "stock", "stock issued under our equity award plans", None)])
def test_similar_decisions_share_a_type(verb, name, quote, kind):
    assert finer_type(verb, name, quote) == kind
    assert kind is None or kind in ACTION_TYPES


@pytest.mark.parametrize("kind,name,quote,expected", [
    ("ACQUISITION", "available-for-sale securities", "purchase of available-for-sale (\u201cAFS\u201d) securities pledged to Fannie Mae", None),
    ("ACQUISITION", "business ventures", "investigating potential acquisitions and business ventures", None),
    ("ACQUISITION", "facilities", "facilities acquired during the current or prior year", None),
    ("ACQUISITION", "Turning Point", "we acquired substantially all of the assets of Turning Point in 2025", "ACQUISITION"),
    ("LITIGATION", "views on estimated losses", "develop our views on estimated losses in consultation with counsel, assuming litigation strategies", None),
    ("PRICE_INCREASE", "price increases", "when Inspire Medical Systems, Inc. implement price increases on its products", None),
    ("PRICE_INCREASE", "price increases", "we implemented price increases when costs rose", "PRICE_INCREASE"),
    ("CAPACITY_REDUCTION", "bad debt expense", "recorded within other expenses on the condensed consolidated statement of operations", None),
    ("CAPACITY_EXPANSION", "stores", "we opened 33 stores during fiscal year 2025", "CAPACITY_EXPANSION"),
    ("CAPACITY_EXPANSION", "borrowing capacity", "reduced the borrowing capacity under the credit agreement", "FINANCING"),
    ("COST_PROGRAM", "headcount", "increase our headcount and expand administrative personnel", "WORKFORCE_EXPANSION"),
    ("BUYBACK", "debt repurchase program", "the Board authorized a debt repurchase program", "FINANCING"),
    ("BUYBACK", "shares", "we repurchased 1.2 million shares", "BUYBACK")])
def test_a_mention_is_not_an_action_and_the_quote_corrects_the_type(kind, name, quote, expected):
    assert corrected_type(kind, name, quote) == expected
