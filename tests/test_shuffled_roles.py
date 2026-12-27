"""The shuffled-role control: the SAR arm on the same facts, with situation/action assigned at random."""
import re

import pytest

from sar_financial_graphrag import build, measure
from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.agents import explore_ladybug as lbt
from sar_financial_graphrag.agents.cards import case_card
from sar_financial_graphrag.agents.loop import AGENT_CONFIGS, SEEDED, execute_tool, run_agent
from sar_financial_graphrag.agents.shuffle import RoleShuffle, action_share
from sar_financial_graphrag.graph.case_graph import build_case_graph, project_flat
from sar_financial_graphrag.graph.ladybug_store import default_db_path, write_run
from sar_financial_graphrag.measure.evaluation import evaluate
from sar_financial_graphrag.state import STATE

from .conftest import action, stmt

ALL = AGENT_CONFIGS["sar_graph"]["allowed"]


@pytest.fixture
def view(world):
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    STATE.unified_graph = project_flat(STATE.case_graph)
    lbt.close_all()
    write_run(default_db_path(), STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    yield lbt.LadybugView(default_db_path(), "TGT", world["t1"])
    lbt.close_all()


def _triples(n=20):
    return ([stmt("A", f"Metric{i}", float(i + 1), "2024-03-31", "2024-05-01") for i in range(n)]
            + [action("A", "TOOK", f"Move{i}", "2024-05-01") for i in range(n)]
            + [stmt("A", "Revenues", 2.0, "2025-03-31", "2025-05-01", role="result")])


def _facts(card):
    """Fact lines without their typing, as a set: which facts are on the card."""
    lines = [ln for ln in card.splitlines()[1:] if re.search(r"role=", ln)]
    return {re.sub(r" \| role=\w+|\b(TOOK|CITES|REPORTED)\b", "", ln).strip() for ln in lines}


def test_card_has_the_same_facts_under_random_headings():
    sar = case_card(_triples(), False, "H", outcome="yes", max_metrics=20, max_actions=20)
    shuf = case_card(_triples(), False, "H", outcome="yes", max_metrics=20, max_actions=20, shuffle=RoleShuffle(0.5, 1), ticker="A")
    assert _facts(shuf) == _facts(sar)
    assert [h in shuf for h in ("[SITUATION]", "[ACTION]", "[RESULT]")] == [True] * 3
    situation, rest = shuf.split("  [ACTION]")
    acts, results = rest.split("  [RESULT]")
    for block in (situation, acts):   # both true kinds occur under both headings
        assert "Metric" in block and "Move" in block
    assert "Revenues" in results and "role=result" in results


def test_capped_card_shows_the_facts_the_sar_card_shows():
    kw = dict(outcome="yes", max_metrics=8, max_actions=4)
    sar = case_card(_triples(), False, "H", **kw)
    shuf = case_card(_triples(), False, "H", shuffle=RoleShuffle(0.33, 3), ticker="A", **kw)
    assert _facts(shuf) == _facts(sar)


def test_role_is_fixed_by_seed_and_does_not_depend_on_the_true_role():
    a, b = RoleShuffle(0.4, 7), RoleShuffle(0.4, 7)
    names = [f"m{i}" for i in range(4000)]
    roles = [a.role("AAA", n, "situation") for n in names]
    assert roles == [b.role("AAA", n, "action") for n in names]
    assert abs(roles.count("action") / len(names) - 0.4) < 0.03
    assert roles != [RoleShuffle(0.4, 8).role("AAA", n, "situation") for n in names]
    assert a.role("AAA", "m1", "result") == "result"


def test_share_matches_the_cards(world):
    assert action_share() == pytest.approx(3 / 7)   # 4 cases: one metric each, three with one action


@pytest.mark.parametrize("share,other", [(0.0, "action"), (1.0, "situation")])
def test_no_tool_gives_the_true_role_away(world, view, share, other):
    """With everything called situation (or action), no tool may show the other role or the true node type."""
    for name, kv in [("situation", {}), ("precedent_cases", {}), ("neighbors", {"entity": "Revenues"}),
                     ("neighbors", {"entity": "AAA"}), ("neighbors", {"entity": "TGT"}), ("precedents", {"metric": "Revenues"}),
                     ("precedent_metrics", {}), ("scan_entities", {}), ("path", {"from": "AAA", "to": "BBB"})]:
        out = execute_tool(name, kv, view, "TGT", world["t1"], False, ALL, {}, shuffle=RoleShuffle(share, 1))
        assert not out.startswith("ERROR"), out
        out = "\n".join(ln for ln in out.splitlines() if "IN_SECTOR" not in ln)   # company fact, same in every arm
        assert f"role={other}" not in out and "ActionType" not in out, (name, out)
        assert not re.search(r"\b(TOOK|ACTS_ON)\b" if share == 0 else r"\b(REPORTS|REPORTED|CITES)\b", out), (name, out)


def test_same_protocol_as_sar_and_sar_itself_is_untouched(world, view):
    sar, shuf = AGENT_CONFIGS["sar_graph"], AGENT_CONFIGS["shuffled_graph"]
    assert {k: v for k, v in shuf.items() if k != "shuffle_roles"} == sar
    assert SEEDED["shuffled_graph"] == SEEDED["sar_graph"]
    prompts = {}
    for arm in ("sar_graph", "shuffled_graph"):
        def chat(system, user, category, max_tokens=0, arm=arm):
            prompts.setdefault(arm, []).append((system, user))
            return ("NOTE|TGT +12.0% AAA +10.0%" if "Tool result:" in user else "DECIDE|abstain|conflict"), "stop"
        run_agent(arm, view, "TGT", world["t1"], "t", chat=chat, shuffle=RoleShuffle(1.0, 1))
    assert prompts["sar_graph"][0][0] == prompts["shuffled_graph"][0][0]
    assert "role=situation" in prompts["sar_graph"][0][1]          # the shuffle never reaches the SAR arm
    assert "role=situation" not in prompts["shuffled_graph"][0][1]


@pytest.mark.parametrize("on", [True, False])
def test_measure_reports_the_control_apart_from_the_hypothesis(world, monkeypatch, on):
    def fake_chat(system, user, category, max_tokens=0):
        if "Tool result:" in user:
            return "NOTE|" + " ".join(user.split("Tool result:", 1)[1].split())[:300], "stop"
        return "DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes", "stop"

    monkeypatch.setattr("sar_financial_graphrag.agents.loop.or_agent", fake_chat)
    monkeypatch.setattr(cfg, "RUN_FULLCTX", False)
    monkeypatch.setattr(cfg, "RUN_SHUFFLED_ROLES", on)
    build.build_graph()
    rows = measure.predict()
    ev = evaluate(rows)
    assert ("shuffled_graph" in rows[0]) is on and ("shuffled" in ev["arms"]) is on
    assert not any("shuffled" in k for k in ev["ladder"])
    assert bool(ev["control"]) is on and bool(STATE.summary["control"]) is on
    measure.run_evaluation()
