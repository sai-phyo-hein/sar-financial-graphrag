"""H is SAR vs untyped, so the two graph arms may differ in the typing and in nothing else."""
import re

import pytest

from sar_financial_graphrag.agents import explore_ladybug as lbt
from sar_financial_graphrag.agents import prompts
from sar_financial_graphrag.agents.explore import SCHEMA_RELATIONS, UNTYPED_RELATION
from sar_financial_graphrag.agents.loop import AGENT_CONFIGS, SEEDED, execute_tool
from sar_financial_graphrag.graph.case_graph import build_case_graph, project_flat
from sar_financial_graphrag.graph.ladybug_store import default_db_path, write_run
from sar_financial_graphrag.state import STATE

from .conftest import stmt

ALL = AGENT_CONFIGS["sar_graph"]["allowed"]


def untag(text):
    """Remove the typing (role headings, role=, role column, schema edge labels, ActionType) and nothing else."""
    out = []
    for line in text.splitlines():
        if re.fullmatch(r"\s*\[(SITUATION|ACTION|RESULT|OTHER)\]", line):
            continue
        line = re.sub(r"\[(SITUATION|ACTION|RESULT)\] (?=[A-Zo])", "", line)          # beside a node's name, in links and paths
        line = line.replace("  [RESULT]  (", "  what followed (")
        line = re.sub(r" \| role=[\w-]+", "", line).replace(" role |", "")
        line = re.sub(r"\b(" + "|".join(SCHEMA_RELATIONS) + r")\b", UNTYPED_RELATION, line)
        line = line.replace("| situation filed", "| filed") if "PRECEDENT" in line else line
        out.append(re.sub(r"\bActionType\b", "Entity", line))
    return "\n".join(out)


@pytest.mark.parametrize("name,kv", [
    ("situation", {}), ("precedent_cases", {}), ("compare", {"metric": "Revenues"}),
    ("neighbors", {"entity": "Revenues"}), ("neighbors", {"entity": "AAA"}), ("neighbors", {"entity": "TGT"}),
    ("precedents", {"metric": "Revenues"}), ("precedent_metrics", {}), ("scan_entities", {}),
    ("path", {"from": "AAA", "to": "BBB"}), ("paths", {}), ("paths", {"through": "PRICE_DECREASE"})])
def test_tool_output_is_the_same_apart_from_the_tags(world, name, kv):
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    STATE.unified_graph = project_flat(STATE.case_graph)
    lbt.close_all()
    write_run(default_db_path(), STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    view = lbt.LadybugView(default_db_path(), "TGT", world["t1"])
    sar, blind = (execute_tool(name, kv, view, "TGT", world["t1"], strip, ALL, {}) for strip in (False, True))
    lbt.close_all()
    assert not blind.startswith("ERROR")
    assert untag(sar) == blind
    assert not re.search(r"\brole\b|\bactions?\b|\bsituation\b", blind, re.I)


def test_card_with_actions_and_results_has_one_order():
    from sar_financial_graphrag.agents.cards import case_card
    act = {"subject": {"name": "A"}, "predicate": "TOOK", "object": {"name": "Sales force expansion", "label": "ActionType"},
           "properties": {"role": "action", "value": 5, "reference_year": 2025}}
    tr = [act, stmt("A", "Assets", 9.0, "2024-03-31", "2024-05-01"), stmt("A", "Revenues", 1.0, "2024-03-31", "2024-05-01"),
          stmt("A", "Revenues", 2.0, "2025-03-31", "2024-05-01", role="result", known_at="2025-05-01")]
    assert untag(case_card(tr, False, "H", outcome="yes")) == case_card(tr, True, "H", outcome="yes")


def test_prompts_and_budget_are_the_same_apart_from_the_tag_definitions():
    sar, blind = prompts.agent_system_prompt("sar", "TGT"), prompts.agent_system_prompt("simple", "TGT")
    assert sar.replace(prompts.SAR_ROLE_GUIDANCE, "").replace("A typed graph", "A graph") == blind
    assert not re.search(r"\b(match|check|compare|first|then|weigh)\b", prompts.SAR_ROLE_GUIDANCE, re.I)
    assert SEEDED["sar_graph"] == SEEDED["simple_graph"]
    assert AGENT_CONFIGS["sar_graph"]["allowed"] == AGENT_CONFIGS["simple_graph"]["allowed"]
