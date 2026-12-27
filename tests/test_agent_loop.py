from sar_financial_graphrag.agents.explore_ladybug import LadybugView, close_all
from sar_financial_graphrag.agents.loop import run_agent
from sar_financial_graphrag.graph.case_graph import build_case_graph, project_flat
from sar_financial_graphrag.graph.ladybug_store import default_db_path, write_run
from sar_financial_graphrag.state import STATE


class ScriptedChat:
    """Plays the model: notes everything it is shown, then decides citing a precedent."""

    def __init__(self, decide_line):
        self.decide_line = decide_line
        self.prompts = []

    def __call__(self, system, user, category, max_tokens=0):
        self.prompts.append((system, user))
        if "Tool result:" in user:
            body = user.split("Tool result:", 1)[1]
            return "NOTE|" + " ".join(body.split())[:300], "stop"
        return self.decide_line, "stop"


def _setup(world):
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    STATE.unified_graph = project_flat(STATE.case_graph)
    close_all()
    write_run(default_db_path(), STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    return LadybugView(default_db_path(), "TGT", world["t1"])


def test_sar_agent_is_seeded_and_grounded(world):
    view = _setup(world)
    chat = ScriptedChat("DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes")
    d, notes, n = run_agent("sar_graph", view, "TGT", world["t1"], "test", chat=chat)
    assert d == "yes" and n == 2
    assert "[SITUATION]" in chat.prompts[0][1] and "[ACTION]" in chat.prompts[0][1]
    assert "PRECEDENT AAA" in chat.prompts[1][1]


def test_untyped_agent_never_sees_roles(world):
    view = _setup(world)
    chat = ScriptedChat("DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes")
    run_agent("simple_graph", view, "TGT", world["t1"], "test", chat=chat)
    for system, user in chat.prompts:
        for word in ("[SITUATION]", "[ACTION]", "role=", "ROLE"):
            assert word not in system and word not in user


def test_fabricated_figures_end_in_abstain(world):
    view = _setup(world)
    chat = ScriptedChat("DECIDE|no|TGT shrank 37.5% unlike AAA")
    d, notes, _ = run_agent("sar_graph", view, "TGT", world["t1"], "test", chat=chat)
    assert d is None and notes[-1].startswith("DECISION: abstain")
    assert not any("37.5" in n for n in notes[:-1])   # the fabricated figure never enters the notes
