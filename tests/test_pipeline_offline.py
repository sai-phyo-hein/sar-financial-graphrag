import os

import pytest

from sar_financial_graphrag import build, measure
from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.measure import backtest
from sar_financial_graphrag.measure.evaluation import evaluate
from sar_financial_graphrag.state import STATE


def test_build_graph_writes_artifacts_and_ladybug(world):
    build.build_graph()
    measure.graph_report(draw=True)
    rd = cfg.run_dir()
    for f in ("case_schema.png", "case_schema.json", "network_schema.png", "network_schema.json", "case_graph.lbdb"):
        assert os.path.exists(os.path.join(rd, f)), f
    snap = os.path.join(rd, "checkpoints", "graph")
    assert os.path.exists(os.path.join(snap, "case_graph.json"))
    assert STATE.unified_graph["edges"]


def test_predict_with_scripted_model(world, monkeypatch):
    from sar_financial_graphrag.agents.explore_ladybug import LadybugView
    build.build_graph()
    view = backtest.agent_view("TGT", world["t1"])
    assert isinstance(view, LadybugView) and os.path.exists(view.db_path)

    def fake_chat(system, user, category, max_tokens=0):
        if "Tool result:" in user:
            return "NOTE|" + " ".join(user.split("Tool result:", 1)[1].split())[:300], "stop"
        return "DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes", "stop"

    monkeypatch.setattr("sar_financial_graphrag.agents.loop.or_agent", fake_chat)
    monkeypatch.setattr(cfg, "RUN_FULLCTX", False)
    rows = measure.predict()
    assert rows[0]["sar_graph"] == "yes" and rows[0]["simple_graph"] == "yes"
    assert "analogical" in rows[0] and "analogical" in rows[0]["calls"]
    assert evaluate(rows)["arms"]["sar"]["accuracy"] == 1.0


def test_measure_runs_from_a_saved_build_in_a_fresh_state(world, monkeypatch):
    """Build, wipe memory, then measure from what build saved on disk (as `sar-graphrag measure` does)."""
    from sar_financial_graphrag.agents.explore_ladybug import close_all
    build.build_graph()
    run_id = cfg.RUN_ID
    n_cases, n_targets = len(STATE.case_store), len(STATE.current_cases)
    STATE.reset()
    close_all()
    monkeypatch.setattr(cfg, "RUN_ID", "some_other_run")

    def fake_chat(system, user, category, max_tokens=0):
        if "Tool result:" in user:
            return "NOTE|" + " ".join(user.split("Tool result:", 1)[1].split())[:300], "stop"
        return "DECIDE|yes|TGT YoY +12.0% like AAA +10.0% which resolved yes", "stop"

    monkeypatch.setattr("sar_financial_graphrag.agents.loop.or_agent", fake_chat)
    monkeypatch.setattr(cfg, "RUN_FULLCTX", False)
    monkeypatch.setattr(cfg, "RUN_VERIFY", False)
    measure.run_measure()                         # no run id: picks the latest saved build
    assert cfg.RUN_ID == run_id
    assert len(STATE.case_store) == n_cases and len(STATE.current_cases) == n_targets
    assert STATE.rows[0]["sar_graph"] == "yes"
    for f in ("results.json", "summary.json", "feasibility_report.json"):
        assert os.path.exists(os.path.join(cfg.run_dir(), f)), f


def test_several_targets_per_firm(world, monkeypatch):
    """BBB is scored twice (two target quarters); its earlier target is a precedent for the later one."""
    for c in world["cases"][1:3]:
        STATE.current_cases[f"BBB@{c['situation_date']}"] = {
            "ticker": "BBB", "case_text": c["case_text"], "sit_tr": [c["triples"][0]], "act_tr": c["triples"][1:],
            "situation_date": c["situation_date"], "result_known_date": c["result_known_date"], "actual": c["result"]}
    build.build_graph()

    def fake_chat(system, user, category, max_tokens=0):
        if "Tool result:" in user:
            return "NOTE|" + " ".join(user.split("Tool result:", 1)[1].split())[:300], "stop"
        return "DECIDE|yes|YoY +12.0% like AAA which resolved yes", "stop"

    monkeypatch.setattr("sar_financial_graphrag.agents.loop.or_agent", fake_chat)
    monkeypatch.setattr(cfg, "RUN_FULLCTX", False)
    rows = measure.predict()
    assert sorted(r["target_id"] for r in rows) == ["BBB@2024-06-01", "BBB@2025-06-01", f"TGT@{world['t1']}"]
    assert "firm-clustered interval" in STATE.summary["independence_note"]
    # targets' own outcomes never feed the majority baseline: only AAA's historical "yes" remains
    assert STATE.majority_class == "yes" and STATE.base_rate == 1.0


def test_ladybug_is_required_and_on_disk(world, monkeypatch):
    """The build always writes a LadybugDB file; without it the agents refuse to run (no in-memory
    fallback), and the database can't be put in memory."""
    import shutil

    from sar_financial_graphrag.agents.explore_ladybug import close_all
    from sar_financial_graphrag.build.bundle import load_build
    from sar_financial_graphrag.graph.ladybug_store import connect, default_db_path
    build.build_graph()
    db = default_db_path()
    assert os.path.exists(db) and not hasattr(cfg, "GRAPH_BACKEND")
    close_all()
    shutil.rmtree(db) if os.path.isdir(db) else os.remove(db)
    with pytest.raises(FileNotFoundError, match="LadybugDB"):
        backtest.agent_view("TGT", world["t1"])
    with pytest.raises(FileNotFoundError, match="LadybugDB"):
        load_build(cfg.RUN_ID)
    for bad in ("", ":memory:", " :MEMORY: "):
        with pytest.raises(ValueError, match="file on disk"):
            connect(bad)
    monkeypatch.setattr(cfg, "LADYBUG_DB_PATH", ":memory:")
    with pytest.raises(ValueError, match="file on disk"):
        default_db_path()
