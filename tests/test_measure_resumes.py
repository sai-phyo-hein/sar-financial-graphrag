import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag import llm
from sar_financial_graphrag.measure import backtest
from sar_financial_graphrag.runtime import USAGE, StopRun
from sar_financial_graphrag.state import STATE


def test_an_agent_answer_is_paid_for_once_per_arm_model_and_provider(monkeypatch, tmp_path):
    asked = []

    def chat(model, system, user, category, **kw):
        asked.append((model, category))
        return ("" if user == "empty" else f"DECIDE|yes|{len(asked)}"), "stop"

    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(llm, "chat_model", chat)
    first = llm.or_agent("s", "u", "agent_sar_graph", max_tokens=320)
    assert llm.or_agent("s", "u", "agent_sar_graph", max_tokens=320) == first and len(asked) == 1
    llm.or_agent("s", "u", "agent_simple_graph", max_tokens=320)              # another arm asks for itself
    llm.or_agent("s", "u2", "agent_sar_graph", max_tokens=320)
    monkeypatch.setattr(cfg, "AGENT_PROVIDER", {"only": ["deepinfra"]})
    llm.or_agent("s", "u", "agent_sar_graph", max_tokens=320)
    assert len(asked) == 4                                                    # answers of an unpinned run are never reused
    for _ in range(2):
        llm.or_agent("s", "empty", "agent_sar_graph")                         # an empty answer is not kept
    assert len(asked) == 6


def test_measure_needs_a_pinned_provider_and_stops_at_its_budget(world, monkeypatch):
    STATE.unified_graph, STATE.case_graph = {"nodes": {}, "edges": []}, {"typed_situations": True}
    STATE.current_cases.update({"AAA": {"situation_date": world["t1"], "ticker": "AAA"}})
    monkeypatch.setattr(cfg, "AGENT_PROVIDER", None)
    with pytest.raises(StopRun, match="AGENT_PROVIDER_ONLY"):
        backtest.predict()
    monkeypatch.setattr(cfg, "AGENT_PROVIDER", {"only": ["deepinfra/turbo"], "allow_fallbacks": False})
    monkeypatch.setattr(backtest, "predict_one_ticker", lambda *a: "done")
    monkeypatch.setattr(USAGE, "cost", lambda: 12.0)
    with pytest.raises(StopRun, match="MEASURE_MAX_USD"):
        backtest.predict()


def test_the_check_names_the_provider_and_its_price(monkeypatch, capsys):
    monkeypatch.setattr(llm, "openrouter_post", lambda path, payload: {"provider": "DeepInfra", "usage": {"prompt_tokens": 90, "completion_tokens": 10, "cost": 1e-5}})
    llm.preflight()
    assert "served by DeepInfra, about $0.10 per million tokens" in capsys.readouterr().out


def test_a_bot_protection_page_is_retried_and_an_outage_stops_the_run(world, monkeypatch):
    from types import SimpleNamespace as NS
    page = NS(status_code=403, text='<!DOCTYPE html><html lang="en-US"><head><title>Just a moment...</title>')
    good = NS(status_code=200, text="", raise_for_status=lambda: None, json=lambda: {"choices": [{"message": {"content": "ok"}}]})
    replies = [page, page, good]
    monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: replies.pop(0))
    assert llm.openrouter_post("/chat/completions", {"model": "m"})["choices"]
    replies[:] = [NS(status_code=403, text='{"error": {"message": "key not allowed"}}')]
    with pytest.raises(StopRun, match="403"):
        llm.openrouter_post("/chat/completions", {"model": "m"})

    def down(*a, **k):
        raise llm.OpenRouterUnavailable("down")
    monkeypatch.setattr(backtest, "agent_view", lambda *a: None)
    monkeypatch.setattr(backtest, "run_agent", down)
    with pytest.raises(StopRun, match="did not answer"):
        backtest.predict_one_ticker(("AAA", {"ticker": "AAA", "actual": "yes", "situation_date": world["t1"]}))
