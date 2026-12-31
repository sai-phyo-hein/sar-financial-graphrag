"""A thinking model gets room to think in every arm, and is tried without looking at accuracy."""
import json
import os

import pytest

from sar_financial_graphrag import build, cli, llm, measure
from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.measure.backtest import trial_items
from sar_financial_graphrag.runtime import USAGE, StopRun
from sar_financial_graphrag.state import STATE


@pytest.fixture
def posts(monkeypatch, tmp_path):
    sent = []

    def post(path, payload, **kw):
        sent.append(payload)
        text = "" if "nothing" in str(payload.get("messages")) else "NOTE|x"
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop" if text else "length"}], "provider": "DeepInfra",
                "usage": {"prompt_tokens": 9, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 40}, "cost": 0.01}, "data": [1]}

    monkeypatch.setattr(llm, "openrouter_post", post)
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cfg, "AGENT_PROVIDER", {"only": ["deepinfra"], "allow_fallbacks": False})
    USAGE.by_cat.clear()
    yield sent
    USAGE.by_cat.clear()


def test_thinking_is_sent_with_room_and_has_its_own_saved_answers(posts, monkeypatch):
    llm.or_agent("s", "u", "agent_sar_graph", max_tokens=320)
    assert "reasoning" not in posts[0] and posts[0]["max_tokens"] == 320
    for effort in ("low", "medium", "medium"):
        monkeypatch.setattr(cfg, "AGENT_THINKING", effort)
        llm.or_agent("s", "u", "agent_sar_graph", max_tokens=320)
    assert [p.get("reasoning") for p in posts] == [None, {"effort": "low"}, {"effort": "medium"}] and posts[1]["max_tokens"] == 4320
    llm.or_agent("s", "nothing", "agent_sar_graph")
    u = USAGE.as_dict()["agent_sar_graph"]
    assert u["calls"] == 4 and u["thinking_tokens"] == 160 and u["empty"] == 1
    llm.or_chat("s", "u", "extract")                       # only the agents think
    assert "reasoning" not in posts[-1]


def test_a_thinking_model_without_the_setting_is_stopped_early(posts, monkeypatch):
    monkeypatch.setattr(cfg, "AGENT_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(cfg, "AGENT_THINKING", "")
    with pytest.raises(StopRun, match="AGENT_THINKING"):
        llm.preflight()
    monkeypatch.setattr(cfg, "AGENT_THINKING", "medium")
    llm.preflight()
    monkeypatch.setattr(cfg, "AGENT_THINKING", "maximum")
    with pytest.raises(StopRun, match="use low, medium or high"):
        cli._check_settings("measure")


def test_trial_targets_are_the_same_every_time_and_spread_over_sectors(monkeypatch):
    items = [(f"{s}{i}", {"ticker": f"{s}{i}"}) for s in "ABCDE" for i in range(12)]
    monkeypatch.setattr(STATE, "cohorts", {k: k[0] for k, _ in items})
    picked = [k for k, _ in trial_items(items, 40)]
    assert picked == [k for k, _ in trial_items(items[::-1], 40)] and len(set(picked)) == 40
    assert {s: sum(k[0] == s for k in picked) for s in "ABCDE"} == dict.fromkeys("ABCDE", 8)


def test_trial_reports_behaviour_and_no_accuracy(world, monkeypatch, capsys):
    build.build_graph()

    def chat(system, user, category, max_tokens=0):
        return ("NOTE|" + " ".join(user.split("Tool result:", 1)[1].split())[:300] if "Tool result:" in user
                else "DECIDE|TGT YoY +12.0% like AAA +10.0% which resolved yes|yes"), "stop"

    monkeypatch.setattr("sar_financial_graphrag.agents.loop.or_agent", chat)
    monkeypatch.setattr(cfg, "RUN_FULLCTX", False)
    rep = measure.predict(trial=1)
    said = capsys.readouterr().out
    assert rep["forecasts"] == 5 and rep["targets"] and rep["thinking"] == "off"
    assert "actual=" not in said and "correct" not in json.dumps(rep) and "accuracy" not in json.dumps(rep)
    files = os.listdir(cfg.run_dir())
    assert any(f.startswith("trial_") for f in files) and "results.json" not in files


def test_typographic_characters_do_not_fail_the_grounding_check():
    from sar_financial_graphrag.agents.loop import parse_agent_line, plain, split_decision, unsupported_figures
    seen = ["TGT 2025-06:1,234.5 YoY +12.0% change to beat -3.4%; outcomes: yes 12, no 8 (20 cases); margin 41.27%; growth 8.6%"]
    line = parse_agent_line(plain("Thinking done.\n**DECIDE** | TGT\u2019s 10\u2011Q shows 1\u202f234.5, +12.0\u202f% against \u22123.4\u202f%; 60% yes | **yes**"))
    verdict, reason = split_decision(line)
    assert verdict == "yes" and unsupported_figures(reason, seen) == []
    assert unsupported_figures("margin 41.3%", seen) == [] and unsupported_figures("40% resolved no", seen) == []
    assert unsupported_figures("margin 42.3%", seen) == ["42.3"] and unsupported_figures("65% yes", seen) == ["65"]
    assert unsupported_figures("growth of 9%", seen) == ["9"]             # one digit could be anything
    assert plain("NOTE|a|b") == "NOTE|a|b" and plain("the 5 | 6 table") == "the 5 | 6 table"


SHOWN = ["PRG change to beat +55.23M; Q1 +42.22M; Q2 +12.50M; Q3 -11.04M; ITGR OUTCOME = no"]


def test_correct_sums_of_shown_amounts_are_grounded_and_wrong_ones_are_not():
    from sar_financial_graphrag.agents.loop import unsupported_figures
    good = "Q1 was +$42.22 M, Q2 +$12.50 M, Q3 -$11.04 M, giving $43.68 M so far, still $11.55 M short of the $55.23 M to beat"
    assert unsupported_figures(good, SHOWN) == []
    assert unsupported_figures(good.replace("43.68", "44.68"), SHOWN) == ["11.55", "44.68"]
    assert unsupported_figures(good.replace("11.55", "12.55"), SHOWN) == ["12.55"]
    assert unsupported_figures("Q1 +$42.22 M and Q2 +$12.50 M already sum to $54.72 M", SHOWN) == []


def test_the_text_arm_may_subtract_two_statement_lines():
    from sar_financial_graphrag.agents.loop import unsupported_figures
    text = ["--- [TGT]\nus-gaap_Revenues was 185585, as of 2024-03-31 (Q)\nus-gaap_Revenues was 70234, as of 2023-03-31 (Q)\nin thousands"]
    assert unsupported_figures("revenue rose by $115,351 thousand", text) == []
    assert unsupported_figures("revenue rose by $116,351 thousand", text) == ["116351"]
    assert unsupported_figures("revenue of $185.585 M", text) == [] and unsupported_figures("revenue of $186.585 M", text) == ["186.585"]


def test_a_refused_decision_is_named_once_and_not_repeated_for_ever(world):
    from sar_financial_graphrag.agents.loop import MAX_REJECTED, run_agent

    from .test_agent_loop import ScriptedChat, _setup
    chat, audit = ScriptedChat("DECIDE|TGT grew 37.5% like AAA which resolved yes|yes"), {}
    d, notes, _ = run_agent("sar_graph", _setup(world), "TGT", world["t1"], "test", chat=chat, audit=audit)
    assert d is None and audit["grounded"] is False and len(audit["rejected"]) == MAX_REJECTED == 3
    asked = [u for _, u in chat.prompts if "Your last DECIDE was refused" in u]
    assert len(asked) == 2 and "37.5 is in no tool result" in asked[0] and not any("37.5" in n for n in notes[:-1])
    assert not any("Tool result:" in u and "refused" in u for _, u in chat.prompts)          # it never becomes a note
