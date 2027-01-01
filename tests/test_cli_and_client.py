"""Things the other offline tests stub out: the command line and the OpenRouter client's signatures."""
import json
import os

import pytest

from sar_financial_graphrag import cli, llm
from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.checkpoint import checkpoint
from sar_financial_graphrag.graph.case_graph import build_case_graph
from sar_financial_graphrag.state import STATE


@pytest.mark.parametrize("cmd", ["plan", "build", "measure", "verify", "run", "draw-study-firms", "restore-cache", "ladybug-query"])
def test_every_command_parses(cmd):
    with pytest.raises(SystemExit) as e:
        cli.main([cmd, "--help"])
    assert e.value.code == 0


def test_chat_and_judge_send_max_tokens_and_survive_null_content(monkeypatch):
    sent = []

    def post(path, payload, **_):
        sent.append(payload)
        return {"choices": [{"message": {"content": None}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": None, "completion_tokens": None}}

    monkeypatch.setattr(llm, "openrouter_post", post)
    assert llm.or_chat("s", "u", category="t", max_tokens=77) == ("", "length")
    assert llm.or_judge("s", "u", "m", category="t", max_tokens=88) == ""
    assert [p["max_tokens"] for p in sent] == [77, 88 + cfg.JUDGE_THINKING_TOKENS]


def test_checkpoint_exports_cases_triples_and_registry(world):
    STATE.case_graph = build_case_graph(STATE.case_store, STATE.registries)
    checkpoint("graph")
    out = os.path.join(cfg.run_dir(), "checkpoints", "graph")
    assert {"case_store.json", "triples.json", "resolver.json"} <= set(os.listdir(out))
    with open(os.path.join(out, "resolver.json")) as f:
        assert json.load(f)["entity"]["raw_to_canonical"]
