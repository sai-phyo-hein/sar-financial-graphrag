import json

import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag import llm


class Reply:
    def __init__(self, status, body, headers=None):
        self.status_code, self.body, self.text, self.headers = status, body, json.dumps(body), headers or {}

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"status {self.status_code}")


OK = Reply(200, {"choices": [{"message": {"content": "OK"}}]})
BUSY = Reply(429, {"error": {"message": "Provider returned error", "metadata": {"provider_name": "DeepInfra", "raw": "model is busy"}}})


@pytest.fixture
def client(monkeypatch):
    slept, said, replies = [], [], []
    monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "x")
    monkeypatch.setattr(llm.time, "sleep", slept.append)
    monkeypatch.setattr(llm, "warn", said.append)
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: replies.pop(0) if len(replies) > 1 else replies[0])
    return replies, slept, said


def test_a_long_rate_limit_is_waited_out(client):
    replies, slept, said = client
    replies += [BUSY] * 15 + [Reply(200, {"error": {"code": 429, "message": "busy"}}), OK]
    assert llm.openrouter_post("/chat/completions", {"model": "m"}) == OK.body
    assert len(slept) == 16 and max(slept) <= 60 and "DeepInfra | model is busy" in said[0]


def test_patience_ends(client, monkeypatch):
    replies, slept, _ = client
    monkeypatch.setattr(cfg, "RATE_LIMIT_PATIENCE_SECS", 300)
    replies.append(BUSY)
    with pytest.raises(llm.OpenRouterUnavailable, match="refused for 5 minutes"):
        llm.openrouter_post("/chat/completions", {"model": "m"})
    assert 299.9 <= sum(slept) <= 301


def test_the_server_says_how_long(client):
    replies, slept, _ = client
    replies += [Reply(429, {}, {"Retry-After": "75"}), OK]
    llm.openrouter_post("/chat/completions", {"model": "m"})
    assert slept == [75]


def test_other_failures_still_end_after_eight_tries(client):
    replies, slept, _ = client
    replies.append(Reply(502, {}))
    with pytest.raises(llm.OpenRouterUnavailable, match="after 8 transient"):
        llm.openrouter_post("/chat/completions", {"model": "m"})
    assert len(slept) == 8
