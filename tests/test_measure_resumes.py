from sar_financial_graphrag import config as cfg
from sar_financial_graphrag import llm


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
    assert len(asked) == 4
    for _ in range(2):
        llm.or_agent("s", "empty", "agent_sar_graph")                         # an empty answer is not kept
    assert len(asked) == 6
