"""The build must not pay twice for a filing, nor pay a model to copy figures that are parsed exactly."""
import re

from sar_financial_graphrag import build
from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.extraction import triples as tx
from sar_financial_graphrag.extraction.profiles import profile_input
from sar_financial_graphrag.state import STATE

from .fake_filings import _chat


def test_each_filing_is_extracted_once_and_no_statement_line_goes_to_the_extractor(fake_world, monkeypatch):
    seen = {"extract": [], "pronoun": [], "chunk": []}

    def spy(system, user, category, **kw):
        if category in seen:
            seen[category].append(user)
        return _chat(system, user, category, **kw)
    for m in ("triples", "pronouns", "chunking"):
        monkeypatch.setattr(f"sar_financial_graphrag.extraction.{m}.or_chat", spy)
    build.run_build(["AAA"])
    assert seen["extract"] and not any("us-gaap" in u for u in seen["extract"] + seen["pronoun"])
    for users in seen.values():
        assert len(users) == len(set(users))
    quarters = {q for u in seen["extract"] for q in re.findall(r"=== (FY\d+ Q\d) MD&A", u)}
    assert len(quarters) == len(seen["extract"]) < 4 * len(STATE.case_store)       # cases overlap; filings are shared
    for c in STATE.case_store:
        acts = [t["properties"] for t in c["triples"] if t["properties"]["role"] == "action"]
        assert acts and all(p["file_date"] == str(c["situation_date"]) for p in acts)   # stamped per case, never the cached date
        assert "us-gaap_Revenues" in c["case_text"] and "new plant" in c["case_text"]


def test_resolved_text_is_split_like_the_stored_chunks(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tx, "chunk_document_two_stage", lambda text, **k: [
        {"chunk_id": 1, "content": "We grew\nfast."}, {"chunk_id": 2, "content": "We acquired Orbit Labs today."}])
    monkeypatch.setattr(tx, "resolve_pronouns", lambda text, *a, **k: text.replace("We", "Acme"))
    monkeypatch.setattr(tx, "or_chat", lambda *a, **k: ("A|ACQUISITION|ACQUIRED|Orbit Labs|Company|Acme acquired Orbit Labs today\n<END>", "stop"))
    got, chunks, n = tx.extract_filing("x", {"ticker": "A"})
    assert [c["content"] for c in chunks] == ["Acme grew\nfast.", "Acme acquired Orbit Labs today."] and n["extracted"] == 2
    out = tx.extract_triples([("a", "x"), ("b", "y")], {"ticker": "A"}, "2025-01-01", cache_key="k")
    assert len(out) == 1 and [c["chunk_id"] for c in tx.cache_get("k_chunks")] == [1, 2, 3, 4]


def test_compact_profile_input_keeps_every_figure(fake_world):
    build.run_build(["AAA"])
    c = STATE.case_store[0]
    text = profile_input(c["triples"])
    facts = [t for t in c["triples"] if t["properties"].get("source") == "statement" and t["properties"]["role"] == "situation"]
    assert facts
    for t in facts:
        p = t["properties"]
        line = next(ln for ln in text.splitlines() if ln.startswith(t["object"]["name"] + ":"))
        assert p["period_end"] in line and f"= {p['value']:.0f}" in line
        assert p.get("yoy_pct") is None or f"({p['yoy_pct']:+}% YoY)" in line
    assert "result" not in text.lower() and "new plant" in text
