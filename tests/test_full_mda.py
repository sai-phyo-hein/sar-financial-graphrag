"""The whole MD&A and both statements reach every arm: no silent cut on the way from the filing to the graph and the chunks."""
import re
from types import SimpleNamespace as NS

import pytest

from sar_financial_graphrag import build, llm
from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.agents import explore, explore_ladybug
from sar_financial_graphrag.agents.cards import case_card
from sar_financial_graphrag.extraction import chunking, pronouns
from sar_financial_graphrag.extraction import triples as tx
from sar_financial_graphrag.extraction.profiles import profile_input
from sar_financial_graphrag.graph.ladybug_store import default_db_path
from sar_financial_graphrag.sec import statements as st
from sar_financial_graphrag.state import STATE

PARA = "Net sales grew because orders for pumps in region {} rose during the quarter and prices held."
LONG = "\n\n".join(PARA.format(i) for i in range(900))                   # about 85,000 characters


def _doc(body, end="Item 3. Quantitative and Qualitative Disclosures\n"):
    return NS(doc=NS(text=lambda: f"Item 2. Management's Discussion and Analysis\n\n{body}\n\n{end}"))


def test_the_whole_section_is_kept_unless_a_limit_is_set(monkeypatch):
    text = st.extract_mda_text(_doc(LONG))
    assert len(text) > 80000 and "region 899 " in text and "Item 3" not in text
    monkeypatch.setattr(cfg, "MDA_MAX_CHARS", 0)
    assert st.extract_mda_text(_doc(LONG)) == text
    monkeypatch.setattr(cfg, "MDA_MAX_CHARS", 8000)
    short = st.extract_mda_text(_doc(LONG))
    assert 7800 < len(short) <= 8000 and text.startswith(short)


@pytest.mark.parametrize("mention", ["see Item 3. Quantitative and Qualitative Disclosures for our rate risk.",
                                     "Our controls are described in Part I, Item 4. Controls and Procedures."])
def test_a_mention_of_the_next_item_does_not_end_the_section(mention):
    text = st.extract_mda_text(_doc(LONG.replace("region 300 ", f"region 300 ({mention}) ")))
    assert "region 899 " in text


@pytest.mark.parametrize("end", ["PART II\nItem 1. Legal Proceedings", "SIGNATURES", "Part I, Item 4. Controls and Procedures",
                                 "NOTES TO CONSOLIDATED FINANCIAL STATEMENTS"])
def test_a_section_without_its_usual_end_stops_at_the_next_part(end):
    assert "Signed by" not in st.extract_mda_text(_doc(LONG, f"{end}\n\nSigned by the chief financial officer for the registrant.\n"))


def test_every_part_of_a_long_text_reaches_pronouns_chunks_and_extraction(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    seen = {"pronoun": [], "chunk": [], "extract": []}

    def chat(system, user, category, **kw):
        seen[category].append(user)
        if category == "pronoun":
            return "R|1|orders|Acme orders", "stop"
        nums = re.findall(r"region (\d+) ", user)
        return ("\n".join(f"F|DRIVER|ROSE|pumps region {i}|Driver|orders for pumps in region {i} rose during" for i in nums), "stop") \
            if category == "extract" else ("", "stop")
    for m in (tx, pronouns, chunking):
        monkeypatch.setattr(m, "or_chat", chat)
    got, chunks, n = tx.extract_filing(LONG, {"ticker": "A", "name": "Acme"}, cache_key="k")
    for users in seen.values():
        assert {int(i) for u in users for i in re.findall(r"region (\d+) ", u)} == set(range(900))
    assert max(map(len, seen["pronoun"])) < 14000 and max(map(len, seen["extract"])) < 1.6 * cfg.EXTRACT_PASSAGE_CHARS
    assert "\n".join(c["content"] for c in chunks).count("Acme orders") == len(seen["pronoun"])
    source = {c["chunk_id"]: c["content"] for c in chunks}
    assert got and all(t["object"]["name"].split()[-1] in source[t["properties"]["chunk_id"]] for t in got)
    assert n["extracted"] <= tx.MAX_FACTS_PER_PASSAGE * len(seen["extract"])
    calls = sum(map(len, seen.values()))
    tx.extract_filing(LONG, {"ticker": "A", "name": "Acme"}, cache_key="k")
    assert sum(map(len, seen.values())) == calls


def test_small_chunks_join_and_actions_are_never_capped():
    assert chunking.merge_small(["Title", "x" * 600, "y" * 600, "tail"], 500) == ["Title\n" + "x" * 600, "y" * 600 + "\ntail"]
    assert chunking.merge_small(["a", "b"], 0) == ["a", "b"]
    text = "We opened plants in Ohio and Texas after the review."
    recs = [f"F|DRIVER|OPENED|thing {i}|Driver|We opened plants in Ohio" for i in range(20)]
    recs += [f"A|CAPACITY_EXPANSION|OPENED|plant {i}|Facility|We opened plants in Ohio" for i in range(20)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tx, "or_chat", lambda *a, **k: ("\n".join(recs), "stop"))
        roles = [r["properties"]["role"] for r in tx._extract_passage([(1, text)], "", "A")]
    assert roles.count("action") == 20 and roles.count("situation") == tx.MAX_FACTS_PER_PASSAGE


def _tr(pred, name, role, **p):
    return {"subject": {"name": "A"}, "predicate": pred, "object": {"name": name, "label": "Thing"}, "properties": {"role": role, **p}}


def test_newest_actions_come_first_and_text_facts_do_not_crowd_out_figures(monkeypatch):
    monkeypatch.setattr(tx, "extract_filing", lambda text, meta, cache_key=None: (
        [_tr("OPENED", f"{text} plant", "action", chunk_id=1)], [{"chunk_id": 1, "content": text}], {}))
    got = tx.extract_triples([(None, "old"), (None, "new")], {"ticker": "A"}, "2025-01-01")
    assert [(t["object"]["name"], t["properties"]["chunk_id"]) for t in got] == [("new plant", 2), ("old plant", 1)]
    facts = [_tr("CITES", f"driver {i} of revenue", "situation") for i in range(2000)]
    assert "new plant" in tx.build_case_text([], facts + got)
    assert "new plant" in profile_input(facts + got) and len(profile_input(facts + got)) <= cfg.MAX_CONTEXT_CHARS
    figures = [_tr("REPORTED", f"us-gaap_Metric{i}", "situation", value=i + 1, source="statement", period_end="2025-03-31") for i in range(20)]
    card = case_card(facts + figures + got, False, "H")
    assert card.count("us-gaap_Metric") == cfg.CARD_MAX_METRICS - cfg.CARD_MAX_TEXT_FACTS and card.index("new plant") < card.index("old plant")


def test_only_a_decided_increase_is_an_action():
    def role(name, verb, quote):
        t = _tr(verb, name, "action", category="FINANCING", quote=quote, chunk_id=1)
        return tx.checked(t, quote)[0]["properties"]["role"]
    assert role("total borrowings", "INCREASED", "total deposits and total borrowings increased by a tenth") == "situation"
    assert role("quarterly dividend", "INCREASED", "we increased the quarterly dividend to ten cents") == "action"
    assert role("long-term debt", "REDUCED", "we reduced our long-term debt by a tenth") == "action"


def test_shared_chunks_are_held_once_and_vectors_survive_the_cache(fake_world, monkeypatch, tmp_path):
    build.run_build(["AAA"])
    texts = [c["text"] for c in STATE.chunk_store]
    assert len({id(c["vec"]) for c in STATE.chunk_store}) == len(set(texts)) < len(texts)
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path / "e"))
    monkeypatch.setattr(llm, "openrouter_post", lambda *a, **k: {"data": [{"embedding": [3.0, 4.0]}]})
    first = llm.or_embed(["x"])[0]
    monkeypatch.setattr(llm, "openrouter_post", None)
    assert first.tolist() == llm.or_embed(["x"])[0].tolist() == pytest.approx([0.6, 0.8])


def test_a_passage_shared_by_several_cases_is_shown_once(fake_world):
    build.run_build(["AAA"])
    sd = max(c["situation_date"] for c in STATE.current_cases.values())
    memory = explore.tool_get_chunks("plant", "AAA", sd, k=4)
    stored = explore_ladybug.tool_get_chunks(explore_ladybug.LadybugView(default_db_path(), "AAA", sd), "plant", k=4)
    for out in (memory, stored):
        passages = [p.split("\n", 1)[1].split("\n(more")[0] for p in out.split("--- [")[1:]]
        assert len(passages) == len(set(passages)) == 4
    assert stored == memory


def test_a_repeated_edit_does_not_multiply_the_text(monkeypatch, tmp_path):
    line = "The Company grew and the Company paid dividends to its owners."
    edit = "R|0001|the Company|Acme (the Company) and the Company's"
    lines = [line]
    assert pronouns.apply_replacements(lines, pronouns.parse_replacement_instructions("\n".join([edit] * 100 + ["R|0001|its|the Company's"]), 1)) == 0
    assert lines == ["The Company grew and Acme (the Company) and the Company's paid dividends to the Company's owners."]
    assert pronouns.apply_replacements([line], [(1, "its", "x" * 500)]) == 1

    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))                      # what the old code cached is made again
    monkeypatch.setattr(pronouns, "or_chat", lambda *a, **k: (edit, "stop"))
    pronouns.cache_set("k", {"text": line * 1000})
    assert len(pronouns.resolve_pronouns(line, {"ticker": "A"}, cache_key="k")) < 200
    assert len(pronouns.cache_get("k")["text"]) < 200
