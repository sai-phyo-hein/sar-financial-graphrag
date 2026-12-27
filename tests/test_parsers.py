import pandas as pd

from sar_financial_graphrag.agents.loop import decision_is_grounded, parse_decision, parse_kv, unsupported_figures
from sar_financial_graphrag.extraction.chunking import chunk_into_large_sections, parse_chunk_ranges
from sar_financial_graphrag.extraction.pronouns import apply_replacements, parse_replacement_instructions
from sar_financial_graphrag.extraction.triples import deduplicate_triples, parse_compact_triples
from sar_financial_graphrag.graph.quant import pair_yoy, parse_statement_facts
from sar_financial_graphrag.graph.registry import parse_pair_decisions
from sar_financial_graphrag.sec.statements import clean_statement_text


def test_parse_compact_triples_stamps_system_fields_and_rejects_numbers():
    resp = ("T|REACHED|us-gaap_Revenues|Metric|value=10.5;reference_year=2024\n"
            "T|GREW|12.5|Metric|value=1\n"            # bare number object -> rejected
            "T|EXPANDED_INTO|new region Value|Market|role=bogus\n"
            "<END>")
    tr = parse_compact_triples(resp, "ACME", "situation", "2024-05-01", 3)
    assert [t["object"]["name"] for t in tr] == ["us-gaap_Revenues", "new region"]
    assert tr[1]["properties"]["role"] == "situation"           # model value overridden
    assert tr[0]["properties"] == {"value": "10.5", "reference_year": "2024", "role": "situation",
                                   "file_date": "2024-05-01", "chunk_id": 3}
    assert len(deduplicate_triples(tr + [dict(tr[0], properties={**tr[0]["properties"], "chunk_id": 9})])) == 2


def test_parse_chunk_ranges_gap_fills_and_never_drops():
    assert parse_chunk_ranges("C|3-4\nC|7-8\n###END###", 10) == [{"start": 1, "end": 2}, {"start": 3, "end": 6},
                                                                  {"start": 7, "end": 10}]
    assert parse_chunk_ranges("garbage", 5) == [{"start": 1, "end": 5}]


def test_large_sections_split_oversized_paragraphs():
    text = "\n".join(["word " * 50] * 40)
    secs = chunk_into_large_sections(text, max_tokens=200)
    assert len(secs) > 1 and all(s for s in secs)


def test_pronoun_edits_are_local():
    lines = ["We grew revenue.", "The Company opened a plant."]
    ins = parse_replacement_instructions("R|0001|We|Acme Corp\nR|0002|The Company|Acme Corp\nR|0009|x|y\nnoise", 2)
    assert len(ins) == 2
    assert apply_replacements(lines, ins) == 0
    assert lines == ["Acme Corp grew revenue.", "Acme Corp opened a plant."]


def test_statement_text_round_trip_and_yoy():
    df = pd.DataFrame({"concept": ["Revenues", "NetIncome"],
                       "2025-03-31": [110.0, 5.0], "2024-03-31": [100.0, None]})
    text = clean_statement_text(df)
    facts = parse_statement_facts(text)
    assert ("Revenues", 110.0) in [(c, v) for c, v, _ in facts]
    yo = pair_yoy(facts)
    (v, prior, yoy) = [val for (c, d), val in yo.items() if c == "Revenues" and d.year == 2025][0]
    assert (v, prior) == (110.0, 100.0) and abs(yoy - 0.10) < 1e-9


def test_decision_parsing_is_word_bounded():
    assert parse_decision("DECIDE|yes|because") == "yes"
    assert parse_decision("I cannot say, not sure") is None      # 'not'/'cannot' are not 'no'
    assert parse_decision("Final: no") == "no"
    assert parse_kv("metric=Revenues; k=3;bad") == {"metric": "Revenues", "k": "3"}


def test_grounding_rejects_fabricated_figures():
    notes = ["TGT revenue YoY +12.0%", "AAA YoY +10.0% resolved yes"]
    assert decision_is_grounded("TGT +12.0% like AAA (+10.0%, yes)", notes, ["AAA"])
    assert unsupported_figures("TGT grew 37.5%", notes) == ["37.5"]
    assert not decision_is_grounded("no data available for precedent", notes, ["AAA"])


def test_registry_decision_parser_defaults_to_different():
    assert parse_pair_decisions("1|SAME|B\n3|DIFFERENT", 3) == [(True, "B"), (False, "B"), (False, "A")]
