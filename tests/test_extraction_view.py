"""The extraction page: only reads, shows each record where the build puts it, and says why others were rejected."""
import base64
import gzip
import json
import os
import re

import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.cache import cache_set, case_key
from sar_financial_graphrag.cli import main
from sar_financial_graphrag.extraction.triples import extract_triples

TEXT = "\n".join(["=== FY2025 Q1 MD&A (2025-05-07) ===",
                  "In March 2025 we acquired Orbit Labs for cash and closed the deal.",
                  "Segment sales fell because of lower demand from hospitals </script><b>."])


def _rec(kind, category, verb, name, quote, chunk=2):
    return {"subject": {"name": "AAA", "label": "Ticker"}, "predicate": verb, "object": {"name": name, "label": "Company"},
            "properties": {"role": kind, "category": category, "quote": quote, "chunk_id": chunk}}


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cfg, "OUTPUT_DIR", str(tmp_path / "runs"))
    monkeypatch.setattr(cfg, "STUDY_FIRMS", str(tmp_path / "none.csv"))
    head, *body = TEXT.split("\n")
    key = case_key("AAA", "0001-25-000001", "mdna")
    cache_set(f"{key}_records", {
        "chunks": [{"chunk_id": 1, "content": head}, {"chunk_id": 2, "content": "\n".join(body)}],
        "records": [_rec("action", "ACQUISITION", "ACQUIRED", "Orbit Labs", "we acquired Orbit Labs for cash"),
                    _rec("situation", "DRIVER", "FELL", "lower demand", "Segment sales fell because of lower demand from hospitals"),
                    _rec("action", "DIVESTITURE", "SOLD", "Moon Labs", "we sold Moon Labs to a competitor last year")]})
    return tmp_path, key


def _tree(path):
    return {os.path.join(d, f): os.stat(os.path.join(d, f)).st_mtime_ns for d, _, fs in os.walk(path) for f in fs}


def _data(page, name):
    blob = re.search(rf'id="{name}">([^<]*)</script>', page).group(1)
    return json.loads(gzip.decompress(base64.b64decode(blob)))


def test_records_are_shown_where_the_build_puts_them(saved):
    tmp, key = saved
    built = extract_triples([(key, TEXT)], {"ticker": "AAA"}, "2025-05-07")
    snap = tmp / "runs" / "r1" / "checkpoints" / "graph"
    snap.mkdir(parents=True)
    figure = {"subject": {"name": "AAA", "label": "Ticker"}, "predicate": "REPORTED", "object": {"name": "Revenues", "label": "Metric"},
              "properties": {"value": 5.0, "period_end": "2025-03-31", "source": "statement", "role": "situation", "yoy_pct": 2.0}}
    result = {**figure, "properties": {**figure["properties"], "role": "result", "period_end": "2025-06-30"}}
    (snap / "triples.json").write_text(json.dumps([{"ticker": "AAA", "situation_date": "2025-05-07", "result_known_date": "2025-08-05",
                                                    "result": "yes", "triples": [*built, figure, result]}]))
    (snap / "plans.json").write_text(json.dumps([{"ticker": "AAA", "cmeta": {"name": "Triple A"},
                                                  "targets": [{"target_label": [2025, 2], "situation_date": "2025-05-07"}]}]))
    before = _tree(tmp)
    assert main(["view", "--out", str(tmp / "page.html")]) == 0
    after = _tree(tmp)
    assert after.pop(str(tmp / "page.html")) and after == before           # nothing written to the cache or the run
    page = (tmp / "page.html").read_text(encoding="utf-8")
    firm, meta = _data(page, "firm-AAA"), _data(page, "meta")
    filing, case = firm["filings"][0], firm["cases"][0]
    assert [r[1] for r in filing["records"]] == [1, 0, 2]                   # action, situation, rejected
    assert filing["records"][0][4] == "ACQUISITION" and filing["records"][2][6] == "quote not in the text"
    assert filing["label"] == "FY2025 Q1" and [c[2] for c in filing["chunks"]] == [False, True]
    assert {(filing["records"][j][1], filing["records"][j][3]) for _, j in case["facts"]} == {
        (t["properties"]["role"] == "action", t["object"]["name"]) for t in built}
    assert case["target"] == "FY2025 Q2" and case["outcome"] == "yes"
    assert case["figures"][0][1] == "2025-03-31" and case["results"][0][1] == "2025-06-30"
    assert meta["firms"][0]["name"] == "Triple A" and meta["firms"][0]["counts"] == [1, 1, 1] and meta["firms"][0]["differ"] == 0


def test_works_before_a_run_is_finished(saved, capsys):
    tmp, _ = saved
    case_date = "2025-05-07"
    cache_set(f"{case_key('AAA', case_date, 'action_triples')}_chunks", [{"chunk_id": 1, "content": TEXT}])
    assert main(["view", "--firms", "aaa", "--out", str(tmp / "page.html")]) == 0
    case = _data((tmp / "page.html").read_text(encoding="utf-8"), "firm-AAA")["cases"][0]
    assert case["date"] == case_date and len(case["facts"]) == 2 and case["outcome"] is None and not case["figures"]
    assert "no finished run" in capsys.readouterr().out


def test_no_saved_extraction_is_a_clear_stop(saved):
    assert main(["view", "--firms", "ZZZ", "--out", str(saved[0] / "page.html")]) == 1
    assert not (saved[0] / "page.html").exists()
