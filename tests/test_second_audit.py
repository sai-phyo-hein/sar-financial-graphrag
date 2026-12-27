"""Regression tests for the second audit (see the README, "Second audit")."""
import random
from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag import llm
from sar_financial_graphrag.agents import loop
from sar_financial_graphrag.extraction import triples as tx
from sar_financial_graphrag.extraction.pronouns import apply_replacements
from sar_financial_graphrag.graph.registry import Registry
from sar_financial_graphrag.graph.taxonomy import action_type, classify_action
from sar_financial_graphrag.measure import backtest
from sar_financial_graphrag.measure.evaluation import clustered, evaluate, paired_delta_ci, verdict
from sar_financial_graphrag.sec import statements as st
from sar_financial_graphrag.state import STATE

CONTRACT = "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax"


def filing(rows, col="2025-06-30 (Q2)"):
    """rows: (concept, value[, is_segment_row])"""
    df = pd.DataFrame([{"concept": r[0], "label": r[0], col: float(r[1]), "dimension": len(r) > 2} for r in rows])
    return NS(financials=NS(income_statement=lambda: df))


def bank(nii, fees):
    return filing([("us-gaap_InterestAndDividendIncomeOperating", nii * 1.5), ("us-gaap_InterestIncomeExpenseNet", nii),
                   (CONTRACT, fees), ("us-gaap_NoninterestIncome", fees * 3)])


def test_bank_revenue_is_not_its_fee_income():
    fs = [bank(100, 9), bank(110, 7), bank(130, 6)]
    assert st.comparable_revenues(*fs) == [100, 110, 130]
    assert st.drift_adjusted_sign(*st.comparable_revenues(*fs)) == "yes"


def test_total_revenue_beats_one_of_its_parts_and_other_companies_keep_contract_revenue():
    assert st.revenue_value(filing([(CONTRACT, 40), ("us-gaap_OperatingLeaseLeaseIncome", 60), ("us-gaap_Revenues", 100)])) == 100
    # an industrial firm reports net interest too; it is not a bank
    assert st.revenue_value(filing([("us-gaap_InterestIncomeExpenseNet", -3), (CONTRACT, 40)])) == 40
    assert st.revenue_value(filing([("us-gaap_InterestIncomeExpenseNet", -3)])) is None
    assert st.revenue_value(filing([("abc_TotalRevenues", 70), (CONTRACT, 40)])) == 70


def test_different_kinds_of_revenue_give_no_label():
    only_interest = filing([("us-gaap_InterestAndDividendIncomeOperating", 150)])
    assert st.comparable_revenues(filing([("us-gaap_Revenues", 90)]), only_interest, only_interest) == [None] * 3
    assert st.comparable_revenues(filing([("us-gaap_SalesRevenueNet", 90)]), filing([(CONTRACT, 95)]), filing([(CONTRACT, 99)])) == [90, 95, 99]


def test_segment_rows_stay_out_of_the_statement_text():
    text = st.clean_statement_text(filing([("us-gaap_Revenues", 100), ("us-gaap_Revenues", 60, True)]).financials.income_statement())
    assert text == "us-gaap_Revenues was 100.0, as of 2025-06-30 (Q2)."


@pytest.mark.parametrize("heading, end", [
    ("ITEM 2 \u2013 MANAGEMENT\u2019S DISCUSSION AND ANALYSIS", "ITEM 3 \u2013 QUANTITATIVE"),
    ("Item 2. Management\u2019s Discussion and Analysis", "Item three"),
    ("MANAGEMENT\u2019S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION", "ITEM 3. QUANTITATIVE")])
def test_a_contents_row_is_never_taken_for_the_mda(heading, end):
    """In the first trial a bank's MD&A was the contents row with its page number, in every filing."""
    toc = "Item 2.   Management\u2019s Discussion and Analysis of Financial Condition      50\n  \nItem 3.  Quantitative      90\n"
    doc = f"{toc}\nPART I\n{heading}\n" + "We merged with a bank. " * 200 + f"\n{end} disclosures\n"
    got = st.extract_mda_text(NS(doc=NS(text=lambda: doc)))
    assert got.startswith(heading) and got.count("We merged") == 200


def test_mda_is_the_section_and_not_a_mention_of_it():
    title = "Management\u2019s Discussion and Analysis"
    doc = (f"Contents\nItem 2. {title}\nItem 3. Quantitative Disclosures\nSee Item 2. {title} for risks.\nPart I\n"
           f"Item 2. {title}\nOrders grew. " + "x " * 200 + f"\nItem 3. Quantitative Disclosures\nItem 1A. See Item 7. {title} of our 10-K.\nEnd")
    assert st.extract_mda_text(NS(doc=NS(text=lambda: doc))).startswith(f"Item 2. {title}\nOrders grew.")


def test_pronouns_are_whole_words_and_numbers_are_untouchable():
    lines = ["Gross profit rose with units; it was $5 million."]
    assert apply_replacements(lines, [(1, "it", "Acme"), (1, "$5", "$9"), (1, "we", "Acme")]) == 2
    assert lines == ["Gross profit rose with units; Acme was $5 million."]


@pytest.mark.parametrize("name,want", [("repurchase of common shares", "BUYBACK"), ("industrial segment", "OTHER_ACTION"),
                                       ("consolidated statements", "OTHER_ACTION"), ("clinical trials", "R_AND_D"),
                                       ("consolidation of two plants", "CAPACITY_REDUCTION"), ("purchase of Foo Inc", "ACQUISITION")])
def test_action_keywords_match_whole_words(name, want):
    assert classify_action("MADE", name) == want


def test_only_taxonomy_types_become_action_nodes():
    assert action_type("price increase", "RAISED", "x") == "PRICE_INCREASE"
    assert action_type("HIRED_PEOPLE", "ANNOUNCED", "share buyback") == "BUYBACK"
    assert action_type("OTHER_ACTION", "DID", "something") == "OTHER_ACTION"


def tr(name, value=None):
    return {"object": {"name": name}, "properties": {} if value is None else {"value": value}}


def test_support_test_rejects_what_the_chunk_never_says():
    chunk = "us-gaap_Revenues was 653615000.0, as of 2024-12-31 (FY).\nWe opened new branches and earned $1.2 billion."
    good = [tr("us-gaap_Revenues", "653615000.0"), tr("us-gaap_Revenues", "653.615 million"), tr("branch network"), tr("earnings", "1200000000")]
    bad = [tr("us-gaap_QuarterlyRevenue", "653615000.0"), tr("us-gaap_Revenues", "653"), tr("litigation"), tr("branch network", "12.5")]
    assert [tx.is_supported(t, chunk) for t in good + bad] == [True] * 4 + [False] * 4


def test_extraction_applies_and_counts_the_support_test(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tx, "resolve_pronouns", lambda text, *a, **k: text)
    monkeypatch.setattr(tx, "chunk_document_two_stage", lambda text, **k: [{"chunk_id": 1, "content": text}])
    monkeypatch.setattr(tx, "or_chat", lambda *a, **k: ("T|OPENED|new plant|Facility|x=1\nT|SETTLED|lawsuit|Case|x=1\n<END>", "stop"))
    got = tx.extract_triples([("f", "We opened a plant.")], "action", {"ticker": "AAA"}, "2025-01-01", cache_key="k")
    assert [t["object"]["name"] for t in got] == ["new plant"]
    assert tx.cache_get("k_support") == {"extracted": 2, "rejected": 1}


def test_standard_tags_are_never_merged():
    same = Registry("entity", embed=lambda names: [np.array([1.0, 0.0], dtype=np.float32) for _ in names],
                    decide=lambda kind, pairs: [(True, "A")] * len(pairs))
    m = same.resolve(["operating income", "us-gaap_OperatingIncomeLoss", "us-gaap_NetIncomeLoss"])   # nor through a common neighbour
    assert m["us-gaap_OperatingIncomeLoss"] != m["us-gaap_NetIncomeLoss"]
    assert m["operating income"] in (m["us-gaap_OperatingIncomeLoss"], m["us-gaap_NetIncomeLoss"])


def test_case_text_keeps_actions_and_tells_quarters_apart():
    q = [{"subject": {"name": "A"}, "predicate": "REPORTED", "object": {"name": "Rev"},
          "properties": {"value": 5, "period_end": f"2025-0{m}-30", "reference_year": 2025}} for m in (3, 6)]
    act = [{"subject": {"name": "A"}, "predicate": "OPENED", "object": {"name": "plant"}, "properties": {}}]
    text = tx.build_case_text(q * 500, act)
    assert "A OPENED plant" in text and len(text) <= cfg.MAX_CONTEXT_CHARS
    assert "2025-03-30" in text and "2025-06-30" in text


def test_own_ticker_alone_is_not_a_precedent():
    ev = ["TGT 110 YoY 5.0%", "AAA 90 outcome=yes"]
    ok = loop.decision_is_grounded
    assert not ok("TGT revenue 110 is accelerating", ev, ["TGT", "AAA"], "TGT")
    assert ok("TGT revenue 110; its earlier window resolved yes", ev, ["TGT", "AAA"], "TGT")
    assert not ok("TGT revenue 110; its earlier window resolved yes", ev, ["AAA"], "TGT")     # it has no such window
    assert ok("TGT revenue 110 like AAA", ev, ["TGT", "AAA"], "TGT")
    assert not ok("TGT revenue 110 is well on its way", ev, ["WAY"], "TGT")


def test_precedents_from_every_tool_result_can_be_cited(world):
    assert loop.tickers_with_outcome("AAA | - | 2024:5 | outcome=yes\nBBB | role=x\nZZZ | outcome=no") == {"AAA"}


def _rows(diffs_by_firm):
    rows = []
    for i, ds in enumerate(diffs_by_firm):
        for d in ds:
            rows.append({"ticker": f"F{i}", "cohort": "X" if i % 2 else "Y", "actual": "yes", "naive": "yes", "plaintext": "yes",
                         "analogical": "yes", "simple_graph": "no" if d > 0 else "yes", "sar_graph": "no" if d < 0 else "yes"})
    return rows


def test_firm_clustering_is_stricter_when_a_few_firms_carry_the_effect():
    d = paired_delta_ci(_rows([[1] * 4] * 3 + [[0] * 4] * 20), "simple_graph", "sar_graph")
    assert d["mcnemar_p"] < 0.001 and d["p_firm_clustered"] == 0.25       # 3 firms: 2 of 8 sign patterns are as extreme
    assert "NOT significant once clustered" in verdict(d)
    ev = evaluate(_rows([[1, 0], [0, 0], [1, 1], [0, -1]]))
    assert set(ev["sar_vs_untyped_by_cohort"]) == {"X", "Y"}


def test_clustered_p_holds_its_level_under_strong_dependence():
    rng, hits = random.Random(1), Counter()
    for i in range(200):
        firms = [[rng.choice((-1, 0, 0, 1))] * 4 for _ in range(40)]      # four identical targets per firm, no true effect
        flat = [x for f in firms for x in f]
        hits["firm"] += clustered(firms, draws=400, seed=i)[1] < 0.05
        hits["mcnemar"] += paired_delta_ci(_rows([[x] for x in flat]), "simple_graph", "sar_graph")["mcnemar_p"] < 0.05
    assert hits["firm"] <= 20 < 40 < hits["mcnemar"]


def test_openrouter_error_inside_a_200_is_retried(monkeypatch):
    replies = [{"error": {"message": "provider down", "code": 502}}, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}]
    monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm.requests, "post", lambda *a, **k: NS(status_code=200, raise_for_status=lambda: None, json=lambda: replies.pop(0)))
    assert llm.or_agent("s", "u", "c") == ("ok", "stop")


def test_agents_use_their_own_model(monkeypatch):
    seen = {}
    monkeypatch.setattr(llm, "chat_model", lambda model, *a, **k: seen.update(model=model, **k) or ("", "stop"))
    monkeypatch.setattr(cfg, "AGENT_MODEL", "big/model")
    monkeypatch.setattr(cfg, "AGENT_PROVIDER", None)
    llm.or_agent("s", "u", "c")
    assert seen["model"] == "big/model" and seen["provider"] is None


def test_an_interrupted_prediction_keeps_its_finished_rows(world, monkeypatch, tmp_path):
    import json
    import os
    monkeypatch.setattr(cfg, "MAX_PREDICT_WORKERS", 1)
    STATE.unified_graph = {"nodes": {}, "edges": []}
    STATE.current_cases.update({k: {"situation_date": world["t1"], "ticker": k} for k in ("AAA", "ZZZ")})

    def one(item, shuffle=None):
        if item[0] == "ZZZ":
            raise RuntimeError("boom")
        STATE.rows.append({"ticker": item[0], "target_id": item[0]})
        return item[0]
    monkeypatch.setattr(backtest, "predict_one_ticker", one)
    with pytest.raises(RuntimeError, match="boom"):
        backtest.predict()
    with open(os.path.join(cfg.run_dir(), "results_partial.json")) as f:
        assert "AAA" in {r["ticker"] for r in json.load(f)["rows"]}
