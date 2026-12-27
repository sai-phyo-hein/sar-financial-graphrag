"""Statement text as edgartools really names it: duration columns carry (Q2) / (YTD) / (FY)."""
from datetime import date
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.extraction.triples import parse_compact_triples
from sar_financial_graphrag.graph.quant import pair_yoy, parse_statement_facts, parse_statement_spans, statement_triples
from sar_financial_graphrag.sec.filings import fiscal_quarter_of, fiscal_year_of
from sar_financial_graphrag.sec.statements import build_sar_texts, clean_statement_text, comparable_revenues, revenue_value
from sar_financial_graphrag.state import STATE
from sar_financial_graphrag.store import drop_cases_from_other_runs

REV = "us-gaap_Revenues"


def report(rows, columns, **extra):
    df = pd.DataFrame(rows, columns=["concept", *columns]).assign(**extra)
    return NS(financials=NS(income_statement=lambda: df, balance_sheet=lambda: df),
              doc=NS(text=lambda: "Item 2. Management's Discussion " + "word " * 3000))


def test_tagged_columns_are_parsed_and_paired():
    df = pd.DataFrame([[REV, 110.0, 100.0, 215.0, 190.0]],
                      columns=["concept", "2025-06-30 (Q2)", "2024-06-30 (Q2)", "2025-06-30 (YTD)", "2024-06-30 (YTD)"])
    pairs = pair_yoy(parse_statement_spans(clean_statement_text(df)))
    assert pairs[(REV, date(2025, 6, 30))] == (110.0, 100.0, pytest.approx(0.10))   # never the 6-month 215


def test_full_year_is_kept_apart_from_quarters():
    text = f"{REV} was 400.0, as of 2024-12-31 (FY).\n{REV} was 90.0, as of 2024-12-31 (Q4).\n{REV} was 85.0, as of 2023-12-31 (Q4)."
    spans = parse_statement_spans(text)
    pairs = pair_yoy(spans)
    assert pairs[(REV, date(2024, 12, 31))] == (400.0, None, None)                  # not 400 vs 85
    tr = statement_triples("X", pairs, date(2025, 5, 1), form="10-Q", spans={(c, d): s for c, _, d, s in spans})
    assert {t["properties"]["period_end"]: t["properties"]["period_type"] for t in tr} == {
        "2024-12-31": "annual", "2023-12-31": "quarterly"}
    assert parse_statement_facts("Assets was 5.0, as of 2024-12-31.") == [("Assets", 5.0, date(2024, 12, 31))]


def test_revenue_is_the_current_period_of_a_revenue_concept():
    cols = ["2025-06-30 (Q2)", "2024-06-30 (Q2)"]
    assert revenue_value(report([[REV, None, 100.0], ["us-gaap_NetIncomeLoss", 5.0, 4.0]], cols)) is None                # blank now: not last year's 100
    assert revenue_value(report([["us-gaap_CostOfRevenue", 60.0, 50.0]], cols)) is None
    assert revenue_value(report([[REV, 30.0, 20.0], [REV, 100.0, 90.0]], cols, dimension=[True, False])) == 100.0
    assert revenue_value(report([[REV, 50.0, 100.0]], ["2025-06-30 (YTD)", "2025-06-30 (Q2)"])) == 100.0


def test_label_revenues_share_a_concept_and_a_period_length():
    contract = "us-gaap_RevenueFromContractWithCustomerExcludingAssessedTax"
    old = report([[REV, 100.0]], ["2023-06-30 (Q2)"])
    mid = report([[contract, 70.0], [REV, 110.0]], ["2024-06-30 (Q2)"])
    new = report([[contract, 80.0], [REV, 125.0]], ["2025-06-30 (Q2)"])
    assert comparable_revenues(old, mid, new) == [100.0, 110.0, 125.0]
    assert comparable_revenues(old, mid, report([[REV, 400.0]], ["2024-12-31 (FY)"])) == [None, None, None]


def test_every_context_quarter_reaches_the_case_text():
    labels = [(2026, 1), (2025, 4), (2025, 3), (2025, 2)]
    rows = [[f"us-gaap_LineItemNumber{i}WithATypicalLength", 1e6 + i, 2e6 + i] for i in range(120)]
    rep = report([[REV, 1.0, 1.0], *rows], ["2025-06-30 (Q2)", "2024-06-30 (Q2)"])
    f = NS(obj=lambda: rep, filing_date="2026-05-01")
    sar = build_sar_texts({"context_labels": labels, "context_filings": [f] * 4, "naive_baseline": f,
                           "yoy_baseline": f, "target": f}, {})
    for fy, q in labels:
        assert f"=== FY{fy} Q{q} " in sar["situation_text"] and f"=== FY{fy} Q{q} MD&A" in sar["action_text"]
    assert len(sar["situation_text"]) <= 4 * cfg.MAX_CONTEXT_CHARS + 10


@pytest.mark.parametrize("fye, period, expected", [
    ("0228", date(2024, 2, 29), (2024, 4)), ("0228", date(2025, 2, 28), (2025, 4)), ("0229", date(2025, 2, 28), (2025, 4)),
    ("0731", date(2025, 5, 2), (2025, 3)), ("0731", date(2025, 8, 1), (2025, 4)), ("0731", date(2025, 10, 31), (2026, 1)),
    ("1231", date(2026, 1, 3), (2025, 4)), ("1231", date(2025, 3, 31), (2025, 1)), ("0630", date(2025, 9, 27), (2026, 1))])
def test_fiscal_labels_for_leap_days_and_52_53_week_years(fye, period, expected):
    assert (fiscal_year_of(period, fye), fiscal_quarter_of(period, fye)) == expected


def test_label_and_attributes_run_together_are_split():
    t, = parse_compact_triples("T|REACHED|Revenue|Metric;label=FINANCIAL_METRIC;value=5", "X", "situation", "2025-01-01", 1)
    assert t["object"]["label"] == "Metric" and t["properties"]["value"] == "5"


def test_cases_of_other_runs_leave_the_pool(world):
    keep = world["cases"][0]
    STATE.chunk_store.append({"ticker": keep["ticker"], "filing_date": keep["situation_date"], "text": "t"})
    assert drop_cases_from_other_runs() == 3
    assert STATE.case_store == [keep]
