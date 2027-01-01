"""Every arm is told what it has to beat, on the line the label is computed from (second setup)."""
import json
from datetime import date

import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.agents.analogical import retrieve_analogues
from sar_financial_graphrag.agents.cards import case_card, is_revenue_like
from sar_financial_graphrag.agents.case_tools import _metric_asked, tool_compare
from sar_financial_graphrag.agents.loop import AGENT_CONFIGS, run_agent, unsupported_figures
from sar_financial_graphrag.agents.question import question_line, revenue_question, trend_rule
from sar_financial_graphrag.build.steps import build_profiles
from sar_financial_graphrag.measure.backtest import keep_earlier_results
from sar_financial_graphrag.sec.statements import drift_adjusted_sign
from sar_financial_graphrag.state import STATE

from .test_agent_loop import ScriptedChat, _setup

REV = "us-gaap_Revenues"


def fact(name, value, prior, end, span="quarterly", role="situation"):
    p = {"value": value, "prior_value": prior, "period_end": end, "reference_year": int(end[:4]), "role": role, "source": "statement",
         "period_type": span, "file_date": "2025-08-01", "known_at": "2025-08-01"}
    if prior:
        p["yoy_pct"] = round(100 * (value - prior) / abs(prior), 2)
    return {"subject": {"name": "TGT", "label": "Ticker"}, "predicate": "REPORTED", "object": {"name": name, "label": "Metric"}, "properties": p}


Q3_TARGET = [fact(REV, 110e6, 100e6, "2024-09-30"), fact(REV, 460e6, 400e6, "2024-12-31", "annual"),
             fact(REV, 130e6, 105e6, "2025-03-31"), fact(REV, 126e6, 120e6, "2025-06-30")]


def test_bar_is_the_change_the_label_subtracts():
    q = revenue_question(Q3_TARGET, annual=False)
    assert q["bar"]["value"] == 110e6 and q["bar"]["prior"] == 100e6 and list(q["since"]) == [date(2025, 3, 31), date(2025, 6, 30)]
    line = question_line(q)
    assert "change to beat +10.00M (+10.0%) = quarter ended 2024-09, 110.00M against 100.00M" in line and "+6.00M (+5.0%)" in line
    assert trend_rule(q) == "no"            # 5% is slower than 10%, although 5% growth alone looks good
    assert drift_adjusted_sign(100e6, 110e6, 121e6) == ("yes" if 121e6 - 110e6 > q["bar"]["delta"] else "no")


def test_result_facts_never_reach_the_question():
    leaked = fact(REV, 999e6, 110e6, "2025-09-30", role="result")
    assert revenue_question([*Q3_TARGET, leaked], False) == revenue_question(Q3_TARGET, False)


def test_a_full_year_target_is_compared_with_full_years():
    facts = [fact(REV, 460e6, 400e6, "2024-12-31", "annual"), fact(REV, 130e6, 105e6, "2025-03-31"), fact(REV, 126e6, 120e6, "2025-06-30"),
             fact(REV, 125e6, 110e6, "2025-09-30")]
    q = revenue_question(facts, annual=True)
    assert q["bar"]["delta"] == 60e6 and "fiscal year ended 2024-12" in question_line(q) and len(q["since"]) == 3


def test_last_quarter_is_the_year_less_three_quarters():
    facts = [fact(REV, 100.0, 90.0, "2024-03-31"), fact(REV, 110.0, 100.0, "2024-06-30"), fact(REV, 120.0, 110.0, "2024-09-30"),
             fact(REV, 460.0, 400.0, "2024-12-31", "annual")]
    q = revenue_question(facts, annual=False)
    assert q["base_end"] == date(2024, 3, 31)
    last = q["since"][date(2024, 12, 31)]
    assert (last["value"], last["prior"]) == (130.0, 100.0)
    assert date(2024, 12, 31) not in revenue_question(facts[:1] + facts[2:], False)["since"]      # a quarter is missing


def test_the_line_is_revenue_and_a_banks_line_is_named():
    cost = fact("us-gaap_CostOfRevenue", 50e6, 40e6, "2024-09-30")
    assert revenue_question([cost, *Q3_TARGET], False)["concept"] == REV
    bank = [fact("us-gaap_NoninterestIncome", 9e6, 8e6, "2024-09-30"), fact("us-gaap_InterestIncomeExpenseNet", 90e6, 80e6, "2024-09-30"),
            fact("us-gaap_RevenueFromContractWithCustomer", 5e6, 4e6, "2024-09-30"), fact("us-gaap_Assets", 9e9, None, "2025-06-30")]
    q = revenue_question(bank, False)
    assert q["concept"] == "us-gaap_InterestIncomeExpenseNet" and "net interest income, the revenue measure" in question_line(q)
    assert not is_revenue_like("us-gaap_AvailableForSaleSecurities") and not is_revenue_like("us-gaap_CostOfRevenue")
    card = case_card([cost, fact("a_FeeRevenue", 1.0, 1.0, "2025-06-30"), *Q3_TARGET], True, "H", question=revenue_question(Q3_TARGET, False))
    assert REV in card.splitlines()[1]


def test_the_figures_the_label_used_win():
    other = fact("us-gaap_RevenueFromContractWithCustomer", 80e6, 70e6, "2024-09-30")
    q = revenue_question([*Q3_TARGET, other], False, prev=69e6, base=80e6)
    assert q["concept"].endswith("Customer") and q["bar"]["delta"] == 11e6


@pytest.fixture
def scored(world):
    STATE.current_cases[f"TGT@{world['t1']}"]["sit_tr"] = Q3_TARGET
    world["cases"][-1]["triples"] = [*Q3_TARGET, world["cases"][-1]["triples"][1]]
    world["cases"][0]["triples"] = [fact(REV, 60e6, 50e6, "2023-06-30"), fact(REV, 70e6, 60e6, "2024-03-31"), *world["cases"][0]["triples"][1:]]
    build_profiles()
    return world


def test_every_arm_gets_the_same_question(scored, monkeypatch):
    monkeypatch.setattr("sar_financial_graphrag.agents.explore_ladybug.or_embed", lambda t, category="": [[1.0] * 16 for _ in t], raising=False)
    view, asked = _setup(scored), {}
    STATE.case_store[0]["sector"] = "Chemicals"
    monkeypatch.setattr("sar_financial_graphrag.agents.loop.execute_tool", lambda name, *a, **k: f"{name}: AAA OUTCOME = yes")
    for arm in AGENT_CONFIGS:
        chat = ScriptedChat("DECIDE|abstain|x")
        run_agent(arm, view, "TGT", scored["t1"], "test", chat=chat)
        system = chat.prompts[0][0]
        asked[arm] = system[system.index("QUESTION:"):system.index("You stand at")]
    assert len(set(asked.values())) == 1 and "change to beat +10.00M (+10.0%)" in asked["plaintext"]
    assert "the target quarter (ending about 2025-09, not reported yet)" in asked["plaintext"]
    assert "the outcome is about the quarter ending about 2025-09" in asked["plaintext"]


def test_q4_targets_are_asked_about_the_full_year():
    from sar_financial_graphrag.agents.prompts import agent_system_prompt
    for kind in ("plaintext", "analogical", "simple", "sar"):
        text = agent_system_prompt(kind, "TGT", "REVENUE", annual=True)
        assert "target quarter" not in text and text.count("target fiscal year") == 2 and "{" not in text


def test_the_period_to_forecast_is_named_without_its_result():
    from sar_financial_graphrag.agents.loop import future_dates
    from sar_financial_graphrag.agents.question import outcome_period
    q = revenue_question(Q3_TARGET, annual=False)
    assert outcome_period(q) == "quarter ending about 2025-09" and outcome_period(None) is None
    assert future_dates(question_line(q), date(2025, 8, 1)) == []                 # a calendar month, no dated fact
    year = [fact(REV, 460e6, 400e6, "2024-12-31", "annual"), fact(REV, 125e6, 110e6, "2025-09-30")]
    assert outcome_period(revenue_question(year, annual=True)) == "fiscal year ending about 2025-12"


def test_a_trial_counts_misread_questions():
    from sar_financial_graphrag.measure.backtest import bar_taken_for_the_answer
    row = {"a": "no", "b": "no", "c": None, "notes": {"a": ["x", "DECISION: no -- -73.61 M, exactly matching the change-to-beat and therefore not larger"],
                                                       "b": ["DECISION: no -- the latest change is below the change to beat"], "c": ["exactly the change"]}}
    assert bar_taken_for_the_answer([row], ("a", "b", "c")) == 1


def test_compare_understands_made_up_names(scored):
    _setup(scored)
    for asked in ("us-gaap_Revenues_YoY_change", "Revenues", "Revenues [Q, 10-Q]", "Revenues YoY growth"):
        out = tool_compare(asked, "TGT", scored["t1"], True)
        assert "change to beat +10.00M" in out and "(metric not reported)" not in out, asked
    assert _metric_asked("us-gaap_Assets [Metric]") == "us-gaap_Assets" and _metric_asked("InterestRate") == "InterestRate"
    assert tool_compare(" ", "TGT", scored["t1"], True).startswith("ERROR")


def test_equal_profiles_are_ordered_by_text_similarity(scored):
    import numpy as np
    cases = STATE.case_store
    for c in cases:
        c["profile"] = cases[0]["profile"]
    target = np.asarray(cases[-1]["embedding"])
    cases[1]["embedding"], cases[0]["embedding"] = target, -target
    assert [c["ticker"] for _, c in retrieve_analogues("TGT", scored["t1"])] == ["BBB", "AAA"]


def test_amounts_from_tables_in_millions_are_accepted():
    table = ["(In millions) Product sales, net $ 317.4 $ 273.0"]
    assert unsupported_figures("sales rose from $273.0M to $317.4 million", table) == []
    assert unsupported_figures("sales rose from $273.0M to $317.4M", ["sales, net 317.4 273.0"]) == []
    assert unsupported_figures("sales were $281.0M", table) == ["281.0"]
    assert unsupported_figures("sales were $5M", ["note 5"]) == ["5"]                     # one digit without a unit proves nothing
    assert unsupported_figures("sales of $273.0M", ["(in thousands) sales 273,041"]) == []
    assert unsupported_figures("fell 32% in 9M 2025", ["fell 32%"]) == [] and unsupported_figures("sold 9M units", ["fell 32%"]) == ["9"]


def test_an_earlier_result_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "OUTPUT_DIR", str(tmp_path))
    first = tmp_path / cfg.RUN_ID / "results.json"
    first.parent.mkdir(parents=True, exist_ok=True)
    first.write_text(json.dumps({"first": 1}))
    keep_earlier_results()
    kept = list(first.parent.glob("results_*.json"))
    assert not first.exists() and len(kept) == 1 and json.loads(kept[0].read_text()) == {"first": 1}


def test_five_long_precedent_cards_fit_in_every_graph_arm():
    facts = [fact(f"us-gaap_{'LongConceptName' * 6}{i}", 1e6 + i, 9e5, d, span) for i in range(12)
             for d, span in (("2024-09-30", "quarterly"), ("2024-12-31", "annual"), ("2025-06-30", "quarterly"))]
    q = revenue_question([*Q3_TARGET, *facts], False)
    results = [fact(f"us-gaap_{'LongResultName' * 6}{i}", 1.0, 2.0, "2025-09-30", role="result") for i in range(6)]
    card = case_card([*Q3_TARGET, *facts, *results], False, "h" * 400, outcome="yes", max_metrics=8, max_actions=4, question=q)
    assert 5 * len(card) < cfg.AGENT_RESULT_MAX_CHARS


def test_situation_types_come_from_the_statements_before_t():
    from sar_financial_graphrag.graph.situation import situation_types
    facts = [*Q3_TARGET, fact("us-gaap_NetIncomeLoss", -5.0, 2.0, "2025-06-30")]
    for end, assets, equity, cash in (("2024-09-30", 100.0, 60.0, 9.0), ("2025-06-30", 100.0, 40.0, 12.0)):
        facts += [fact("us-gaap_Assets", assets, None, end), fact("us-gaap_StockholdersEquity", equity, None, end),
                  fact("us-gaap_CashAndCashEquivalentsAtCarryingValue", cash, None, end)]
    case = {"triples": facts, "result_form": "10-Q"}
    want = {"GROWTH": "BELOW_BAR", "REVENUE": "GROWING", "PROFIT": "LOSS", "EARNINGS": "FALLING", "CASH": "BUILDING", "LEVERAGE": "RISING"}
    assert situation_types(case) == want
    later = fact("us-gaap_NetIncomeLoss", 50.0, 2.0, "2025-09-30", role="result")
    assert situation_types({**case, "triples": [*facts, later]}) == want
    assert situation_types({"triples": [], "result_form": "10-Q"}) == {}
