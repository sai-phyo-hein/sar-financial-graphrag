"""The grounding check must hold every arm to the same standard: a correct percentage computed from shown
figures counts, whether or not the tool printed it."""
import pytest

from sar_financial_graphrag.agents.loop import decision_is_grounded, unsupported_figures, yoy_in_text
from sar_financial_graphrag.measure.evaluation import evaluate, print_evaluation

REV = "us-gaap_Revenues"
OWN = (f"--- [TGT filed 2025-08-01 chunk 1 sim=0.80]\n{REV} was 110000000.0, as of 2025-06-30 (Q2).\n"
       f"{REV} was 100000000.0, as of 2024-06-30 (Q2).\n{REV} was 330000000.0, as of 2025-06-30 (YTD).")
CASES = (f"2 cases\n--- AAA | OUTCOME = yes\n    {REV} was 54000000.0, as of 2024-03-31 (Q1). {REV} was 50000000.0, as of 2023-03-31 (Q1).\n"
         f"--- BBB | OUTCOME = no\n    {REV} was 90000000.0, as of 2024-06-30 (Q2).")
EVIDENCE = [OWN, CASES]


@pytest.mark.parametrize("reason", [
    "TGT revenue up 10% like AAA, up 8.0%, which resolved yes",
    "TGT revenue 110000000 vs 100000000 (+10.0%), AAA resolved yes",
    "TGT revenue 110.0 million, BBB 90 million, 22.2% apart, BBB resolved no"])
def test_correct_arithmetic_on_shown_figures_is_grounded(reason):
    assert unsupported_figures(reason, EVIDENCE) == []
    assert decision_is_grounded(reason, EVIDENCE, ["AAA", "BBB"], "TGT")


@pytest.mark.parametrize("reason, bad", [
    ("TGT revenue up 12% like AAA", ["12"]),                                  # wrong arithmetic
    ("TGT revenue 110000000 vs 100000000 (+14%), AAA yes", ["14"]),
    ("TGT revenue 111000000 vs 100000000 (+11%), AAA yes", ["11", "111000000"]),   # right arithmetic on a made-up figure
    ("TGT margin 10 like AAA", ["10"])])                                       # not a percentage
def test_wrong_or_invented_figures_are_still_rejected(reason, bad):
    assert unsupported_figures(reason, EVIDENCE) == bad


def test_changes_never_mix_companies_or_period_lengths():
    assert sorted(round(x, 6) for x in yoy_in_text(EVIDENCE)) == [8.0, 10.0]


def test_the_report_says_why_an_arm_gave_no_answer(capsys):
    row = {"ticker": "A", "actual": "yes", "naive": "no", "plaintext": None, "analogical": None, "simple_graph": None, "sar_graph": "yes",
           "grounded": {"plaintext": False, "analogical": None, "simple_graph": None}, "errors": {"simple_graph": "x"}}
    ev = evaluate([row])
    assert ev["no_answer_because"]["plaintext"] == {"rejected by the grounding check": 1}
    assert ev["no_answer_because"]["analogical"] == {"abstained itself": 1} and ev["no_answer_because"]["untyped"] == {"error": 1}
    print_evaluation(ev, "no")
    assert "plaintext: rejected by the grounding check 1" in capsys.readouterr().out
