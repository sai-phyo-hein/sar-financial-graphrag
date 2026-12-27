from sar_financial_graphrag.measure.evaluation import evaluate, majority_baseline, mcnemar_exact, wilson


def test_wilson_and_mcnemar():
    p, lo, hi = wilson(8, 10)
    assert p == 0.8 and 0.4 < lo < 0.8 < hi < 1.0
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-12


def test_abstention_counts_as_wrong():
    rows = [{"actual": "yes", "naive": "yes", "plaintext": None, "simple_graph": "yes", "sar_graph": "yes"},
            {"actual": "no", "naive": "yes", "plaintext": "no", "simple_graph": "yes", "sar_graph": "no"}]
    ev = evaluate(rows)
    assert ev["arms"]["plaintext"]["accuracy"] == 0.5 and ev["arms"]["plaintext"]["abstained"] == 1
    assert ev["arms"]["sar"]["accuracy"] == 1.0
    assert ev["ladder"]["sar_vs_untyped (HYPOTHESIS H)"]["delta"] == 0.5


def test_majority_from_history_only():
    assert majority_baseline([{"result": "no"}, {"result": "no"}, {"result": "yes"}]) == ("no", 2 / 3)
