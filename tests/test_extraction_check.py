import pytest

from sar_financial_graphrag.cache import cache_set, case_key
from sar_financial_graphrag.measure import extraction_check as xc
from sar_financial_graphrag.measure.evaluation import accuracy_counts, evaluate, paired_delta_ci, verdict
from sar_financial_graphrag.runtime import StopRun


def _extracted(world):
    case = world["cases"][0]
    t = next(t for t in case["triples"] if t["properties"]["role"] == "action")
    t["properties"]["chunk_id"] = 7
    cache_set(case_key("AAA", "2024-05-01", "action_triples") + "_chunks",
              [{"chunk_id": 7, "content": "The filing says AAA expanded into a new region."}])
    return case


def test_triples_are_judged_against_the_filing_text(world, monkeypatch):
    case, seen = _extracted(world), []

    def judge(system, user, model, category="", max_tokens=0):
        seen.append(user)
        return "FACT|yes|LABEL|no" if category == "judge_correct" else "CAPTURED|1|OF|2"

    monkeypatch.setattr(xc, "or_judge", judge)
    rep = xc.verify_graph([case])
    a, b = (rep["per_judge"][m] for m in xc.cfg.JUDGE_MODELS)
    assert a["correctness"]["judged"] == b["correctness"]["judged"] == 1        # the statement fact is not judged
    assert (a["correctness"]["yes"], a["label"]["yes"], a["coverage"]["yes"], a["coverage"]["judged"]) == (1, 0, 1, 2)
    assert all("The filing says AAA expanded" in u for u in seen) and case["case_text"] not in seen[0]
    assert "chunk_id" not in seen[0] and "LABEL: action of type" in seen[0] and rep["agreement"]["label"]["both_no"] == 1


def test_an_empty_judge_answer_is_not_unsupported(world, monkeypatch):
    monkeypatch.setattr(xc, "or_judge", lambda *a, **k: "")
    rep = xc.verify_graph([_extracted(world)])
    c = rep["per_judge"][xc.cfg.JUDGE_MODELS[0]]
    assert (c["correctness"]["judged"], c["no_verdict"]) == (0, 1) and rep["agreement"]["correctness"]["n"] == 0
    xc.print_verification_report(rep)


def test_a_missing_source_text_stops_the_check(world):
    case = _extracted(world)
    next(t for t in case["triples"] if t["properties"].get("chunk_id"))["properties"]["chunk_id"] = 99
    with pytest.raises(StopRun, match="CACHE_DIR"):
        xc.verify_graph([case])


def test_the_trial_projects_the_price(world, monkeypatch):
    monkeypatch.setattr(xc, "or_judge", lambda *a, category="", **k: "FACT|yes|LABEL|yes" if category == "judge_correct" else "CAPTURED|1|OF|2")
    spent = iter(range(100))
    monkeypatch.setattr(xc.USAGE, "cost", lambda: next(spent) * 0.01)
    rep = xc.verify_graph([_extracted(world)], trial=1)
    assert rep["trial"] and rep["facts"] == 1 and rep["cost_of_full_check"] > 0


def test_agreement_and_kappa():
    a = xc.agreement([(True, True)] * 20 + [(True, False)] * 5 + [(False, True)] * 10 + [(False, False)] * 15)
    assert a["agree"] == 0.7 and abs(a["kappa"] - 0.4) < 1e-9                   # the textbook example
    assert xc.agreement([(True, True)] * 3)["kappa"] is None and xc.agreement([])["agree"] is None


def test_a_fact_shared_by_two_cases_is_judged_once(world, monkeypatch):
    case = _extracted(world)
    triples, chunks, _ = xc.sample_for_verification([case, {**case}])
    assert len(triples) == 1 and len(chunks) == 1


def test_a_verdict_is_paid_for_once(monkeypatch, tmp_path):
    from sar_financial_graphrag import llm
    monkeypatch.setattr(llm.cfg, "CACHE_DIR", str(tmp_path))
    sent = []
    monkeypatch.setattr(llm, "openrouter_post", lambda path, payload: sent.append(payload) or
                        {"choices": [{"message": {"content": "FACT|yes|LABEL|yes"}, "finish_reason": "stop"}], "usage": {}})
    for _ in range(2):
        assert llm.or_judge("s", "u", "m/one", category="t") == "FACT|yes|LABEL|yes"
    assert llm.or_judge("s", "u", "m/two", category="t") and [p["model"] for p in sent] == ["m/one", "m/two"]
    assert sent[0]["reasoning"] == {"effort": "low"}


def _rows(pairs):
    return [{"actual": "yes", "ticker": str(i), "simple_graph": a, "sar_graph": b, "sar_correct": None if b is None else b == "yes",
             "grounded": {"sar_graph": b is not None}, "errors": {"sar_graph": "x"} if b is None else {}}
            for i, (a, b) in enumerate(pairs)]


def test_hypothesis_needs_significance_not_just_a_higher_number():
    assert verdict(paired_delta_ci(_rows([("no", "yes")]), "simple_graph", "sar_graph")).startswith("not significant")
    assert verdict(paired_delta_ci(_rows([("no", "yes")] * 6), "simple_graph", "sar_graph")).startswith("supported")
    assert verdict(paired_delta_ci(_rows([("yes", "no")] * 6), "simple_graph", "sar_graph")).startswith("reversed")


def test_headline_accuracy_counts_abstentions_and_arms_report_grounding():
    rows = _rows([("yes", "yes"), ("yes", None)])
    assert accuracy_counts(rows, "sar_correct") == (1, 2)
    sar = evaluate(rows)["arms"]["sar"]
    assert sar["grounding_rate"] == 0.5 and sar["agent_errors"] == 1
