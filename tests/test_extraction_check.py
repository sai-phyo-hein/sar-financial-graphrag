from sar_financial_graphrag.cache import cache_set, case_key
from sar_financial_graphrag.measure import extraction_check as xc
from sar_financial_graphrag.measure.evaluation import accuracy_counts, evaluate, paired_delta_ci, verdict


def _extracted(world):
    case = world["cases"][0]
    t = next(t for t in case["triples"] if t["properties"]["role"] == "action")
    t["properties"]["chunk_id"] = 7
    cache_set(case_key("AAA", "2024-05-01", "action_triples") + "_chunks",
              [{"chunk_id": 7, "content": "The filing says AAA expanded into a new region."}])
    return case


def test_triples_are_judged_against_the_filing_text(world, monkeypatch):
    case, seen = _extracted(world), []

    def judge(system, user, category="", max_tokens=0):
        seen.append(user)
        return "SUPPORTED" if category == "judge_correct" else "CAPTURED|1|OF|2"

    monkeypatch.setattr(xc, "or_judge", judge)
    rep = xc.verify_graph([case])
    assert rep["correctness"]["judged"] == 1                       # the statement fact is not judged
    assert (rep["coverage"]["captured"], rep["coverage"]["of_total"]) == (1, 2)
    assert all("The filing says AAA expanded" in u for u in seen) and case["case_text"] not in seen[0]


def test_an_empty_judge_answer_is_not_unsupported(world, monkeypatch):
    monkeypatch.setattr(xc, "or_judge", lambda *a, **k: "")
    c = xc.verify_graph([_extracted(world)])["correctness"]
    assert (c["judged"], c["no_verdict"]) == (0, 1)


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
