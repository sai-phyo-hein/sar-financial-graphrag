import random
from datetime import date, timedelta

import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.build.sampling import draw_cohorts, fill_sectors, load_universe, plan_cohorts
from sar_financial_graphrag.measure.evaluation import evaluate, independence_note, majority_baseline
from sar_financial_graphrag.sec import filings as F


def test_load_universe_and_fill_sectors(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("Symbol,Sector\nabc,Tech\nABC,Tech\nxyz,\n")
    u = load_universe(str(p))
    assert u == [("ABC", "Tech"), ("XYZ", None)]
    assert fill_sectors(u, lookup=lambda t: "Retail") == [("ABC", "Tech"), ("XYZ", "Retail")]


def _universe():
    return [(f"{s[:2].upper()}{i}", s) for s in ("Banks", "Utilities", "Retail", "Tech", "Chemicals", "Tiny")
            for i in range(20 if s != "Tiny" else 3)]


def test_draw_cohorts_is_random_within_sector_and_skips_small_sectors():
    c = draw_cohorts(_universe(), n_cohorts=5, per_cohort=15, rng=random.Random(1))
    assert len(c) == 5 and "Tiny" not in c
    assert all(len(ts) == 20 for ts in c.values())
    c2 = draw_cohorts(_universe(), n_cohorts=5, per_cohort=15, rng=random.Random(2))
    assert c["Banks"] != c2["Banks"]                                   # order is a random draw
    with pytest.raises(ValueError):
        draw_cohorts(_universe(), n_cohorts=6, per_cohort=15, rng=random.Random(1))
    fixed = draw_cohorts(_universe(), sectors=["Tiny", "Banks"], per_cohort=15, rng=random.Random(1))
    assert list(fixed) == ["Tiny", "Banks"]


def test_plan_cohorts_replaces_firms_without_enough_targets():
    cohorts = {"Banks": ["B1", "B2", "B3", "B4"]}

    def plan_fn(t):
        if t == "B1":
            return {"ticker": t, "error": "no filings"}
        n = 3 if t == "B2" else 4
        return {"ticker": t, "targets": [{"target_filed": date(2025, 8 + i, 1)} for i in range(n)]}

    plans, cohort_of, rep = plan_cohorts(cohorts, plan_fn, per_cohort=2, n_targets=4)
    assert [p["ticker"] for p in plans] == ["B3", "B4"] and cohort_of == {"B3": "Banks", "B4": "Banks"}
    assert [r["ticker"] for r in rep["replaced"]] == ["B1", "B2"]
    assert sum(rep["calendar_quarters"].values()) == 8


class _Filing:
    def __init__(self, por, filed, form):
        self.period_of_report, self.filing_date, self.form, self.accession_no = por, filed, form, f"{por}"


def _fake_company(n_quarters=24, start=date(2021, 3, 31)):
    fs = []
    for i in range(n_quarters):
        y, q = start.year + (start.month // 3 - 1 + i) // 4, (start.month // 3 - 1 + i) % 4 + 1
        por = date(y, q * 3, 28)
        fs.append(_Filing(por, por + timedelta(days=40), "10-K" if q == 4 else "10-Q"))

    class C:
        def get_filings(self, form=None):
            class L:
                def latest(self, n):
                    return fs[-n:]
            return L()
    return C()


def test_target_chains_are_distinct_complete_and_in_window(monkeypatch):
    monkeypatch.setattr(F, "company", lambda t: _fake_company())
    meta = {"fiscal_year_end": "1231"}
    lo, hi = date(2024, 6, 1), date(2026, 12, 31)
    chains = F.get_target_chains("X", meta, 4, rng=random.Random(3), min_result_filing_date=lo, max_result_filing_date=hi)
    labels = [c["target_label"] for c in chains]
    assert len(set(labels)) == 4 and labels == sorted(labels)
    assert all(lo <= c["target"].filing_date <= hi for c in chains)
    assert all(len(c["context_filings"]) == 4 and c["naive_baseline"] for c in chains)
    other = F.get_target_chains("X", meta, 4, rng=random.Random(4), min_result_filing_date=lo, max_result_filing_date=hi)
    assert [c["target_label"] for c in other] != labels             # random draw, not the first four
    one = F.get_quarterly_filing_chain("X", meta, rng=random.Random(3), min_result_filing_date=lo)
    assert one["target_label"] in {c["target_label"] for c in F.get_target_chains("X", meta, 99, min_result_filing_date=lo,
                                                                                    max_result_filing_date=date.today())}


def test_confirmatory_preset(monkeypatch):
    for k in ("SAMPLING", "TARGETS_PER_FIRM", "N_HISTORICAL_WINDOWS", "N_COHORTS", "FIRMS_PER_COHORT"):
        monkeypatch.setattr(cfg, k, getattr(cfg, k))
    cfg.apply_confirmatory()
    assert (cfg.SAMPLING, cfg.TARGETS_PER_FIRM, cfg.N_HISTORICAL_WINDOWS, cfg.N_COHORTS, cfg.FIRMS_PER_COHORT) == ("cohorts", 4, 4, 5, 15)


def test_unclustered_statistics_are_flagged_and_majority_ignores_targets():
    rows = [{"ticker": t, "actual": a, "naive": "no", "plaintext": "yes", "analogical": "yes", "simple_graph": a, "sar_graph": a}
            for t, a in (("A", "yes"), ("A", "no"), ("B", "yes"))]
    ev = evaluate(rows)
    assert ev["n_firms"] == 2 and "NOT clustered by firm" in ev["independence_note"]
    assert independence_note(rows[:1]) is None
    store = [{"ticker": "A", "situation_date": date(2024, 1, 1), "result": "no"},
             {"ticker": "A", "situation_date": date(2025, 1, 1), "result": "yes"},
             {"ticker": "B", "situation_date": date(2025, 1, 1), "result": "yes"}]
    assert majority_baseline(store, targets=[("A", "2025-01-01"), ("B", "2025-01-01")]) == ("no", 1.0)
