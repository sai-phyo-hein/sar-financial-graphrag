import random
from datetime import date, timedelta

import pytest

from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.build.sampling import draw_study_firms, load_study_firms, plan_cohorts, write_study_firms
from sar_financial_graphrag.measure.evaluation import evaluate, independence_note, majority_baseline
from sar_financial_graphrag.sec import filings as F


def _universe_csv(tmp_path):
    p = tmp_path / "u.csv"
    lines = ["ticker,sector,company,removed_from_index"]
    for sec in ("Banks", "Utilities", "Tiny"):
        for i in range(20 if sec != "Tiny" else 3):
            lines.append(f"{sec[:2].upper()}{i},{sec},{sec} co {i},{'October 6, 2026' if i == 0 else ''}")
    p.write_text("\n".join(lines) + "\n")
    return str(p)


def test_draw_study_firms_primary_then_reserves(tmp_path):
    u = _universe_csv(tmp_path)
    rows = draw_study_firms(u, ["Banks", "Utilities"], per_cohort=15, seed=1)
    assert [r["sector"] for r in rows] == ["Banks"] * 20 + ["Utilities"] * 20     # firms that left later are kept
    assert "BA0" in {r["ticker"] for r in rows}
    banks = [r for r in rows if r["sector"] == "Banks"]
    assert [r["draw_rank"] for r in banks] == list(range(1, 21))
    assert [r["status"] for r in banks] == ["primary"] * 15 + ["reserve"] * 5
    assert [r["ticker"] for r in draw_study_firms(u, ["Banks"], per_cohort=15, seed=1)] == [r["ticker"] for r in banks]
    assert [r["ticker"] for r in draw_study_firms(u, ["Banks"], per_cohort=15, seed=2)] != [r["ticker"] for r in banks]
    assert "BA0" not in {r["ticker"] for r in draw_study_firms(u, ["Banks"], per_cohort=15, seed=1, exclude_removed=True)}
    with pytest.raises(ValueError):
        draw_study_firms(u, ["Tiny"], per_cohort=15)
    with pytest.raises(ValueError):
        draw_study_firms(u, ["Nope"], per_cohort=15)
    out = write_study_firms(str(tmp_path / "s.csv"), rows)
    loaded = load_study_firms(out)
    assert list(loaded) == ["Banks", "Utilities"] and loaded["Banks"] == [r["ticker"] for r in banks]


def test_shipped_study_firms_match_the_universe():
    """data/study_firms.csv: 5 sectors x 15 primary firms, all from data/sp600_universe.csv, and
    reproducible from it with the default seed."""
    import csv
    with open(cfg.STUDY_FIRMS, newline="") as f:
        rows = list(csv.DictReader(f))
    primary = [r for r in rows if r["status"] == "primary"]
    assert len(primary) == cfg.N_COHORTS * cfg.FIRMS_PER_COHORT == 75
    assert sorted({r["sector"] for r in rows}) == sorted(cfg.STUDY_SECTORS)
    redraw = draw_study_firms(cfg.COHORT_UNIVERSE, cfg.STUDY_SECTORS, per_cohort=15, seed=cfg.RANDOM_SEED)
    assert [(r["ticker"], r["status"]) for r in redraw] == [(r["ticker"], r["status"]) for r in rows]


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
        def get_filings(self, form=None, amendments=True):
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
    assert (cfg.SAMPLING, cfg.TARGETS_PER_FIRM, cfg.N_HISTORICAL_WINDOWS, cfg.N_COHORTS, cfg.FIRMS_PER_COHORT) == ("study", 4, 4, 5, 15)


def test_pilot_sets_are_opt_in(monkeypatch):
    for k in ("SAMPLING", "PILOT_TICKERS", "TARGETS_PER_FIRM", "N_HISTORICAL_WINDOWS"):
        monkeypatch.setattr(cfg, k, getattr(cfg, k))
    monkeypatch.delenv("TARGETS_PER_FIRM", raising=False)
    monkeypatch.delenv("N_HISTORICAL_WINDOWS", raising=False)
    cfg.use_pilot("pilot3")
    assert (cfg.SAMPLING, cfg.PILOT_TICKERS, cfg.TARGETS_PER_FIRM) == ("pilot", ["PFS", "FHB", "BOH"], 1)
    cfg.use_pilot("abc, xyz")
    assert cfg.PILOT_TICKERS == ["ABC", "XYZ"]


def test_dependence_between_targets_is_flagged_and_majority_ignores_targets():
    rows = [{"ticker": t, "actual": a, "naive": "no", "plaintext": "yes", "analogical": "yes", "simple_graph": a, "sar_graph": a}
            for t, a in (("A", "yes"), ("A", "no"), ("B", "yes"))]
    ev = evaluate(rows)
    assert ev["n_firms"] == 2 and "firm-clustered interval" in ev["independence_note"]
    assert independence_note(rows[:1]) is None
    store = [{"ticker": "A", "situation_date": date(2024, 1, 1), "result": "no"},
             {"ticker": "A", "situation_date": date(2025, 1, 1), "result": "yes"},
             {"ticker": "B", "situation_date": date(2025, 1, 1), "result": "yes"}]
    assert majority_baseline(store, targets=[("A", "2025-01-01"), ("B", "2025-01-01")]) == ("no", 1.0)


def test_study_run_plans_the_study_firms_with_reserves(tmp_path, monkeypatch):
    """The default run reads the study list and walks each sector in draw order; a primary firm without
    enough targets is replaced by the sector's next reserve."""
    from sar_financial_graphrag.build import steps
    from sar_financial_graphrag.state import STATE
    p = tmp_path / "study.csv"
    p.write_text("ticker,sector,draw_rank,status\nB1,Banks,1,primary\nB2,Banks,2,reserve\nU1,Utilities,1,primary\n")
    for k, v in (("SAMPLING", "study"), ("STUDY_FIRMS", str(p)), ("FIRMS_PER_COHORT", 1), ("TARGETS_PER_FIRM", 4),
                 ("OUTPUT_DIR", str(tmp_path / "runs")), ("CACHE_DIR", str(tmp_path / "cache")), ("PILOT_TICKERS", [])):
        monkeypatch.setattr(cfg, k, v)

    def fake_plan(t):
        n = 2 if t == "B1" else 4
        return {"ticker": t, "targets": [{"target_filed": date(2025, 8 + i, 1), "target_label": (2025, i + 1), "rows": []}
                                         for i in range(n)]}

    monkeypatch.setattr(steps, "plan_ticker", fake_plan)
    monkeypatch.setattr(steps, "print_plan_table", lambda plans: None)
    STATE.reset()
    steps.plan()
    assert cfg.PILOT_TICKERS == ["B2", "U1"] and STATE.cohorts == {"B2": "Banks", "U1": "Utilities"}
    monkeypatch.setattr(cfg, "STUDY_FIRMS", str(tmp_path / "missing.csv"))
    with pytest.raises(FileNotFoundError, match="draw-study-firms"):
        steps.plan()


def test_target_draw_skips_unusable_quarters_and_logs_them(monkeypatch):
    monkeypatch.setattr(F, "company", lambda t: _fake_company())
    meta = {"fiscal_year_end": "1231"}
    lo, hi = date(2024, 6, 1), date(2026, 12, 31)
    every = F.get_target_chains("X", meta, 99, min_result_filing_date=lo, max_result_filing_date=hi)
    bad = {c["target_label"] for c in every[::2]}
    rejected = []
    picked = F.get_target_chains("X", meta, 3, rng=random.Random(3), min_result_filing_date=lo, max_result_filing_date=hi,
                                 usable=lambda c: (c["target_label"] not in bad, "label: no comparable revenue for T"),
                                 rejected=rejected)
    assert len(picked) == 3 and not {c["target_label"] for c in picked} & bad
    assert all(tuple(r["target_label"]) in bad and r["reason"].startswith("label:") for r in rejected)
    with pytest.raises(ValueError, match="no usable target"):
        F.get_target_chains("X", meta, 3, min_result_filing_date=lo, max_result_filing_date=hi, usable=lambda c: (False, "x"))


def test_target_usable_checks_existence_never_values(monkeypatch):
    from sar_financial_graphrag.build import sampling as S
    from sar_financial_graphrag.sec import statements as ST

    class Fil:
        def obj(self):
            return object()
    chain = {"context_labels": [(2025, 2), (2025, 1), (2024, 4), (2024, 3)], "context_filings": [Fil()] * 4,
             "naive_baseline": Fil(), "yoy_baseline": Fil(), "target": Fil()}
    monkeypatch.setattr(ST, "income_statement_df", lambda o: "df")
    monkeypatch.setattr(ST, "clean_statement_text", lambda df: "Revenues 100 2025-06-30")
    monkeypatch.setattr(ST, "extract_mda_text", lambda o: "mda")
    monkeypatch.setattr(ST, "comparable_revenues", lambda *o: [123.0, 456.0, 789.0])
    assert S.target_usable(chain) == (True, "")
    monkeypatch.setattr(ST, "comparable_revenues", lambda *o: [123.0, None, 789.0])
    ok, reason = S.target_usable(chain)
    assert not ok and reason == "label: no comparable revenue for T-4" and not any(ch.isdigit() for ch in reason.split("T-")[0])
    monkeypatch.setattr(ST, "clean_statement_text", lambda df: "  ")
    assert S.target_usable(chain) == (False, "context FY2025 Q2: empty income statement")

    def boom(o):
        raise KeyError("financials")
    monkeypatch.setattr(ST, "income_statement_df", boom)
    assert S.target_usable(chain) == (False, "context FY2025 Q2: no income statement (KeyError)")


def test_swaps_are_logged_with_their_reasons():
    def plan_fn(t):
        rej = [{"target_label": [2025, 3], "reason": "context FY2025 Q2: no income statement (KeyError)"}]
        if t == "B1":
            return {"ticker": t, "error": "ValueError: X: no usable target quarter (1 checked)", "rejected_targets": rej}
        return {"ticker": t, "targets": [{"target_filed": date(2025, 8 + i, 1)} for i in range(4)], "rejected_targets": rej}

    plans, _, rep = plan_cohorts({"Banks": ["B1", "B2"]}, plan_fn, per_cohort=1, n_targets=4)
    assert [p["ticker"] for p in plans] == ["B2"]
    assert rep["replaced"][0]["ticker"] == "B1" and rep["replaced"][0]["rejected_targets"][0]["reason"].startswith("context")
    assert set(rep["rejected_targets"]) == {"B1", "B2"}
