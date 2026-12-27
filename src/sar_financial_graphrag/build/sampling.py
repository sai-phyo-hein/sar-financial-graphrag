"""Ticker sampling (proposal, "Data and Sampling").

Confirmatory rule: sector-stratified cohorts of small-cap firms -- N_COHORTS sectors, FIRMS_PER_COHORT
firms drawn at random within each sector -- with TARGETS_PER_FIRM scored target quarters per firm
drawn at random among post-cutoff quarters, so target dates are scattered in calendar time.

Two files under ``data/``:

* ``sp600_universe.csv`` -- the S&P SmallCap 600 universe (ticker, GICS sector, ...). Which firms count
  as small-cap is decided by that list.
* ``study_firms.csv`` -- the firms the study actually runs on, drawn once from the universe by
  ``draw_study_firms`` (``sar-graphrag draw-study-firms``) and kept under version control so every run
  uses the same draw. Per sector: ``primary`` rows (draw_rank 1..FIRMS_PER_COHORT) and ``reserve`` rows
  after them, in random order. ``plan`` walks each sector in draw_rank order, so a primary firm whose
  filings can't supply TARGETS_PER_FIRM targets is replaced by the next reserve, and the replacement
  is logged in ``sampling.json``.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

from .. import config as cfg
from ..runtime import say, warn

STUDY_COLUMNS = ("ticker", "company", "sector", "sub_industry", "cik", "draw_rank", "status")


def _read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: empty file")
    return rows


def target_usable(chain):
    """Plan-time check that a target can be populated and scored: every context quarter has a
    readable income statement and MD&A, and the label's three revenue figures (T-8, T-4, T) can be
    measured comparably. Only WHETHER the label exists is checked -- the revenue values and the
    outcome are discarded here, so they never influence which firms or quarters are picked, and
    nothing of them is logged or reaches the agents. Returns (ok, reason)."""
    from ..sec.filings import read_report, reraise_if_unreachable
    from ..sec.statements import clean_statement_text, comparable_revenues, extract_mda_text, income_statement_df
    for (fy, q), f in zip(chain["context_labels"], chain["context_filings"]):
        tag = f"FY{fy} Q{q}"
        try:
            fobj = read_report(f)
            if not clean_statement_text(income_statement_df(fobj)).strip():
                return False, f"context {tag}: empty income statement"
        except Exception as e:
            reraise_if_unreachable(e)
            return False, f"context {tag}: no income statement ({type(e).__name__})"
        try:
            extract_mda_text(fobj)
        except Exception as e:
            reraise_if_unreachable(e)
            return False, f"context {tag}: no MD&A text ({type(e).__name__})"
    try:
        revs = comparable_revenues(read_report(chain["naive_baseline"]), read_report(chain["yoy_baseline"]), read_report(chain["target"]))
    except Exception as e:
        reraise_if_unreachable(e)
        return False, f"label: revenue unreadable ({type(e).__name__})"
    missing = [name for name, v in zip(("T-8", "T-4", "T"), revs) if v is None]
    del revs
    if missing:
        return False, f"label: no comparable revenue for {', '.join(missing)}"
    return True, ""


def plan_cohorts(cohorts, plan_fn, per_cohort=None, n_targets=None):
    """Plan firms sector by sector in their random order until ``per_cohort`` firms have the full
    ``n_targets`` targets. Returns (plans, cohort_of, report)."""
    per_cohort = cfg.FIRMS_PER_COHORT if per_cohort is None else per_cohort
    n_targets = cfg.TARGETS_PER_FIRM if n_targets is None else n_targets
    plans, cohort_of, report = [], {}, {"cohorts": {}, "replaced": [], "rejected_targets": {}}
    for sector, candidates in cohorts.items():
        kept = []
        for t in candidates:
            if len(kept) >= per_cohort:
                break
            p = plan_fn(t)
            n_got = len(p.get("targets") or [])
            if p.get("rejected_targets"):
                report.setdefault("rejected_targets", {})[t] = p["rejected_targets"]
            if p.get("error") or n_got < n_targets:
                reason = p.get("error") or f"only {n_got} of {n_targets} usable target quarters"
                report["replaced"].append({"ticker": t, "sector": sector, "reason": reason,
                                           "rejected_targets": p.get("rejected_targets") or []})
                continue
            kept.append(t)
            plans.append(p)
            cohort_of[t] = sector
        report["cohorts"][sector] = kept
        if len(kept) < per_cohort:
            warn(f"[sampling] cohort '{sector}': only {len(kept)} of {per_cohort} firms have {n_targets} usable targets")
    report["calendar_quarters"] = dict(sorted(Counter(
        f"{tg['target_filed'].year}-Q{(tg['target_filed'].month - 1) // 3 + 1}"
        for p in plans for tg in p["targets"]).items()))
    say(f"[sampling] {len(plans)} firm(s) in {len(cohorts)} cohort(s); {len(report['replaced'])} replaced; "
        f"targets by calendar quarter of result filing: {report['calendar_quarters']}")
    return plans, cohort_of, report


def draw_study_firms(universe_path, sectors, per_cohort=None, seed=None, exclude_removed=False):
    """Draw the study firm list from the universe CSV: every firm of each chosen sector, shuffled with
    ``seed``; the first ``per_cohort`` are ``primary``, the rest ``reserve``. Firms the universe marks
    as removed from the index are KEPT: leaving them out would use information from after the forecast
    dates (survivorship bias). A removed firm that lacks the full set of targets is replaced by a reserve
    at plan time like any other. ``exclude_removed`` drops them anyway (sensitivity check only)."""
    import random
    per_cohort = cfg.FIRMS_PER_COHORT if per_cohort is None else per_cohort
    rng = random.Random(cfg.RANDOM_SEED if seed is None else seed)
    rows = _read_rows(universe_path)
    by_sector, seen = defaultdict(list), set()
    for r in rows:
        t = (r.get("ticker") or r.get("symbol") or "").strip().upper()
        if not t or t in seen:
            continue
        if exclude_removed and (r.get("removed_from_index") or "").strip():
            continue
        seen.add(t)
        by_sector[(r.get("sector") or "").strip()].append({**r, "ticker": t})
    missing = [s for s in sectors if s not in by_sector]
    if missing:
        raise ValueError(f"sectors not in {universe_path}: {missing}")
    out = []
    for s in sectors:
        firms = sorted(by_sector[s], key=lambda r: r["ticker"])
        if len(firms) < per_cohort:
            raise ValueError(f"sector '{s}' has {len(firms)} firm(s); need {per_cohort}")
        rng.shuffle(firms)
        for i, r in enumerate(firms, 1):
            out.append({"ticker": r["ticker"], "company": r.get("company", ""), "sector": s,
                        "sub_industry": r.get("sub_industry", ""), "cik": r.get("cik", ""), "draw_rank": i,
                        "status": "primary" if i <= per_cohort else "reserve"})
    return out


def write_study_firms(path, rows):
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=STUDY_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n_primary = sum(r["status"] == "primary" for r in rows)
    say(f"[sampling] wrote {path}: {n_primary} primary + {len(rows) - n_primary} reserve firm(s) "
        f"in {len({r['sector'] for r in rows})} sector(s)")
    return path


def load_study_firms(path):
    """study_firms.csv -> {sector: [tickers in draw_rank order]} (primary first, then reserves),
    sectors in file order. These are the candidates ``plan_cohorts`` walks."""
    rows = _read_rows(path)
    need = {"ticker", "sector", "draw_rank"}
    if not need <= set(rows[0]):
        raise ValueError(f"{path}: needs columns {sorted(need)} (found {list(rows[0])})")
    order = list(dict.fromkeys(r["sector"].strip() for r in rows))
    out = {s: [] for s in order}
    for r in sorted(rows, key=lambda r: int(r["draw_rank"])):
        t = r["ticker"].strip().upper()
        if t and t not in out[r["sector"].strip()]:
            out[r["sector"].strip()].append(t)
    return out


def load_study_ciks(path):
    """{ticker: CIK} for the rows that have one."""
    return {r["ticker"].strip().upper(): r["cik"].strip() for r in _read_rows(path) if (r.get("cik") or "").strip()}
