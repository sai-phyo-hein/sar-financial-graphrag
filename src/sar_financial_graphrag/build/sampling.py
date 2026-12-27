"""Ticker sampling (proposal, "Data and Sampling").

Confirmatory rule: sector-stratified cohorts of small-cap firms -- N_COHORTS sectors, FIRMS_PER_COHORT
firms drawn at random within each sector -- with TARGETS_PER_FIRM scored target quarters per firm
drawn at random among post-cutoff quarters, so target dates are scattered in calendar time. A firm
whose filings can't supply the full number of targets is replaced by the next random draw from its
sector, and the replacement is logged.

The universe is a CSV the user provides (``COHORT_UNIVERSE``): a ``ticker`` column and, ideally, a
``sector`` column. Without one the sector is EDGAR's industry (SIC) description, which costs one
metadata call per candidate. Which firms count as small-cap is decided by that list.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

from .. import config as cfg
from ..runtime import say, warn
from ..utils import rng as _default_rng


def load_universe(path):
    """CSV -> [(ticker, sector or None)], tickers upper-cased, duplicates dropped."""
    out, seen = [], set()
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: empty universe")
    cols = {c.lower().strip(): c for c in rows[0]}
    tcol = cols.get("ticker") or cols.get("symbol")
    if tcol is None:
        raise ValueError(f"{path}: needs a 'ticker' column (found {list(rows[0])})")
    scol = cols.get("sector") or cols.get("industry")
    for r in rows:
        t = (r.get(tcol) or "").strip().upper()
        if t and t not in seen:
            seen.add(t)
            out.append((t, (r.get(scol) or "").strip() or None if scol else None))
    return out


def fill_sectors(universe, lookup=None):
    """Sectors missing from the CSV come from EDGAR's industry description."""
    if all(s for _, s in universe):
        return universe
    if lookup is None:
        from ..sec.filings import get_company_metadata

        def lookup(t):
            return get_company_metadata(t).get("industry")
    out = []
    for t, s in universe:
        if not s:
            try:
                s = lookup(t)
            except Exception as e:
                warn(f"[sampling] {t}: no sector ({e}) -- left out of the draw")
        if s:
            out.append((t, s))
    return out


def draw_cohorts(universe, n_cohorts=None, per_cohort=None, sectors=None, rng=None):
    """{sector: [candidate tickers in random order]} for the chosen sectors. Sectors are the fixed
    list ``sectors`` if given, else drawn at random among sectors with at least ``per_cohort`` firms.
    The whole shuffled list is returned so failed firms can be replaced by the next draw."""
    n_cohorts = cfg.N_COHORTS if n_cohorts is None else n_cohorts
    per_cohort = cfg.FIRMS_PER_COHORT if per_cohort is None else per_cohort
    rng = rng or _default_rng()
    by_sector = defaultdict(list)
    for t, s in universe:
        by_sector[s].append(t)
    if sectors:
        missing = [s for s in sectors if s not in by_sector]
        if missing:
            raise ValueError(f"COHORT_SECTORS not in the universe: {missing}")
        chosen = list(sectors)
    else:
        eligible = sorted(s for s, ts in by_sector.items() if len(ts) >= per_cohort)
        if len(eligible) < n_cohorts:
            raise ValueError(f"only {len(eligible)} sector(s) have >= {per_cohort} firms; need {n_cohorts}")
        chosen = sorted(rng.sample(eligible, n_cohorts))
    out = {}
    for s in chosen:
        ts = sorted(by_sector[s])
        rng.shuffle(ts)
        out[s] = ts
    return out


def plan_cohorts(cohorts, plan_fn, per_cohort=None, n_targets=None):
    """Plan firms sector by sector in their random order until ``per_cohort`` firms have the full
    ``n_targets`` targets. Returns (plans, cohort_of, report)."""
    per_cohort = cfg.FIRMS_PER_COHORT if per_cohort is None else per_cohort
    n_targets = cfg.TARGETS_PER_FIRM if n_targets is None else n_targets
    plans, cohort_of, report = [], {}, {"cohorts": {}, "replaced": []}
    for sector, candidates in cohorts.items():
        kept = []
        for t in candidates:
            if len(kept) >= per_cohort:
                break
            p = plan_fn(t)
            n_got = len(p.get("targets") or [])
            if p.get("error") or n_got < n_targets:
                report["replaced"].append({"ticker": t, "sector": sector,
                                           "reason": p.get("error") or f"only {n_got} of {n_targets} target quarters available"})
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
