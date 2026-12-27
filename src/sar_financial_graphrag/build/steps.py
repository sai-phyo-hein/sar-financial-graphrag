"""Building the system: plan -> populate -> build graph.

EDGAR filings -> SAR texts -> triples + chunks (the case store) -> case-centric graph, flat
projection and LadybugDB file. Two phases on purpose: every ticker's current + historical cases must
be in the store BEFORE any prediction, so cross-ticker retrieval has something to find.

``build_graph`` ends by saving everything the measurement side needs (``bundle.save_build``), so
``sar-graphrag measure`` can run later in a separate process without rebuilding.
"""
from __future__ import annotations

import concurrent.futures as futures
import os
import re
from collections import Counter

from .. import config as cfg
from ..cache import case_key
from ..checkpoint import checkpoint, write_json
from ..extraction.triples import build_case_text, extract_triples
from ..graph.case_graph import build_case_graph, project_flat
from ..graph.quant import augment_cases_with_statement_facts
from ..runtime import Stage, log_only, say, warn
from ..sec.filings import form_of, get_company_metadata, get_historical_windows, get_target_chains
from ..sec.statements import (
    build_sar_texts,
    clean_statement_text,
    comparable_revenues,
    drift_adjusted_sign,
    extract_mda_text,
    income_statement_df,
)
from ..state import STATE
from ..store import add_case, add_chunks_for_case, drop_cases_from_other_runs, load_case_store, save_case_store, target_key
from ..utils import as_date
from .bundle import save_build


# ---------- plan -------------------------------------------------------------------------------
def plan_ticker(ticker, n_targets=None):
    """Target quarters + required quarters as a coverage plan (EDGAR only, no LLM; with PLAN_CHECK_TARGETS
    each drawn target is also checked for readable statements and a computable label). Errors
    are captured, not raised, so one bad ticker doesn't stop the plan table."""
    n_targets = cfg.TARGETS_PER_FIRM if n_targets is None else n_targets
    rejected = []
    try:
        cmeta = get_company_metadata(ticker)
        fye = cmeta.get("fiscal_year_end") or "1231"
        targets = []
        usable = None
        if cfg.PLAN_CHECK_TARGETS:
            from .sampling import target_usable as usable
        for chain in get_target_chains(ticker, cmeta, n_targets, usable=usable, rejected=rejected):
            ty, tq = chain["target_label"]
            rows = [("[T] target (Result)", (ty, tq), as_date(chain["target"].filing_date))]
            for offset, ((fy, q), f) in enumerate(zip(chain["context_labels"], chain["context_filings"]), start=1):
                rows.append((f"context T-{offset} (S/A)" + ("  [S]" if offset == 4 else ""), (fy, q), as_date(f.filing_date)))
            rows.append(("[N] naive point (T-8)", chain["n_label"], as_date(chain["naive_baseline"].filing_date)))
            targets.append({"target_label": (ty, tq), "target_filed": as_date(chain["target"].filing_date),
                            "situation_date": as_date(chain["context_filings"][0].filing_date), "rows": rows, "chain": chain})
        return {"ticker": ticker, "targets": targets, "cmeta": cmeta, "fye": fye, "rejected_targets": rejected}
    except Exception as e:
        return {"ticker": ticker, "error": f"{type(e).__name__}: {e}", "rejected_targets": rejected}


def print_plan_table(plans):
    say("\n" + "=" * 78)
    say("PLANNED FILINGS (coverage check before processing)")
    say("=" * 78)
    for p in plans:
        if p.get("error"):
            say(f"\n  {p['ticker']:6s}  PLAN FAILED: {p['error']}")
            continue
        for tg in p["targets"]:
            ty, tq = tg["target_label"]
            cohort = STATE.cohorts.get(p["ticker"])
            say(f"\n  {p['ticker']:6s}  target = FY{ty} Q{tq}  (result filed {tg['target_filed']})"
                + (f"  cohort={cohort}" if cohort else ""))
            say(f"    {'role':22s} {'fiscal':10s} {'filed':12s} covered")
            say(f"    {'-'*22} {'-'*10} {'-'*12} {'-'*7}")
            for role, (fy, q), filed in tg["rows"]:
                say(f"    {role:22s} FY{fy} Q{q:<5d} {str(filed or '-'):12s} {'yes' if filed else 'MISSING'}")
    say("\n" + "=" * 78 + "\n")


def plan(tickers=None):
    """Study run (default): the firms in STUDY_FIRMS, sector by sector in draw order, reserves replacing
    firms without TARGETS_PER_FIRM usable targets. Pilot (SAMPLING=pilot or ``tickers``): the given /
    PILOT_TICKERS, as listed."""
    STATE.plans = []
    if cfg.SAMPLING == "study" and tickers is None:
        from .sampling import load_study_firms, plan_cohorts
        if not os.path.exists(cfg.STUDY_FIRMS):
            raise FileNotFoundError(f"study firm list {cfg.STUDY_FIRMS} not found: run `sar-graphrag draw-study-firms`, "
                                    "or use --tickers pilot3|pilot20 for a code check")
        cohorts = load_study_firms(cfg.STUDY_FIRMS)
        with Stage(f"Planning {len(cohorts)} sector cohort(s) x {cfg.FIRMS_PER_COHORT} firm(s), "
                   f"{cfg.TARGETS_PER_FIRM} target(s) each (EDGAR metadata)"):
            plans, cohort_of, report = plan_cohorts(cohorts, plan_ticker)
        STATE.plans, STATE.cohorts = plans, cohort_of
        write_json("sampling.json", {**report, "study_firms": os.path.abspath(cfg.STUDY_FIRMS),
                                     "targets_per_firm": cfg.TARGETS_PER_FIRM,
                                     "n_historical_windows": cfg.N_HISTORICAL_WINDOWS,
                                     "result_filed_window": [str(cfg.min_result_filing_date()), str(cfg.data_freeze_date())]})
        cfg.PILOT_TICKERS = [p["ticker"] for p in plans]
    else:
        tickers = tickers or cfg.PILOT_TICKERS
        with Stage("Planning filings (EDGAR metadata)", total=len(tickers)) as st:
            for t in tickers:
                p = plan_ticker(t)
                STATE.plans.append(p)
                st.step(f"{t}: " + ("PLAN FAILED" if p.get("error") else
                                    ", ".join(f"FY{tg['target_label'][0]} Q{tg['target_label'][1]}" for tg in p["targets"])))
    print_plan_table(STATE.plans)
    return STATE.plans


# ---------- populate ---------------------------------------------------------------------------
def _attach_result_statements(ticker, situation_date, result_filing_obj, result_form=None, situation_form=None,
                              target_label=None):
    """RESULT layer (bitemporal): the resolving filing's statement lines, stored on the case and
    parsed into role=result facts later; hidden by the transaction-time clamp until public."""
    try:
        txt = clean_statement_text(income_statement_df(result_filing_obj))
    except Exception as e:
        log_only(f"    {ticker}: result statements unavailable ({e})")
        return
    sd = as_date(situation_date)
    with STATE.case_store_lock:
        for c in STATE.case_store:
            if c["ticker"] == ticker and as_date(c["situation_date"]) == sd and not c.get("result_stmt_text"):
                c["result_stmt_text"] = txt[:cfg.MAX_CONTEXT_CHARS]
                c["result_form"] = result_form
                c["situation_form"] = situation_form
                c["target_label"] = list(target_label) if target_label else None
                save_case_store()
                break


def _populate_target(ticker, cmeta, tg, log):
    """One scored target: SAR text, triples, chunks, the current case and its case-store entry."""
    chain = tg["chain"]
    sar = build_sar_texts(chain, cmeta)
    situation_date = as_date(chain["context_filings"][0].filing_date)   # T-1
    result_known = as_date(chain["target"].filing_date)
    sd = situation_date.isoformat()
    sit_tr = extract_triples(sar["situation_text"], "situation", cmeta, situation_date, cache_key=case_key(ticker, sd, "situation_triples"))
    act_tr = extract_triples(sar["action_text"], "action", cmeta, situation_date, cache_key=case_key(ticker, sd, "action_triples"))
    case_text = build_case_text(sit_tr, act_tr)
    add_chunks_for_case(ticker, situation_date, result_known, sar["situation_text"], cache_key=case_key(ticker, sd, "sit"))
    add_chunks_for_case(ticker, situation_date, result_known, sar["action_text"], cache_key=case_key(ticker, sd, "act"))
    actual = drift_adjusted_sign(sar["revenue_prev"], sar["revenue_n"], sar["revenue_next"])
    with STATE.current_cases_lock:
        STATE.current_cases[target_key(ticker, situation_date)] = {
            "ticker": ticker, "case_text": case_text, "sit_tr": sit_tr, "act_tr": act_tr,
            "situation_date": situation_date, "result_known_date": result_known,
            "actual": actual, "sar_data": sar, "target_label": tg["target_label"],
        }
    log.append(f"    {ticker} @ {situation_date}: actual={actual}")
    return situation_date, result_known, case_text, sit_tr + act_tr, actual, chain


def populate_one_ticker(p):
    """fetch -> SAR text -> pronouns -> chunk -> extract -> embed -> store, for each of the firm's
    target cases and up to N_HISTORICAL_WINDOWS same-quarter historical cases before the earliest
    target (later targets can use earlier, resolved targets as own-history precedents). Returns a log string."""
    ticker = p["ticker"]
    if p.get("error"):
        return f"===== {ticker}: SKIPPED (plan failed: {p['error']}) ====="
    log = [f"===== populating {ticker} ====="]
    try:
        cmeta, fye = p["cmeta"], p["fye"]
        STATE.sector_by_ticker[ticker] = cmeta.get("industry")
        done = []
        for tg in p["targets"]:
            try:
                done.append((tg, _populate_target(ticker, cmeta, tg, log)))
            except Exception as e:
                log.append(f"    {ticker}: target {tg['target_label']} failed ({type(e).__name__}: {e}) -- skipping it")
        if not done:
            raise RuntimeError("no target could be populated")
        boundary = min(r[0] for _, r in done)

        for (f_prev2, f_n, f_next), h_label in get_historical_windows(ticker, boundary, cfg.N_HISTORICAL_WINDOWS, fye,
                                                                      with_labels=True):
            try:
                h_actual = drift_adjusted_sign(*comparable_revenues(f_prev2.obj(), f_n.obj(), f_next.obj()))
                if h_actual is None:
                    continue
                h_sit = clean_statement_text(income_statement_df(f_n.obj()))
                h_act = extract_mda_text(f_n.obj())
                h_fd, h_known = as_date(f_n.filing_date), as_date(f_next.filing_date)
                hsd = h_fd.isoformat()
                h_sit_tr = extract_triples(h_sit[:cfg.MAX_CONTEXT_CHARS], "situation", cmeta, h_fd, cache_key=case_key(ticker, hsd, "situation_triples"))
                h_act_tr = extract_triples(h_act[:cfg.MAX_CONTEXT_CHARS], "action", cmeta, h_fd, cache_key=case_key(ticker, hsd, "action_triples"))
                add_chunks_for_case(ticker, h_fd, h_known, h_sit, cache_key=case_key(ticker, hsd, "sit"))
                add_chunks_for_case(ticker, h_fd, h_known, h_act, cache_key=case_key(ticker, hsd, "act"))
                add_case(ticker, build_case_text(h_sit_tr, h_act_tr), h_sit_tr + h_act_tr, h_actual, h_fd, h_known)
                _attach_result_statements(ticker, h_fd, f_next.obj(), result_form=form_of(f_next),
                                          situation_form=form_of(f_n), target_label=h_label)
                log.append(f"    {ticker}: historical case added ({h_fd} -> {h_actual})")
            except Exception as e:
                log.append(f"    {ticker}: a historical window failed ({e}) -- skipping it")

        for tg, (situation_date, result_known, case_text, triples, actual, chain) in done:
            add_case(ticker, case_text, triples, actual, situation_date, result_known)
            _attach_result_statements(ticker, situation_date, chain["target"].obj(), result_form=form_of(chain["target"]),
                                      situation_form=form_of(chain["context_filings"][0]), target_label=tg["target_label"])
    except Exception as e:
        log.append(f"    {ticker}: SKIPPED during populate -- {type(e).__name__}: {e}")
    return "\n".join(log)


def _populate_summary(msg):
    m_t = re.search(r"=====\s*(?:populating\s+)?(\w+)", msg)
    tk = m_t.group(1) if m_t else "?"
    if "SKIPPED" in msg:
        return f"{tk}: SKIPPED ({msg.splitlines()[-1].strip()[:90]})"
    actuals = re.findall(r"actual=(\w+)", msg)
    n_hist, n_fail = msg.count("historical case added"), msg.count("historical window failed")
    return (f"{tk}: {len(actuals)} target(s) actual={'/'.join(actuals) or '?'}, {n_hist} historical case(s)"
            + (f", {n_fail} window(s) failed" if n_fail else ""))


def populate(plans=None):
    """Phase 1, parallel across tickers (I/O bound). Shared stores are lock-guarded."""
    plans = plans if plans is not None else STATE.plans
    load_case_store()   # resume: reuse precedents already embedded in a prior run
    with Stage("Populating cases (fetch -> SAR text -> chunk -> extract -> embed)", total=len(plans)) as st:
        with futures.ThreadPoolExecutor(max_workers=cfg.MAX_POPULATE_WORKERS) as ex:
            futs = {ex.submit(populate_one_ticker, p): p["ticker"] for p in plans}
            for f in futures.as_completed(futs):
                msg = f.result()
                st.step(_populate_summary(msg), detail=msg)
    drop_cases_from_other_runs()
    say(f"Case store now holds {len(STATE.case_store)} precedent case(s).")
    checkpoint("populate")


# ---------- build ----------------------------------------------------------------------------
def build_graph():
    """Quantitative layer -> case-centric HIN -> flat projection -> LadybugDB file -> saved build.
    The LadybugDB file is required: the agent tools query nothing else, so a failed write stops the build.
    The graph's quality report (connectivity, schema) is measurement: ``measure.graph_quality``."""
    from ..graph.ladybug_store import default_db_path, write_run

    with Stage("Building case graph (Case nodes, action taxonomy, period-exact metrics) + flat projection"):
        augment_cases_with_statement_facts()
        cases = [{"ticker": c["ticker"], "triples": c["triples"], "result": c["result"],
                  "result_known_date": c["result_known_date"], "situation_date": c.get("situation_date"),
                  "sector": c.get("sector"), "embedding": c.get("embedding"), "target_label": c.get("target_label"),
                  "result_form": c.get("result_form"), "situation_form": c.get("situation_form")}
                 for c in STATE.case_store]
        STATE.case_graph = build_case_graph(cases, STATE.registries)
        STATE.unified_graph = project_flat(STATE.case_graph)
    build_profiles()
    say(f"  case graph: {len(STATE.case_graph['nodes'])} nodes, {len(STATE.case_graph['edges'])} edges; "
        f"flat projection: {len(STATE.unified_graph['nodes'])} nodes, {len(STATE.unified_graph['edges'])} edges")
    from ..agents.explore_ladybug import close_all
    close_all()
    db_path = default_db_path()
    try:
        write_run(db_path, STATE.case_graph, STATE.unified_graph, STATE.chunk_store, fresh=True)
    except Exception as e:
        raise RuntimeError(f"[ladybug] writing the graph database {db_path} failed ({type(e).__name__}: {e})") from e
    save_build()
    checkpoint("graph")
    pool_diagnostic()


def build_profiles():
    """DeFine-style factor profile for every case (the analogical arm's case representation).
    Built from pre-T facts only, on the extraction model, cached per case."""
    from ..extraction.profiles import build_profile
    todo = [c for c in STATE.case_store if c.get("profile") is None]
    if not todo:
        return
    with Stage(f"Factor profiles for the analogical arm ({len(todo)} case(s))", total=len(todo)) as st:
        def _one(c):
            c["profile"] = build_profile(c["ticker"], c["situation_date"], c["triples"])
            return f"{c['ticker']} {c['situation_date']}"
        with futures.ThreadPoolExecutor(max_workers=cfg.MAX_POPULATE_WORKERS) as ex:
            for f in futures.as_completed([ex.submit(_one, c) for c in todo]):
                st.step(f.result())


def pool_diagnostic(n=5):
    """Is there a precedent pool for each target? (What the agents need.)"""
    n_cur, n_all = len(STATE.current_cases), len(STATE.case_store)
    say(f"[pool] case store: {n_all} cases = {n_cur} target cases + {n_all-n_cur} historical windows "
        f"({(n_all-n_cur)/max(n_cur,1):.1f} per target; N_HISTORICAL_WINDOWS={cfg.N_HISTORICAL_WINDOWS})")
    say("[pool] cases per ticker: " + ", ".join(f"{t}={k}" for t, k in sorted(Counter(c["ticker"] for c in STATE.case_store).items())))
    from ..agents.explore_ladybug import LadybugView, tool_precedent_metrics
    from ..agents.retrieval import ladybug_db
    from ..graph.ladybug_store import resolved_precedents
    db = ladybug_db()
    for key, cc in list(STATE.current_cases.items())[:n]:
        tk = cc.get("ticker", key)
        v = LadybugView(db, tk, cc["situation_date"])
        cases = resolved_precedents(v.conn, tk, cc["situation_date"])
        own = sum(1 for c in cases if c["ticker"] == tk)
        say(f"[pool] {tk} @ {cc['situation_date']}: {v.n_edges()} edges in view, "
            f"{len(cases)} resolved cases ({own} own), {len({c['ticker'] for c in cases})} tickers")
        say("       " + tool_precedent_metrics(v, contains="Revenue", limit=5).replace("\n", "\n       "))
    if n_all - n_cur < n_cur:
        warn("[pool] fewer historical windows than targets -- get_historical_windows is finding few same-quarter "
             "triples; check the plan table for missing quarters")
