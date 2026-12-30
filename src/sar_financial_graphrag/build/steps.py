"""Building the system: plan -> populate -> build graph.

EDGAR filings -> SAR texts -> triples + chunks (the case store) -> case-centric graph, flat
projection and LadybugDB file. Two phases on purpose: every ticker's current + historical cases must
be in the store BEFORE any prediction, so cross-ticker retrieval has something to find.

``build_graph`` ends by saving everything the measurement side needs (``bundle.save_build``), so
``sar-graphrag measure`` can run later in a separate process without rebuilding.
"""
from __future__ import annotations

import os
from collections import Counter

from .. import config as cfg
from ..cache import case_key
from ..checkpoint import checkpoint, write_json
from ..extraction.triples import build_case_text, extract_triples
from ..graph.case_graph import build_case_graph, project_flat
from ..graph.quant import _spans, augment_cases_with_statement_facts, pair_yoy, parse_statement_spans, statement_triples
from ..llm import OpenRouterUnavailable
from ..runtime import USAGE, Stage, StopRun, log_only, run_parallel, say, warn
from ..sec.filings import (
    CIK_OF,
    form_of,
    get_company_metadata,
    get_historical_windows,
    get_target_chains,
    read_report,
    reraise_if_unreachable,
    sec_unreachable,
)
from ..sec.statements import (
    build_sar_texts,
    cap_text,
    clean_statement_text,
    drift_adjusted_sign,
    income_statement_df,
)
from ..state import STATE
from ..store import (
    add_case,
    add_chunks_for_case,
    drop_unpaired,
    sort_stores,
    target_key,
)
from ..utils import as_date
from .bundle import save_build
from .quality import build_quality_report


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
        if sec_unreachable(e):   # not the firm's fault: replacing it would change the sample
            raise StopRun(f"the SEC could not be reached while planning {ticker} ({type(e).__name__}: {str(e).strip()[:300]}). "
                          "Wait 10 minutes and run the same command again.") from e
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
        if not cfg.DATA_FREEZE_DATE:
            warn("[sampling] DATA_FREEZE_DATE is not set, so it is today: a run on another day can draw other targets. "
                 "Fix the date before the confirmatory run.")
        from .sampling import load_study_ciks, load_study_firms, plan_cohorts
        if not os.path.exists(cfg.STUDY_FIRMS):
            raise FileNotFoundError(f"study firm list {cfg.STUDY_FIRMS} not found: run `sar-graphrag draw-study-firms`, "
                                    "or use --tickers pilot3|pilot20 for a code check")
        cohorts = load_study_firms(cfg.STUDY_FIRMS)
        CIK_OF.update(load_study_ciks(cfg.STUDY_FIRMS))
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
    if not any(p.get("targets") for p in STATE.plans):
        why = next((p["error"] for p in STATE.plans if p.get("error")), "no firm has enough targets (see sampling.json)")
        raise StopRun(f"no firm could be planned: {why}")
    return STATE.plans


# ---------- populate ---------------------------------------------------------------------------
def _attach_result_statements(ticker, situation_date, result_filing_obj, result_form=None, situation_form=None,
                              target_label=None):
    """RESULT layer (bitemporal): the resolving filing's statement lines, stored on the case and
    parsed into role=result facts later; hidden by the transaction-time clamp until public."""
    try:
        txt = clean_statement_text(income_statement_df(result_filing_obj))
    except Exception as e:
        reraise_if_unreachable(e)
        log_only(f"    {ticker}: result statements unavailable ({e})")
        return
    sd = as_date(situation_date)
    with STATE.case_store_lock:
        for c in STATE.case_store:
            if c["ticker"] == ticker and as_date(c["situation_date"]) == sd and not c.get("result_stmt_text"):
                c["result_stmt_text"] = cap_text(txt, cfg.STATEMENT_MAX_CHARS) if cfg.STATEMENT_MAX_CHARS else txt
                c["result_form"] = result_form
                c["situation_form"] = situation_form
                c["target_label"] = list(target_label) if target_label else None
                break


def _extract_case(ticker, cmeta, chain, require_label=False):
    """One case from its filing chain: SAR text over T-4..T-1, triples and chunks. Targets and past
    cases go through here alike, so both sides of a comparison rest on the same kind of evidence.
    ``require_label``: return None, before any model call, when the outcome can't be computed."""
    sar = build_sar_texts(chain, cmeta)
    actual = drift_adjusted_sign(sar["revenue_prev"], sar["revenue_n"], sar["revenue_next"])
    if require_label and actual is None:
        return None
    situation_date = as_date(chain["context_filings"][0].filing_date)   # T-1
    result_known = as_date(chain["target"].filing_date)
    sd = situation_date.isoformat()
    # Situation facts are the statement lines, parsed exactly: no figure passes through a model (proposal,
    # "Hallucination Control"). Only MD&A is extracted, once per filing however many cases share it.
    facts = parse_statement_spans(sar["situation_text"])
    sit_tr = statement_triples(ticker, pair_yoy(facts), situation_date, form=form_of(chain["context_filings"][0]), spans=_spans(facts))
    statements, mdna = ([(case_key(ticker, fid, part), text) for fid, text in zip(sar["filing_ids"], sar[parts])]
                        for part, parts in (("statements", "situation_parts"), ("mdna", "action_parts")))
    act_tr = extract_triples(mdna, cmeta, situation_date, cache_key=case_key(ticker, sd, "action_triples"))
    add_chunks_for_case(ticker, situation_date, result_known, statements, mdna)
    newest_first = sorted(sit_tr, key=lambda t: t["properties"]["period_end"], reverse=True)
    return {"ticker": ticker, "case_text": build_case_text(newest_first, act_tr), "sit_tr": sit_tr, "act_tr": act_tr,
            "situation_date": situation_date, "result_known_date": result_known, "actual": actual, "sar_data": sar,
            "target_label": chain["target_label"]}


def _store_case(case, chain):
    """Put an extracted case in the case store, with the statements that resolved it."""
    ticker, sd = case["ticker"], case["situation_date"]
    add_case(ticker, case["case_text"], case["sit_tr"] + case["act_tr"], case["actual"], sd, case["result_known_date"])
    _attach_result_statements(ticker, sd, read_report(chain["target"]), result_form=form_of(chain["target"]),
                              situation_form=form_of(chain["context_filings"][0]), target_label=chain["target_label"])


def _populate_target(ticker, cmeta, tg, log):
    """One scored target: its case, registered as a current case. It is stored after the historical ones."""
    case = _extract_case(ticker, cmeta, tg["chain"])
    with STATE.current_cases_lock:
        STATE.current_cases[target_key(ticker, case["situation_date"])] = case
    log.append(f"    {ticker} @ {case['situation_date']}: actual={case['actual']}")
    return case


# windows looked at beyond N_HISTORICAL_WINDOWS, to replace ones that have no label or can't be read
_SPARE_WINDOWS = 4


def _failed(rep, ticker, what, label, e, log):
    """Record one failed case. ``retry``: the service was down, so running again will fill the gap."""
    retry = isinstance(e, OpenRouterUnavailable) or sec_unreachable(e)
    rep["failed"].append({"what": what, "quarter": list(label), "error": f"{type(e).__name__}: {str(e).strip()[:300]}", "retry": retry})
    log.append(f"    {ticker}: {what} {label} failed ({type(e).__name__}: {e}) -- skipping it")
    return retry


def populate_one_ticker(p):
    """fetch -> SAR text -> pronouns -> chunk -> extract -> embed -> store, for each of the firm's
    target cases and the N_HISTORICAL_WINDOWS most recent resolved historical cases before the earliest target, each
    built from four quarters like a target (later targets can use earlier, resolved targets as own-history precedents).
    Returns {ticker, targets, windows, failed, log}."""
    ticker = p["ticker"]
    rep = {"ticker": ticker, "targets": 0, "windows": 0, "actuals": [], "failed": [], "log": ""}
    if p.get("error"):
        rep["failed"].append({"what": "plan", "quarter": [], "error": p["error"], "retry": False})
        return rep
    log = [f"===== populating {ticker} ====="]
    cmeta, fye = p["cmeta"], p["fye"]
    STATE.sector_by_ticker[ticker] = cmeta.get("industry")
    done = []
    for tg in p["targets"]:
        try:
            done.append((tg, _populate_target(ticker, cmeta, tg, log)))
        except Exception as e:
            _failed(rep, ticker, "target", tg["target_label"], e, log)
    # every target failed: its windows would be paid for and used by nobody
    try:
        chains = get_historical_windows(ticker, min(case["situation_date"] for _, case in done),
                                        cfg.N_HISTORICAL_WINDOWS + _SPARE_WINDOWS, fye)[::-1] if done else []   # newest first
    except Exception as e:
        _failed(rep, ticker, "historical windows", (), e, log)
        chains = []
    taken = 0
    for chain in chains:
        if taken >= cfg.N_HISTORICAL_WINDOWS:
            break
        try:
            case = _extract_case(ticker, cmeta, chain, require_label=True)
            if case is None:
                log.append(f"    {ticker}: historical window {chain['target_label']} has no label -- trying an older one")
                continue
            _store_case(case, chain)
            taken += 1
            rep["windows"] += 1
            log.append(f"    {ticker}: historical case added ({case['situation_date']} -> {case['actual']})")
        except Exception as e:
            taken += _failed(rep, ticker, "historical window", chain["target_label"], e, log)   # an outage doesn't change the pick
    for tg, case in done:
        try:
            _store_case(case, tg["chain"])
            rep["targets"] += 1
            rep["actuals"].append(str(case["actual"]))
        except Exception as e:
            with STATE.current_cases_lock:
                STATE.current_cases.pop(target_key(ticker, case["situation_date"]), None)
            _failed(rep, ticker, "target", tg["target_label"], e, log)
    rep["log"] = "\n".join(log)
    return rep


def _populate_summary(rep):
    return (f"{rep['ticker']}: {rep['targets']} target(s) actual={'/'.join(rep['actuals']) or '?'}, {rep['windows']} historical case(s)"
            + (f", {len(rep['failed'])} FAILED ({rep['failed'][0]['error'][:90]})" if rep["failed"] else ""))


def populate(plans=None):
    """Phase 1, parallel across tickers (I/O bound). Shared stores are lock-guarded. Finished work is
    cached piece by piece. What failed is listed in ``populate.json``; if a service was down, the run stops here,
    before a graph is built without those cases (ALLOW_INCOMPLETE overrides)."""
    plans = plans if plans is not None else STATE.plans
    for store in (STATE.case_store, STATE.chunk_store, STATE.chunk_vecs, STATE.current_cases):
        store.clear()
    reps = []
    with Stage("Populating cases (fetch -> SAR text -> chunk -> extract -> embed)", total=len(plans)) as st:
        def _done(rep):
            reps.append(rep)
            st.step(_populate_summary(rep), detail=rep.pop("log"))
        run_parallel(populate_one_ticker, plans, cfg.MAX_POPULATE_WORKERS, _done)
    drop_unpaired()
    sort_stores()   # threads finish in any order; entity merging and ties depend on case order
    say(f"Case store now holds {len(STATE.case_store)} precedent case(s).")
    reps.sort(key=lambda x: x["ticker"])
    path = write_json("populate.json", reps)
    checkpoint("populate")
    failed = [(x["ticker"], f) for x in reps for f in x["failed"]]
    for tk, f in failed:
        warn(f"[populate] {tk}: {f['what']} {f['quarter']} missing: {f['error'][:160]}")
    retry = sum(f["retry"] for _, f in failed)
    if retry and not cfg.ALLOW_INCOMPLETE:
        raise StopRun(f"{retry} case(s) are missing because the SEC or OpenRouter did not answer (list: {path}). Run the same command "
                      "again: finished work is cached and not paid for twice. ALLOW_INCOMPLETE=true builds without them.")
    if not STATE.current_cases:
        raise StopRun(f"no target could be populated, so there is nothing to build (reasons: {path})")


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
    save_build()   # first: nothing after it may cost the build
    build_quality_report()
    checkpoint("graph")
    USAGE.summary()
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
        run_parallel(_one, todo, cfg.MAX_POPULATE_WORKERS, st.step)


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
    past = Counter(c["ticker"] for c in STATE.case_store)
    past.subtract(cc.get("ticker", key) for key, cc in STATE.current_cases.items())
    short = {t: n for t, n in sorted(past.items()) if n < cfg.N_HISTORICAL_WINDOWS}
    if short:
        warn(f"[pool] fewer than {cfg.N_HISTORICAL_WINDOWS} past cases for " + ", ".join(f"{t} ({n})" for t, n in short.items())
             + ": too few earlier filings (a new listing or spin-off), or windows without a comparable revenue figure")
