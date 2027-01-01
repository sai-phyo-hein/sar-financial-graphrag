"""The forecasting test (proposal objectives O3 baselines and O4 hypothesis).

For every target case the agent arms stand at T-1, where the target's own result is not yet visible,
forecast the drift-adjusted-sign label, and are scored against the actual label. The arms are
plaintext, simple_graph (untyped, role-blind) and sar_graph (role-visible); the hypothesis test is
sar_graph vs simple_graph. A secondary control, shuffled_graph (SAR with random roles), runs unless
RUN_SHUFFLED_ROLES=false. The agents themselves are part of the system (``agents/``); this module runs them
over the targets and scores them. Needs a built run: ``build_graph`` in the same process, or
``bundle.load_build()`` for a run built earlier.
"""
from __future__ import annotations

import concurrent.futures as futures
import datetime as dt
import itertools
import os
import random
import re

from .. import config as cfg
from ..agents.fullctx import run_fullcontext
from ..agents.loop import run_agent
from ..agents.question import question_line, target_question, trend_rule
from ..agents.shuffle import RoleShuffle
from ..checkpoint import checkpoint, write_json
from ..graph.flat import largest_component_fraction, point_in_time_view
from ..llm import OpenRouterUnavailable
from ..runtime import USAGE, Stage, StopRun, log_only, say, warn
from ..state import STATE
from ..utils import as_date
from .evaluation import accuracy_counts, evaluate, independence_note, majority_baseline, paired_delta_ci, print_evaluation, verdict

ARM_NAMES = ("plaintext", "analogical", "simple_graph", "sar_graph")
# 1: the first run over the study's 300 targets. 2: after its results were read, so a run with it is a follow-up test and is
# not the same test. 3: the text arm searches text only, situations are typed nodes, the graph arms see links and paths, and the
# reason comes before the answer (README, "Third setup"). 4: the question names the period to forecast. For development on the first 75 firms.
SETUP = 4
CONTROL_ARM = "shuffled_graph"   # secondary: not part of H or of the ladder


def arm_names():
    return ARM_NAMES + ((CONTROL_ARM,) if cfg.RUN_SHUFFLED_ROLES else ())


def agent_view(ticker, situation_date):
    """What the agent tools search: a point-in-time view of the run's LadybugDB file (required)."""
    from ..agents.explore_ladybug import LadybugView
    from ..agents.retrieval import ladybug_db
    return LadybugView(ladybug_db(), ticker, situation_date)


def keep_earlier_results():
    """Measuring a build again must not overwrite an earlier result: both runs have to be reported."""
    for name in ("results.json", "summary.json", "feasibility_report.json"):
        path = os.path.join(cfg.run_dir(), name)
        if os.path.exists(path):
            stamp = dt.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y%m%d_%H%M%S")
            kept = f"{path[:-5]}_{stamp}.json"
            os.replace(path, kept)
            say(f"[measure] kept the earlier {name} as {os.path.basename(kept)}")


def predict_one_ticker(item, shuffle=None):
    key, cc = item
    ticker = cc.get("ticker", key)
    if cc["actual"] is None:
        return f"{ticker}: no known actual outcome -- cannot score, skipping"
    view = agent_view(ticker, cc["situation_date"])
    preds = {}
    for agent in arm_names():
        audit = {}
        try:
            decision, notes, ncalls = run_agent(agent, view, ticker, cc["situation_date"], category=f"agent_{agent}", audit=audit,
                                                shuffle=shuffle)
        except (KeyError, TypeError, NameError, AttributeError, AssertionError, IndexError) as e:
            raise RuntimeError(f"{ticker}/{agent}: programming error in the agent loop -- {type(e).__name__}: {e}") from e
        except OpenRouterUnavailable as e:      # an outage is not an abstention: stop, and go on later from the saved answers
            raise StopRun(f"OpenRouter did not answer for {ticker}/{agent} ({str(e)[:200]}). Run the same command again later") from e
        except Exception as e:
            warn(f"{ticker}/{agent}: agent failed ({type(e).__name__}: {str(e)[:120]}) -- counted as an abstention")
            decision, notes, ncalls = None, [f"agent error: {type(e).__name__}: {e}"], 0
            audit = {**audit, "grounded": None, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        preds[agent] = {"decision": decision, "n_calls": ncalls, "notes": notes,
                        "leak_rejections": audit.get("leak_rejections", 0), "leaks": audit.get("leaks", []),
                        "grounded": audit.get("grounded"), "error": audit.get("error"), "rejected": audit.get("rejected", []), "forced": audit.get("forced", False)}
    fullctx_dec = None
    if cfg.RUN_FULLCTX:
        try:
            fullctx_dec, _ = run_fullcontext(point_in_time_view(STATE.unified_graph, ticker, cc["situation_date"]), ticker, cc["situation_date"])
        except Exception as e:
            log_only(f"    {ticker}: fullctx arm error: {e}")
    a = cc["actual"]
    question = target_question(ticker, cc["situation_date"], cc)
    rule = trend_rule(question)
    mc = STATE.majority_class
    tc = cc.get("target_label") or next((c.get("target_label") for c in STATE.case_store
               if c["ticker"] == ticker and as_date(c["situation_date"]) == as_date(cc["situation_date"])), None)
    row = {
        "ticker": ticker, "target_id": key, "cohort": STATE.cohorts.get(ticker),
        "sector": STATE.sector_by_ticker.get(ticker), "actual": a, "naive": mc,
        "always_yes": "yes", "trend_rule": rule, "trend_rule_correct": (rule == a) if rule else None, "question": question_line(question),
        "plaintext": preds["plaintext"]["decision"], "analogical": preds["analogical"]["decision"],
        "simple_graph": preds["simple_graph"]["decision"],
        "sar_graph": preds["sar_graph"]["decision"], "fullctx": fullctx_dec,
        "situation_date": str(cc["situation_date"]), "result_known_date": str(cc["result_known_date"]),
        "target_label": tc, "n_edges_in_view": len(view["edges"]) if isinstance(view, dict) else view.n_edges(),
        "calls": {k: preds[k]["n_calls"] for k in preds},
        "leak_rejections": {k: preds[k]["leak_rejections"] for k in preds},
        "leaks": {k: preds[k]["leaks"] for k in preds if preds[k]["leaks"]},
        "grounded": {k: preds[k]["grounded"] for k in preds},
        "rejected_decisions": {k: preds[k]["rejected"] for k in preds}, "forced": {k: preds[k]["forced"] for k in preds},
        "errors": {k: preds[k]["error"] for k in preds if preds[k]["error"]},
        "notes": {k: preds[k]["notes"] for k in preds},
        "naive_correct": (mc == a) if mc else None,
        "plaintext_correct": (preds["plaintext"]["decision"] == a) if preds["plaintext"]["decision"] else None,
        "analogical_correct": (preds["analogical"]["decision"] == a) if preds["analogical"]["decision"] else None,
        "simple_correct": (preds["simple_graph"]["decision"] == a) if preds["simple_graph"]["decision"] else None,
        "sar_correct": (preds["sar_graph"]["decision"] == a) if preds["sar_graph"]["decision"] else None,
        "fullctx_correct": (fullctx_dec == a) if fullctx_dec else None,
    }
    if CONTROL_ARM in preds:
        d = preds[CONTROL_ARM]["decision"]
        row[CONTROL_ARM], row["shuffled_correct"] = d, (d == a) if d else None
    with STATE.rows_lock:
        STATE.rows.append(row)
    return (f"{ticker}: actual={a} | plaintext={row['plaintext']} analogical={row['analogical']} simple={row['simple_graph']} "
            f"sar={row['sar_graph']} shuffled={row.get(CONTROL_ARM)} fullctx={row['fullctx']} | view_edges={row['n_edges_in_view']}")


def trial_items(items, n, seed=None):
    """``n`` development targets, drawn at random but the same ones for every model, spread evenly over the sectors."""
    rng, by_sector = random.Random(cfg.RANDOM_SEED if seed is None else seed), {}
    for key, cc in sorted(items):
        by_sector.setdefault(str(STATE.cohorts.get(cc.get("ticker", key))), []).append((key, cc))
    for group in by_sector.values():
        rng.shuffle(group)
    turns = itertools.chain.from_iterable(itertools.zip_longest(*(by_sector[s] for s in sorted(by_sector))))
    return [it for it in turns if it is not None][:n]


# "the change is exactly the change to beat, so it is not larger": the quarter to beat was taken for the one to forecast
_BAR_AS_ANSWER = re.compile(r"exactly (?:match|the change|equal|at|\+|-|\$)|equals? (?:to )?the (?:required )?change|essentially equal|identical to the change"
                            r"|(?:same as|match(?:es|ing)) the change.to.beat", re.I)


def bar_taken_for_the_answer(rows, arms):
    """Forecasts, over all arms, whose reason compares the change to beat with itself."""
    return sum(bool(_BAR_AS_ANSWER.search(r["notes"][a][-1])) for r in rows for a in arms if r.get(a) is not None and r["notes"].get(a))


def trial_report(rows, arms):
    """What a model is chosen by: does it answer, from the evidence, and at what price. All arms together, and no accuracy: a model
    must not be picked because one arm did better with it."""
    n = len(rows) * len(arms)
    sent_back = [f"{r['ticker']}: {why[:600]}" for r in rows for a in arms for why in r["rejected_decisions"].get(a, [])]
    use = [v for k, v in USAGE.as_dict().items() if k.startswith("agent_")]
    calls, cost = sum(u["calls"] for u in use), sum(u["cost"] for u in use)
    rep = {
        "model": cfg.AGENT_MODEL, "thinking": cfg.AGENT_THINKING or "off", "provider": cfg.AGENT_PROVIDER, "targets": [r["target_id"] for r in rows],
        "forecasts": n, "unanswered": sum(r.get(a) is None for r in rows for a in arms),
        "unanswered_after_the_grounding_check": sum(r.get(a) is None and r["grounded"].get(a) is False for r in rows for a in arms),
        "bar_taken_for_the_answer": bar_taken_for_the_answer(rows, arms), "decisions_sent_back": len(sent_back), "decided_only_at_the_limit": sum(r["forced"].get(a, False) for r in rows for a in arms),
        "tool_calls_per_forecast": sum(r["calls"].get(a, 0) for r in rows for a in arms) / max(n, 1), "errors": sum(len(r["errors"]) for r in rows),
        "calls_paid_now": calls, "empty_answers": sum(u["empty"] for u in use), "output_tokens_per_call": sum(u["completion_tokens"] for u in use) / max(calls, 1),
        "thinking_tokens_per_call": sum(u["thinking_tokens"] for u in use) / max(calls, 1), "cost_now": cost,
        "cost_of_all_targets": cost / max(len(rows), 1) * len(STATE.current_cases),
        # to see whether the check is right to refuse them; without the arm, and without the true outcome
        "sent_back": sent_back[:80], "refused_at_the_end": [r["notes"][a][-1][:600] for r in rows for a in arms if r.get(a) is None]}
    name = f"trial_{re.sub(r'[^A-Za-z0-9.-]+', '_', cfg.AGENT_MODEL)}_{rep['thinking']}.json"
    path = write_json(name, rep)
    say(f"\n[trial] {rep['model']}, thinking {rep['thinking']}: {len(rows)} targets x {len(arms)} arms\n"
        f"  unanswered           {rep['unanswered']}/{n} ({rep['unanswered'] / max(n, 1):.1%}), {rep['unanswered_after_the_grounding_check']} of them after the grounding check\n"
        f"  misread question     {rep['bar_taken_for_the_answer']} compare the change to beat with itself\n"
        f"  decisions sent back  {rep['decisions_sent_back']}\n"
        f"  tool calls           {rep['tool_calls_per_forecast']:.1f} per forecast; {rep['decided_only_at_the_limit']} decided only when no call was left\n"
        f"  empty answers        {rep['empty_answers']} of {calls} calls\n"
        f"  output per call      {rep['output_tokens_per_call']:.0f} tokens, {rep['thinking_tokens_per_call']:.0f} of them thinking\n"
        f"  cost                 ${cost:.2f} now, about ${rep['cost_of_all_targets']:.2f} for all {len(STATE.current_cases)} targets\n"
        f"  (accuracy is left out on purpose; answers reused from an earlier run cost nothing and are not in the last three lines)\n  saved to {path}")
    return rep


def predict(trial=None):
    """``trial``: ask only that many targets and report how the model behaves, not how well any arm forecasts."""
    if not STATE.current_cases or STATE.unified_graph is None:
        raise RuntimeError("Nothing to predict: run populate and build_graph first (the cache makes a re-run cheap).")
    STATE.majority_class, STATE.base_rate = majority_baseline(
        STATE.case_store, targets=[(cc.get("ticker", k), cc["situation_date"]) for k, cc in STATE.current_cases.items()])
    say(f"[baseline] majority class from historical cases: {STATE.majority_class!r} (base rate {STATE.base_rate:.2f})"
        if STATE.majority_class else "[baseline] no historical outcomes -- majority-class baseline unavailable")
    STATE.rows.clear()
    items = trial_items(STATE.current_cases.items(), trial) if trial else list(STATE.current_cases.items())
    n_firms = len({cc.get("ticker", k) for k, cc in items})
    shuffle = RoleShuffle() if cfg.RUN_SHUFFLED_ROLES else None   # one draw for the whole run
    if cfg.AGENT_PROVIDER is None:
        raise StopRun(f"no provider is pinned for {cfg.AGENT_MODEL}: OpenRouter would spread the calls over providers whose prices differ up to "
                      "7x. Set AGENT_PROVIDER_ONLY in .env, for example AGENT_PROVIDER_ONLY=deepinfra/turbo")
    if not (STATE.case_graph or {}).get("typed_situations"):
        raise StopRun("this build has no situation types in its graph: run `sar-graphrag build` once more (the extraction is saved)")
    say(f"[agents] {cfg.AGENT_MODEL}{f', thinking {cfg.AGENT_THINKING}' if cfg.AGENT_THINKING else ''}, only on {', '.join(cfg.AGENT_PROVIDER['only'])}; stops at ${cfg.MEASURE_MAX_USD:.2f} (MEASURE_MAX_USD)")
    with Stage(f"Predicting {len(items)} target(s) from {n_firms} firm(s) x {len(arm_names())} agents (cap {cfg.AGENT_MAX_TOOL_CALLS} calls each)", total=len(items)) as st:
        with futures.ThreadPoolExecutor(max_workers=cfg.MAX_PREDICT_WORKERS) as ex:
            futs = {ex.submit(predict_one_ticker, it, shuffle): it[0] for it in items}
            try:
                for f in futures.as_completed(futs):
                    f.result()
                    st.step(f"{futs[f] if trial else f.result()} | ${USAGE.cost():.2f} so far")
                    if 0 < cfg.MEASURE_MAX_USD <= USAGE.cost():
                        raise StopRun(f"measure has cost ${USAGE.cost():.2f}, the limit MEASURE_MAX_USD. Run it again to go on from here")
            except BaseException:   # keep what has been paid for, and stop paying for the rest
                ex.shutdown(wait=False, cancel_futures=True)
                with STATE.rows_lock:
                    path = write_json("results_partial.json", {"rows": list(STATE.rows), "usage": USAGE.as_dict()})
                warn(f"prediction stopped early; {len(STATE.rows)} finished target(s) saved to {path}. "
                     "Run measure again to go on: answers already paid for are not asked again")
                USAGE.summary()
                raise
    STATE.rows.sort(key=lambda r: r["target_id"])   # threads finish in any order
    rows = STATE.rows
    if trial:
        return trial_report(rows, arm_names())
    acc = {k: accuracy_counts(rows, k) for k in ("naive_correct", "trend_rule_correct", "plaintext_correct", "analogical_correct", "simple_correct",
                                                 "sar_correct", "shuffled_correct", "fullctx_correct")}
    STATE.summary = {
        "run_id": cfg.RUN_ID, "setup": SETUP, "n_scored": len([r for r in rows if r.get("actual") is not None]),
        "majority_class": STATE.majority_class, "base_rate": STATE.base_rate, "accuracy": acc,
        # the proposal's ladder: text floor -> analogical (published baseline) -> untyped graph -> SAR graph;
        # only the last step is the hypothesis H
        "ladder": {"baseline_analogical_vs_plaintext": verdict(paired_delta_ci(rows, "plaintext", "analogical")),
                   "baseline_untyped_vs_analogical": verdict(paired_delta_ci(rows, "analogical", "simple_graph")),
                   "baseline_untyped_vs_plaintext": verdict(paired_delta_ci(rows, "plaintext", "simple_graph")),
                   "H_sar_vs_untyped": verdict(paired_delta_ci(rows, "simple_graph", "sar_graph"))},
        "control": {"sar_vs_shuffled": verdict(paired_delta_ci(rows, CONTROL_ARM, "sar_graph")),
                    "action_share": shuffle.share, "seed": shuffle.seed} if shuffle else None,
        "n_firms": len({r["ticker"] for r in rows}),
        "independence_note": independence_note(rows),
        "leak_rejections": {a: sum(r.get("leak_rejections", {}).get(a, 0) for r in rows) for a in arm_names()},
        "models": {"extraction": cfg.CHAT_MODEL, "agents": cfg.AGENT_MODEL, "thinking": cfg.AGENT_THINKING or "off", "embedding": cfg.EMBED_MODEL,
                   "prediction_cutoff": str(cfg.PREDICTION_MODEL_CUTOFF)},
        "usage": USAGE.as_dict(),
    }
    keep_earlier_results()
    write_json("results.json", {"summary": STATE.summary, "rows": rows})
    write_json("summary.json", STATE.summary)
    checkpoint("predict")
    say(f"\n[run {cfg.RUN_ID}] {STATE.summary['n_scored']} scored | majority '{STATE.majority_class}'")
    for lbl, key in (("majority", "naive_correct"), ("trend", "trend_rule_correct"), ("plaintext", "plaintext_correct"), ("analogical", "analogical_correct"),
                     ("simple", "simple_correct"), ("sar", "sar_correct"), ("shuffled", "shuffled_correct")):
        c, n = acc[key]
        say(f"  {lbl:9s} {c}/{n}" if n else f"  {lbl:9s} n/a")
    for name, v in STATE.summary["ladder"].items():
        say(f"  {name}: {v}")
    if STATE.summary["control"]:
        say(f"  secondary control, sar_vs_shuffled: {STATE.summary['control']['sar_vs_shuffled']}")
    if STATE.summary["independence_note"]:
        say("  NOTE: " + STATE.summary["independence_note"])
    USAGE.summary()
    return rows


def run_evaluation():
    ev = evaluate(STATE.rows)
    print_evaluation(ev, STATE.majority_class)
    if STATE.summary is not None:
        STATE.summary["evaluation"] = ev
        write_json("summary.json", STATE.summary)
    checkpoint("evaluation")
    return ev


def feasibility_report():
    rows, ug = STATE.rows, STATE.unified_graph
    conn = largest_component_fraction(ug)
    views = [r["n_edges_in_view"] for r in rows]
    rep = {
        "run_timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "n_tickers_requested": len(cfg.PILOT_TICKERS), "n_tickers_scored": len({r["ticker"] for r in rows}), "n_targets_scored": len(rows),
        "n_historical_windows": cfg.N_HISTORICAL_WINDOWS, "case_store_size": len(STATE.case_store),
        "unified_graph": {"nodes": conn["n_nodes"], "edges": len(ug["edges"]), "components": conn["n_components"],
                          "largest_component_fraction": conn["fraction"]},
        "point_in_time_views": {"min_edges": min(views) if views else None, "max_edges": max(views) if views else None,
                                "n_nonempty": sum(1 for v in views if v > 0), "n_total": len(views)},
        "majority_class_baseline": STATE.majority_class, "base_rate": STATE.base_rate,
        "arm_accuracy": {k: accuracy_counts(rows, k) for k in ("naive_correct", "plaintext_correct", "analogical_correct",
                                                               "simple_correct", "sar_correct")},
        "per_ticker": [{"ticker": r["ticker"], "actual": r["actual"], "plaintext": r["plaintext"],
                        "simple_graph": r["simple_graph"], "sar_graph": r["sar_graph"], "view_edges": r["n_edges_in_view"]}
                       for r in sorted(rows, key=lambda x: x["ticker"])],
        "usage": USAGE.as_dict(),
    }
    path = write_json("feasibility_report.json", rep)
    checkpoint("feasibility")
    frac = f"{conn['fraction']:.3f}" if conn["fraction"] is not None else "n/a"
    say("\n" + "=" * 70)
    say("FEASIBILITY SUMMARY (viability, NOT a hypothesis result)")
    say("=" * 70)
    say(f"  Pipeline executed end-to-end on {len(rows)} target(s) from {rep['n_tickers_scored']}/{len(cfg.PILOT_TICKERS)} firm(s).")
    say(f"  Unified cross-ticker graph: {conn['n_nodes']} nodes, {len(ug['edges'])} edges, "
        f"largest-component fraction {frac} ({conn['n_components']} component(s)).")
    say(f"  Point-in-time views non-empty for {sum(1 for v in views if v > 0)}/{len(views)} target(s).")
    say(f"  Evidence saved to {path}")
    return rep
