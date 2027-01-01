"""Graph verification (proposal objective O2): sampled correctness, label and coverage checks by two independent AI judges.

Both judges (JUDGE_MODELS, from two makers, neither the maker of the extraction or of the agent model) see the same sample:

* correctness -- is the extracted fact stated in the filing text it came from? (statement facts are deterministic, not judged)
* label       -- is its role, and for an action its type, right? The graph arms differ by these labels only.
* coverage    -- how many facts of a chunk were extracted? What is missing can't be seen from the triples that exist.

Per judge with Wilson intervals, and between the judges as raw agreement and Cohen's kappa. A report, never a gate: low-quality
cases are disclosed, not dropped. It reads no outcome and no forecast, so it can and should run before any forecast is read.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .. import config as cfg
from ..cache import cache_get, case_key
from ..checkpoint import write_json
from ..extraction.triples import has_prose
from ..graph.taxonomy import ACTION_TYPES
from ..llm import or_judge
from ..runtime import USAGE, Stage, StopRun, log_only, parallel_map, say
from ..state import STATE
from ..utils import as_date
from ..utils import rng as _default_rng
from .evaluation import wilson

CORRECTNESS_SYS = (
    "You check one fact that was extracted from a company's SEC filing. You get the SOURCE TEXT, the FACT and the LABEL it was "
    "given. Answer two questions.\n"
    "FACT: does the source text state this fact about the filing company? yes, if the text clearly says it, also in other words; "
    "no, if it does not, distorts it, or says it of another company.\n"
    "LABEL: is the label right? 'action' is a decision the company took, announced or agreed to (not a mere mention, an accounting "
    "rule or something that happened to it), and then the action type must fit too. 'situation' is everything else: a state, a "
    "driver, a market or a product. Judge the label even if the fact is wrong.\n"
    "Action types: " + ", ".join(ACTION_TYPES) + ", OTHER_ACTION.\n"
    "Output exactly one line: FACT|yes or no|LABEL|yes or no")
COVERAGE_SYS = (
    "You assess how completely a set of extracted triples captures the factual content of a "
    "source text. First list the distinct, checkable facts the text states. Then say how many "
    "of them are represented by the triples. Output exactly one line: CAPTURED|<m>|OF|<n> "
    "where n = total distinct facts you found and m = how many the triples cover.")
JUDGE_MAX_TOKENS = 512        # for the answer; the room to think comes on top
JUDGE_SOURCE_CHARS = 16000
JUDGE_WORKERS = 8


def source_chunks(case):
    """{chunk_id: text} the extractor was shown for this case (from the extraction cache)."""
    key = case_key(case["ticker"], as_date(case["situation_date"]).isoformat(), "action_triples")
    return {c["chunk_id"]: c["content"] for c in cache_get(f"{key}_chunks") or []}


def is_extracted(triple):
    p = triple.get("properties", {})
    return p.get("source") != "statement" and p.get("role") != "result"


def sample_for_verification(cases, ticker_frac=0.10, ticker_floor=3, triple_target=300,
                            chunks_per_ticker=2, rng=None):
    """Facts round-robin over the sampled firms, and chunks. Neighbouring cases of a firm share filings, so the same fact
    of the same text is sampled once. A chunk without prose is not asked about: its figures come from the statements."""
    rng = rng or _default_rng()
    by_ticker = defaultdict(list)
    for c in cases:
        by_ticker[c["ticker"]].append(c)
    tickers = list(by_ticker)
    n_pick = min(max(ticker_floor, int(round(len(tickers) * ticker_frac))), len(tickers))
    sampled_tickers = rng.sample(tickers, n_pick)
    per_ticker = defaultdict(list)
    for tk in sampled_tickers:
        seen = set()
        for c in by_ticker[tk]:
            for tr in c["triples"]:
                key = (tr["predicate"], tr["object"]["name"], tr.get("properties", {}).get("quote"))
                if is_extracted(tr) and key not in seen:
                    seen.add(key)
                    per_ticker[tk].append((tk, c, tr))
        rng.shuffle(per_ticker[tk])
    sampled_triples = []
    while len(sampled_triples) < triple_target and any(per_ticker.values()):
        for tk in sampled_tickers:
            if per_ticker[tk]:
                sampled_triples.append(per_ticker[tk].pop())
                if len(sampled_triples) >= triple_target:
                    break
    sampled_chunks = []
    for tk in sampled_tickers:
        pool = {}
        for c in by_ticker[tk]:
            for i, text in source_chunks(c).items():
                if has_prose(text):
                    pool.setdefault(text, (tk, c, i, text))
        sampled_chunks.extend(rng.sample(list(pool.values()), min(chunks_per_ticker, len(pool))))
    return sampled_triples, sampled_chunks, sampled_tickers


def fact_text(triple):
    """What is judged: the fact and its label, without the stamps of the pipeline (ids, dates), which no text can support."""
    p = triple.get("properties", {})
    shown = "; ".join(f"{k}={p[k]}" for k in ("value", "reference_year", "period_end") if p.get(k) not in (None, "", "unknown"))
    label = f"action of type {p.get('action_type') or 'OTHER_ACTION'}" if p.get("role") == "action" else "situation"
    return f"FACT: {triple['subject']['name']} {triple['predicate']} {triple['object']['name']}" + (f" ({shown})" if shown else "") + f"\nLABEL: {label}"


def judge_fact(triple, source_text, model):
    """(fact right, label right), or None when the judge gave no usable verdict (never counted as wrong)."""
    resp = or_judge(CORRECTNESS_SYS, f"The filing company is {triple['subject']['name']} (\"we\", \"our\", \"the Company\").\n\n"
                                     f"SOURCE TEXT:\n{source_text[:JUDGE_SOURCE_CHARS]}\n\n{fact_text(triple)}",
                    model, category="judge_correct", max_tokens=JUDGE_MAX_TOKENS)
    m = re.findall(r"FACT\s*\|\s*(YES|NO)\s*\|\s*LABEL\s*\|\s*(YES|NO)\b", resp.upper())
    return (m[-1][0] == "YES", m[-1][1] == "YES") if m else None


def judge_coverage(triples, source_text, model):
    lines = "\n".join(f"- {t['subject']['name']} {t['predicate']} {t['object']['name']}" for t in triples)
    resp = or_judge(COVERAGE_SYS, f"SOURCE TEXT:\n{source_text[:JUDGE_SOURCE_CHARS]}\n\nEXTRACTED TRIPLES:\n{lines or '(none)'}\n\nCAPTURED|m|OF|n ?",
                    model, category="judge_cover", max_tokens=JUDGE_MAX_TOKENS)
    m = re.findall(r"CAPTURED\s*\|\s*(\d+)\s*\|\s*OF\s*\|\s*(\d+)", resp.upper())
    if not m:
        return None
    captured, total = int(m[-1][0]), int(m[-1][1])
    return (min(captured, total), total) if total > 0 else None


def agreement(pairs):
    """Two judges on the same items, [(a, b)] of booleans: the 2x2 table, raw agreement and Cohen's kappa. Kappa is None when a
    judge gave every item the same verdict and both agree by chance alone; with few "no" verdicts it is low even at high
    raw agreement, so both are reported."""
    n = len(pairs)
    if not n:
        return {"n": 0, "agree": None, "kappa": None}
    yy, nn = sum(a and b for a, b in pairs), sum(not a and not b for a, b in pairs)
    pa, pb, po = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n, (yy + nn) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return {"n": n, "both_yes": yy, "only_first": sum(a and not b for a, b in pairs), "only_second": sum(b and not a for a, b in pairs), "both_no": nn,
            "agree": po, "kappa": (po - chance) / (1 - chance) if chance < 1 else None}


def _rate(k, n):
    p, lo, hi = wilson(k, n)
    return {"yes": k, "judged": n, "point": p, "ci95": (lo, hi)}


def _ask(fn, *args):
    try:
        return fn(*args)
    except Exception as e:
        log_only(f"[verify] a judge failed on one item ({type(e).__name__}: {str(e)[:120]}) -- skipping it")
        return None


def verify_graph(cases, rng=None, trial=None):
    """``trial``: only the first that many facts of the same sample (and two chunks), to see the price."""
    models = list(dict.fromkeys(cfg.JUDGE_MODELS))
    triples, chunks, tickers = sample_for_verification(cases, rng=rng)
    full = (len(triples), len(chunks))
    if trial:
        triples, chunks = triples[:trial], chunks[:2]
    say(f"[verify] {len(tickers)} firm(s), {len(triples)} fact(s), {len(chunks)} chunk(s); judges: {', '.join(models)}")
    items = [{"ticker": tk, "situation_date": str(as_date(c["situation_date"])), "fact": fact_text(t), "quote": t["properties"].get("quote"),
              "role": t["properties"].get("role"), "source": source_chunks(c).get(t["properties"].get("chunk_id")), "triple": t} for tk, c, t in triples]
    jobs = [(it, m) for it in items if it["source"] for m in models]
    if not jobs:
        raise StopRun(f"none of the {len(items)} sampled facts has its source text in {cfg.CACHE_DIR}: use the CACHE_DIR the build was made with")
    spent0 = USAGE.cost()
    with Stage("Judging facts and labels", total=len(jobs), every=25) as st:
        def one(job):
            it, m = job
            if 0 < cfg.MEASURE_MAX_USD <= USAGE.cost():
                raise StopRun(f"the judges have cost ${USAGE.cost():.2f}, the limit MEASURE_MAX_USD. Run it again to go on from here")
            v = _ask(judge_fact, it["triple"], it["source"], m)
            st.step(it["ticker"])
            return v
        verdicts = parallel_map(one, jobs, JUDGE_WORKERS)
    for (it, m), v in zip(jobs, verdicts, strict=True):
        it.setdefault("verdicts", {})[m] = v
    fact_cost = USAGE.cost() - spent0
    cover_jobs = [(c, i, text, m) for _tk, c, i, text in chunks for m in models]
    with Stage("Judging chunk coverage", total=len(cover_jobs), every=5) as st:
        def cover(job):
            c, chunk_id, text, m = job
            rel = [t for t in c["triples"] if is_extracted(t) and t["properties"].get("chunk_id") == chunk_id]
            got = _ask(judge_coverage, rel, text, m)            # nothing extracted from a chunk counts as nothing covered
            st.step(c["ticker"])
            return got
        covered = parallel_map(cover, cover_jobs, JUDGE_WORKERS)
    cover_cost = USAGE.cost() - spent0 - fact_cost

    judged = [it for it in items if it["source"]]
    per_judge = {}
    for m in models:
        got = [(it, it["verdicts"][m]) for it in judged if it["verdicts"][m]]
        cov = [r for (*_, jm), r in zip(cover_jobs, covered, strict=True) if jm == m and r]
        k, n = sum(r[0] for r in cov), sum(r[1] for r in cov)
        per_judge[m] = {"correctness": _rate(sum(v[0] for _, v in got), len(got)), "label": _rate(sum(v[1] for _, v in got), len(got)),
                        "label_of_actions": _rate(sum(v[1] for it, v in got if it["role"] == "action"), sum(it["role"] == "action" for it, _ in got)),
                        "no_verdict": len(judged) - len(got), "coverage": _rate(k, n)}
    both = [[it["verdicts"][m] for m in models] for it in judged if len(models) == 2 and all(it["verdicts"][m] for m in models)]
    report = {
        "judges": models, "thinking": cfg.JUDGE_THINKING or "off", "sampled_tickers": tickers, "trial": bool(trial),
        "facts": len(items), "no_source": len(items) - len(judged), "per_judge": per_judge,
        "agreement": {"correctness": agreement([(a[0], b[0]) for a, b in both]), "label": agreement([(a[1], b[1]) for a, b in both])},
        "both_judges_say_right": {"correctness": _rate(sum(a[0] and b[0] for a, b in both), len(both)),
                                  "label": _rate(sum(a[1] and b[1] for a, b in both), len(both))},
        "cost_now": USAGE.cost() - spent0,
        "cost_of_full_check": fact_cost * full[0] / max(len(triples), 1) + cover_cost * full[1] / max(len(chunks), 1),
    }
    write_json("verification_items.json", [{k: v for k, v in it.items() if k not in ("triple", "source")} for it in items])
    write_json("verification.json", report)
    STATE.verify_report = report
    return report


def print_verification_report(report):
    def pct(x):
        return f"{x * 100:.1f}%" if x is not None else "n/a"

    def rate(r):
        return f"{pct(r['point'])} [95% CI {pct(r['ci95'][0])}-{pct(r['ci95'][1])}] ({r['yes']}/{r['judged']})"
    say("\n" + "=" * 66)
    say("GRAPH VERIFICATION by two AI judges (sampled -- a report, not a gate)" + (" -- TRIAL" if report["trial"] else ""))
    say("=" * 66)
    for m, r in report["per_judge"].items():
        say(f"  {m}")
        say(f"    fact is in the filing text   {rate(r['correctness'])}")
        say(f"    label is right               {rate(r['label'])}; of actions {rate(r['label_of_actions'])}")
        say(f"    facts of a chunk captured    {rate(r['coverage'])}")
        if r["no_verdict"]:
            say(f"    no verdict on {r['no_verdict']}")
    for what, a in report["agreement"].items():
        if a["n"]:
            say(f"  agreement on {what}: {pct(a['agree'])} of {a['n']}, Cohen's kappa " + (f"{a['kappa']:.2f}" if a["kappa"] is not None else "undefined (no varied verdicts)"))
    if report["no_source"]:
        say(f"  not judged: {report['no_source']} without source text in {cfg.CACHE_DIR}")
    say(f"  cost ${report['cost_now']:.2f} now" + (f", about ${report['cost_of_full_check']:.2f} for the full check" if report["trial"] else ""))


def verify(trial=None):
    """The sampled check of the extracted facts (needs the case store). The sample is the same in every run of a build."""
    from ..checkpoint import checkpoint
    from ..utils import reseed
    reseed()
    with Stage("Graph verification (sampled, two AI judges)"):
        report = verify_graph(STATE.case_store, trial=trial)
    print_verification_report(report)
    checkpoint("verify")
    return report
