"""Graph verification (proposal objective O2): sampled LLM-as-judge correctness and coverage with Wilson CIs.

A LARGER judge model (JUDGE_MODEL) scores a stratified sample. Correctness is sampled over
LLM-extracted triples (statement facts are deterministic and not judged), each against the filing text it
was extracted from; coverage over chunks (what is missing can't be seen from the triples that exist).
A report, never a gate: low-quality cases are disclosed, not dropped.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .. import config as cfg
from ..cache import cache_get, case_key
from ..llm import or_judge
from ..runtime import Stage, log_only, say
from ..state import STATE
from ..utils import as_date
from ..utils import rng as _default_rng
from .evaluation import wilson

CORRECTNESS_SYS = (
    "You verify whether a knowledge-graph triple is SUPPORTED by a source text. Answer only "
    "SUPPORTED (the text clearly states this fact) or UNSUPPORTED (it does not, or distorts "
    "it). Output exactly one word.")
COVERAGE_SYS = (
    "You assess how completely a set of extracted triples captures the factual content of a "
    "source text. First list the distinct, checkable facts the text states. Then say how many "
    "of them are represented by the triples. Output exactly one line: CAPTURED|<m>|OF|<n> "
    "where n = total distinct facts you found and m = how many the triples cover.")

# Fill with (judge_said_supported, you_agree) after hand-checking ~25 judged items.
HUMAN_JUDGE_VALIDATION: list[tuple[bool, bool]] = []


JUDGE_MAX_TOKENS = 2048       # a reasoning judge spends tokens before its one-word answer
JUDGE_SOURCE_CHARS = 16000


def source_chunks(case, role):
    """{chunk_id: text} the extractor was shown for this case and role (from the extraction cache)."""
    key = case_key(case["ticker"], as_date(case["situation_date"]).isoformat(), f"{role}_triples")
    return {c["chunk_id"]: c["content"] for c in cache_get(f"{key}_chunks") or []}


def is_extracted(triple):
    p = triple.get("properties", {})
    return p.get("source") != "statement" and p.get("role") != "result"


def sample_for_verification(cases, ticker_frac=0.10, ticker_floor=3, triple_target=300,
                            chunks_per_ticker=2, rng=None):
    rng = rng or _default_rng()
    by_ticker = defaultdict(list)
    for c in cases:
        by_ticker[c["ticker"]].append(c)
    tickers = list(by_ticker)
    n_pick = min(max(ticker_floor, int(round(len(tickers) * ticker_frac))), len(tickers))
    sampled_tickers = rng.sample(tickers, n_pick)
    per_ticker = defaultdict(list)
    for tk in sampled_tickers:
        for c in by_ticker[tk]:
            for tr in c["triples"]:
                if is_extracted(tr):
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
        pool = [(tk, c, role, text) for c in by_ticker[tk] for role in ("situation", "action")
                for text in source_chunks(c, role).values()]
        sampled_chunks.extend(rng.sample(pool, min(chunks_per_ticker, len(pool))))
    return sampled_triples, sampled_chunks, sampled_tickers


def judge_correctness(triple, source_text):
    """True / False, or None when the judge gave no usable verdict (never counted as unsupported)."""
    body = f"{triple['subject']['name']} --{triple['predicate']}--> {triple['object']['name']} (properties: {triple.get('properties', {})})"
    resp = or_judge(CORRECTNESS_SYS, f"SOURCE TEXT:\n{source_text[:JUDGE_SOURCE_CHARS]}\n\nTRIPLE:\n{body}\n\nSUPPORTED or UNSUPPORTED?",
                    category="judge_correct", max_tokens=JUDGE_MAX_TOKENS)
    m = re.search(r"\b(UNSUPPORTED|SUPPORTED)\b", resp.upper())
    return None if m is None else m.group(1) == "SUPPORTED"


def judge_coverage(triples, source_text):
    lines = "\n".join(f"- {t['subject']['name']} {t['predicate']} {t['object']['name']}" for t in triples)
    resp = or_judge(COVERAGE_SYS, f"SOURCE TEXT:\n{source_text[:JUDGE_SOURCE_CHARS]}\n\nEXTRACTED TRIPLES:\n{lines}\n\nCAPTURED|m|OF|n ?",
                    category="judge_cover", max_tokens=JUDGE_MAX_TOKENS)
    m = re.search(r"CAPTURED\|(\d+)\|OF\|(\d+)", resp.upper())
    if not m:
        return None
    captured, total = int(m.group(1)), int(m.group(2))
    return (captured, total) if total > 0 else None


def verify_graph(cases, rng=None):
    sampled_triples, sampled_chunks, sampled_tickers = sample_for_verification(cases, rng=rng)
    say(f"[verify] sampled {len(sampled_tickers)} ticker(s), {len(sampled_triples)} triple(s) for correctness, "
        f"{len(sampled_chunks)} chunk(s) for coverage")
    per_ticker = defaultdict(lambda: [0, 0])
    n_ok = n_no_source = n_no_verdict = 0
    with Stage("Judging triple correctness", total=len(sampled_triples), every=10) as st:
        for tk, case, tr in sampled_triples:
            # the chunk this triple came from; case_text would be circular, it is the triples themselves
            p = tr.get("properties", {})
            source = source_chunks(case, p.get("role") or "situation").get(p.get("chunk_id"))
            if not source:
                n_no_source += 1
                st.step(f"{tk} (source text not in cache)")
                continue
            try:
                ok = judge_correctness(tr, source)
            except Exception as e:
                log_only(f"[verify] correctness judge failed on one triple ({e}) -- skipping it")
                ok = None
            if ok is None:
                n_no_verdict += 1
                st.step(f"{tk} (no verdict)")
                continue
            per_ticker[tk][1] += 1
            if ok:
                per_ticker[tk][0] += 1
                n_ok += 1
            st.step(f"{tk} {'ok' if ok else 'unsupported'}")
    n_corr = sum(v[1] for v in per_ticker.values())
    corr = wilson(n_ok, n_corr)
    cov_captured = cov_total = 0
    with Stage("Judging chunk coverage", total=len(sampled_chunks), every=5) as st:
        for tk, case, role, text in sampled_chunks:
            rel = [tr for tr in case["triples"] if is_extracted(tr) and tr["properties"].get("role") == role]
            try:
                res = judge_coverage(rel, text) if rel else None
            except Exception as e:
                log_only(f"[verify] coverage judge failed on one chunk ({e}) -- skipping it")
                res = None
            if res:
                cov_captured += res[0]
                cov_total += res[1]
            st.step(tk)
    cov = wilson(cov_captured, cov_total)
    report = {
        "sampled_tickers": sampled_tickers,
        "correctness": {"supported": n_ok, "judged": n_corr, "no_source": n_no_source, "no_verdict": n_no_verdict, "point": corr[0], "ci95": (corr[1], corr[2])},
        "coverage": {"captured": cov_captured, "of_total": cov_total, "point": cov[0], "ci95": (cov[1], cov[2])},
        "per_ticker_correctness": {tk: {"supported": v[0], "judged": v[1]} for tk, v in per_ticker.items()},
    }
    STATE.verify_report = report
    return report


def print_verification_report(report):
    def pct(x):
        return f"{x*100:.1f}%" if x is not None else "n/a"
    say("\n" + "=" * 66)
    say("GRAPH VERIFICATION (LLM-as-judge, sampled -- report, not a gate)")
    say("=" * 66)
    c = report["correctness"]
    say(f"  Correctness (faithfulness): {pct(c['point'])} [95% CI {pct(c['ci95'][0])}-{pct(c['ci95'][1])}]  "
        f"({c['supported']}/{c['judged']} triples supported)")
    if c["no_source"] or c["no_verdict"]:
        say(f"  Not judged: {c['no_source']} without source text in {cfg.CACHE_DIR}, {c['no_verdict']} without a verdict")
    v = report["coverage"]
    say(f"  Coverage (completeness):    {pct(v['point'])} [95% CI {pct(v['ci95'][0])}-{pct(v['ci95'][1])}]  "
        f"({v['captured']}/{v['of_total']} facts captured)")
    say(f"  Sampled tickers: {report['sampled_tickers']}")
    for tk, s in sorted(report["per_ticker_correctness"].items()):
        r = s["supported"] / s["judged"] if s["judged"] else None
        say(f"    {tk:8s} {pct(r)}  ({s['supported']}/{s['judged']})")


def report_judge_human_agreement(labels=None):
    labels = HUMAN_JUDGE_VALIDATION if labels is None else labels
    if not labels:
        say("\n[judge validation] no hand labels yet -- label ~25 of the judge's verdicts to report agreement.")
        return None
    agree = sum(1 for jv, hv in labels if jv == hv)
    p, lo, hi = wilson(agree, len(labels))
    say(f"\n[judge validation] judge agrees with human on {agree}/{len(labels)} = {p*100:.1f}% [95% CI {lo*100:.1f}-{hi*100:.1f}%]")
    return p


def verify():
    """Sampled LLM-as-judge check of the extracted triples (needs the case store)."""
    from ..checkpoint import checkpoint
    from ..runtime import warn
    from ..utils import reseed
    try:
        reseed()
        with Stage("Graph verification (sampled LLM-as-judge)"):
            report = verify_graph(STATE.case_store)
        print_verification_report(report)
        report_judge_human_agreement()
        checkpoint("verify")
    except Exception as e:
        warn(f"[verify] skipped -- {type(e).__name__}: {str(e)[:160]}  (check JUDGE_MODEL is a live OpenRouter slug)")
