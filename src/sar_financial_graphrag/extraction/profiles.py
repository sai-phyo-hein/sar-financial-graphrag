"""DeFine-style factor profiles, for the analogical baseline arm.

Reference: Y. Hu, X. Wang, W. Yao, Y. Lu, D. Zhang, H. Foroosh, D. Yu and F. Liu, "DeFine: Decision-making
with analogical reasoning over factor profiles," Findings of the Association for Computational
Linguistics: ACL 2025, pp. 4587-4603, doi:10.18653/v1/2025.findings-acl.238 (arXiv:2410.01772).

As in the paper, each case is summarised into a profile over named factors; for every factor the model
rates each outcome with a verbal likelihood (very unlikely ... very likely, mapped to 1..6) and the
ratings are normalised per factor, so a factor is a small probability distribution (a direction with a
confidence). Analogues are the resolved cases whose profiles have the least KL divergence
D_KL(P || Q) = sum_i sum_j P(O_ij) log(P(O_ij) / Q(O_ij)) from the target's profile P, K = 5.
Outcome sets follow the paper: company-specific and macroeconomic factors have two outcomes
(positive-outlook, unknown-or-uncertain); historical metrics have three (bullish, stable, bearish).

Factors: the proposal uses eight, so eight of the paper's fifteen (Table 1), under the paper's names,
are kept -- the ones a 10-Q / 10-K can support:
  Economic Health; Mergers and Major Acquisitions; Regulatory Changes and Legal Issues; Financial
  Health; Company Growth; Company Product Launches; Supply Chain; Historical Revenue.
Dropped: Market Sentiment and Investor Psychology and Historical Stock Prices (about investors and
the share price, which the filings and this pipeline don't carry); Political Events and Government
Policies, Natural Disasters and Black Swan Events, and Geopolitical Issues (macro events filings
seldom discuss firm-specifically; what they do say is covered by Economic Health and Regulatory
Changes); Technological Innovation (largely overlaps Company Product Launches in small-cap filings);
Historical EPS (the target is revenue, and Historical Revenue carries that signal).

Adaptations: the input is the case's pre-T disclosure facts (situation and action triples, never
result facts) without role headers, instead of an earnings-call transcript; output is one pipe-
delimited line per factor instead of JSON; the factor descriptions are ours (the paper's prompt
template shows only placeholders). Profiles are built once per case at build time and cached.
"""
from __future__ import annotations

import hashlib
import math
import re

from .. import config as cfg
from ..cache import cache_get, cache_set, case_key
from ..llm import or_chat
from ..runtime import log_only
from ..utils import as_date

_COMPANY = ("positive-outlook", "unknown-or-uncertain")
_HISTORICAL = ("bullish", "stable", "bearish")
# name -> (outcomes, short description used in the prompt)
FACTOR_SPEC = {
    "Economic Health": (_COMPANY, "the economy and end markets the company sells into"),
    "Mergers and Major Acquisitions": (_COMPANY, "acquisitions, mergers, divestitures and their integration"),
    "Regulatory Changes and Legal Issues": (_COMPANY, "regulation, rate cases, litigation and legal matters"),
    "Financial Health": (_COMPANY, "liquidity, leverage, margins and cash flow"),
    "Company Growth": (_COMPANY, "customers, volumes, backlog, new markets and expansion"),
    "Company Product Launches": (_COMPANY, "new products, services and offerings"),
    "Supply Chain": (_COMPANY, "suppliers, input costs, inventory and logistics"),
    "Historical Revenue": (_HISTORICAL, "the recent trajectory of reported revenue"),
}
FACTORS = tuple(FACTOR_SPEC)
LIKELIHOOD = {"very unlikely": 1, "unlikely": 2, "somewhat unlikely": 3, "somewhat likely": 4, "likely": 5, "very likely": 6}
PROFILE_VERSION = 5

PROFILE_SYSTEM_PROMPT = (
    "You are a financial analyst. You read the disclosed facts of one company for one filing window and "
    "assess eight factors that bear on its revenue outlook.\n"
    "For EVERY factor rate the likelihood of EACH of its outcomes using exactly one of these phrases: "
    "very unlikely, unlikely, somewhat unlikely, somewhat likely, likely, very likely. Then give a "
    "one-sentence summary that cites the relevant figures from the facts (or says the facts do not mention it).\n"
    "Output exactly one line per factor, in this order, and nothing else:\n"
    "FACTOR|<factor name>|<outcome>=<phrase>|<outcome>=<phrase>[|<outcome>=<phrase>]|<summary>\n"
    "Factors (outcomes in braces):\n"
    + "\n".join(f"- {f}: {d} {{{', '.join(o)}}}" for f, (o, d) in FACTOR_SPEC.items())
)


def outcomes(factor):
    return FACTOR_SPEC[factor][0]


def profile_input(triples):
    """Pre-T facts only: result-role triples are dropped, and no role headers are added."""
    from ..sec.statements import cap_text
    from .triples import serialize_triples
    metrics, other = {}, []
    keep = [t for t in triples if (t.get("properties", {}).get("role") or "") != "result"]
    for t in keep:
        p = t["properties"]
        if p.get("source") != "statement":
            other.append(t)
            continue
        length = {"annual": " FY", "quarterly": " Q"}.get(p.get("period_type"), "")
        value = f"{p['value']:.0f}" if float(p["value"]).is_integer() else str(p["value"])
        yoy = f" ({p['yoy_pct']:+}% YoY)" if p.get("yoy_pct") is not None else ""
        metrics.setdefault(t["object"]["name"], []).append((str(p.get("period_end")), length, value, yoy))
    # one line per metric: the same facts as one line per figure, in about a third of the tokens
    lines = [f"{m}: " + "; ".join(f"{d}{k} = {v}{y}" for d, k, v, y in sorted(set(fs))) for m, fs in metrics.items()]
    # actions first, so that the cap only drops other facts from the text, oldest filing first
    other.sort(key=lambda t: t["properties"].get("role") != "action")
    said = "\n".join(dict.fromkeys(serialize_triples(other).split("\n")))
    return "\n".join([*lines, cap_text(said, cfg.MAX_CONTEXT_CHARS)]).strip()


def _key(x):
    return re.sub(r"[^a-z]", "", str(x).lower())


def _likelihood(phrase):
    p = re.sub(r"[^a-z ]", "", str(phrase or "").lower()).strip()
    return LIKELIHOOD.get(p)


def parse_profile(text):
    """Model output -> {factor: {"p": {outcome: prob}, "summary": str}}. A factor that is missing or
    unparseable gets the uniform distribution over its outcomes (no information) and an empty summary. A line may lack the
    word FACTOR, be numbered, or use ":" for "="; what is read must still be one of the asked outcomes and phrases."""
    by_key = {_key(f): f for f in FACTORS}
    out = {}
    for raw in (text or "").splitlines():
        fields = [x.strip(" *`") for x in re.sub(r"^[\s\-*`\d.)]+", "", raw).split("|")]
        if _key(fields[0]) == "factor":
            fields = fields[1:]
        fields[0] = re.sub(r"^factor\s*:?\s*", "", fields[0], flags=re.I)
        if len(fields) < 3:
            continue
        name = by_key.get(_key(fields[0]))
        if name is None or name in out:
            continue
        want = {_key(o): o for o in outcomes(name)}
        scores, summary = {}, ""
        for fld in fields[1:]:
            m = re.match(r"([\w -]+?)\s*[=:]\s*(.*)", fld)
            if m and _key(m.group(1)) in want:
                scores[want[_key(m.group(1))]] = _likelihood(m.group(2))
            elif fld:                      # a summary may itself hold "=": "summary=revenue = 110"
                summary = re.sub(r"^summary\s*[=:]\s*", "", fld, flags=re.I)
        if any(scores.get(o) is None for o in outcomes(name)):
            continue
        tot = sum(scores[o] for o in outcomes(name))
        out[name] = {"p": {o: scores[o] / tot for o in outcomes(name)}, "summary": summary}
    for f in FACTORS:
        out.setdefault(f, {"p": {o: 1 / len(outcomes(f)) for o in outcomes(f)}, "summary": ""})
    return out


def blank_factors(prof):
    """The factors the model gave no usable line for: uniform and without a summary."""
    return [f for f in FACTORS if not prof[f]["summary"] and max(prof[f]["p"].values()) <= 1 / len(outcomes(f)) + 1e-9]


def build_profile(ticker, situation_date, triples, chat=None):
    """Factor profile of one case (cached per case and the facts it is made from)."""
    facts = profile_input(triples)
    seen = hashlib.sha256(facts.encode()).hexdigest()[:12]            # other facts, other profile
    key = case_key(ticker, as_date(situation_date), f"profile{PROFILE_VERSION}_{seen}")
    hit = cache_get(key)
    if hit is not None:
        return hit
    chat = chat or or_chat
    resp, _ = chat(PROFILE_SYSTEM_PROMPT, f"COMPANY: {ticker}\nFACTS:\n{facts}", category="profile", max_tokens=1200)
    prof = parse_profile(resp)
    missing = blank_factors(prof)
    if missing:                            # a blank profile matches other blank ones, whatever the companies: ask once more
        again, _ = chat(PROFILE_SYSTEM_PROMPT, f"COMPANY: {ticker}\nFACTS:\n{facts}\n\nWrite the FACTOR| lines, in the format above, for: "
                        + "; ".join(missing), category="profile", max_tokens=1200)
        second = parse_profile(again)
        prof.update({f: second[f] for f in missing})
        missing = blank_factors(prof)
    if missing:
        log_only(f"    {ticker} {situation_date}: {len(missing)} of {len(FACTORS)} factors blank after two tries; the model wrote: {str(resp)[:300]!r}")
    cache_set(key, prof)
    return prof


def kl_divergence(p, q, eps=1e-6):
    """DeFine's profile distance: sum over factors and outcomes of P log(P / Q); target is P."""
    d = 0.0
    for f in FACTORS:
        for o in outcomes(f):
            a = max(p[f]["p"][o], eps)
            b = max(q[f]["p"][o], eps)
            d += a * math.log(a / b)
    return d


def direction(dist):
    """(most likely outcome, its probability) for one factor."""
    o = max(dist["p"], key=lambda k: dist["p"][k])
    return o, dist["p"][o]
