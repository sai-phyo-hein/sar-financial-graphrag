"""Extraction of qualitative facts from MD&A: ``A|`` actions and ``F|`` other facts, each with a quote.

The subject is always the company ticker; file_date and chunk_id are stamped from known values, and
every record is checked against its quote (``checked``). Truncated chunks are split in half and re-extracted at the
same budget (split-and-retry) so tail triples are never silently dropped.
"""
from __future__ import annotations

import re

from .. import config as cfg
from ..cache import cache_get, cache_set
from ..graph.taxonomy import _ACTION_RX, ACTION_TAXONOMY, classify_action
from ..llm import or_chat
from ..runtime import log_only
from ..sec.filings import format_company_metadata
from .chunking import chunk_document_two_stage, number_lines
from .pronouns import resolve_pronouns

TRIPLE_END_MARKER = "<END>"

# The extractor reads MD&A only (the statements are parsed exactly). It separates what the company DID from what it
# describes, and must quote the words that say so: a small model copies the prompt's examples onto everything unless
# each record can be checked. The first trials' prompt had one example, a metric; 52% of the "actions" were
# EXPANDED_INTO, on things like "forward-looking statements" and dates.
MDA_EXTRACTION_SYSTEM_PROMPT = f"""You read one passage of a company's MD&A (its report to investors) and list what it says, one record per line.

Two kinds of record:
A|TYPE|VERB|OBJECT|LABEL|QUOTE    something the company DID or DECIDED to do
F|KIND|VERB|OBJECT|LABEL|QUOTE    any other business fact: what drove a result, a segment, a market, a product

- TYPE is one of: {", ".join(ACTION_TAXONOMY)}, OTHER_ACTION.
- KIND is one of: DRIVER, SEGMENT, MARKET, PRODUCT.
- VERB is the verb the passage itself uses, in capitals.
- OBJECT is a short name for what was acted on or described. Never a number, a date or a whole sentence.
- LABEL is one PascalCase noun for the object, such as Company, Facility, Product, Market, Segment, Driver.
- QUOTE is the 5 to 25 consecutive words of the passage that state it, copied exactly.

A rise or fall in sales, costs or profit is NOT an action: its cause is an F record. What may, could or might happen is
neither. Disclaimers, accounting policies, definitions, tables and headings give no records. Many passages give none:
then output only {TRIPLE_END_MARKER}.
After the last record output a line with only {TRIPLE_END_MARKER}. No other text.

EXAMPLE PASSAGE
[0001] In March we completed the purchase of Orbit Labs and closed two warehouses in Ohio.
[0002] Segment sales fell 4% because of lower demand from hospitals. Weather could reduce sales further.
EXAMPLE OUTPUT
A|ACQUISITION|COMPLETED|Orbit Labs|Company|we completed the purchase of Orbit Labs
A|CAPACITY_REDUCTION|CLOSED|Ohio warehouses|Facility|closed two warehouses in Ohio
F|DRIVER|FELL|lower hospital demand|Driver|Segment sales fell 4% because of lower demand from hospitals
{TRIPLE_END_MARKER}"""

FACT_KINDS = ("DRIVER", "SEGMENT", "MARKET", "PRODUCT")
_NOT_AN_OBJECT = re.compile(
    r"[-+$(]*[\d,.]+(e[-+]?\d+)?[%)]*"
    r"|(the |our |its )?(company|business(es)?|operations?|results?( of operations)?|statements?|filing|report)"
    r"|((january|february|march|april|may|june|july|august|september|october|november|december)\b[\s\d,]*)"
    r"|(fiscal )?(year|quarter)?\s*(19|20)\d\d([-/]\d+)*", re.I)
_BOILERPLATE = re.compile(r"forward-looking|no assurance|differ materially|risk factors?\b"
                          r"|fair value|\bestimat(?:e|es|ing|ion)\b|accounting (?:for|polic|standard|and)|(?:assets|liabilities) (?:acquired|assumed)"
                          r"|(?:acquired|assumed) (?:net |intangible )*(?:assets|liabilities)", re.I)
_HYPOTHETICAL = re.compile(r"\b(?:may|might|could|would|if (?:we|the)|(?:in)?ability to|failure to|risks? (?:of|that|related|associated))\b", re.I)
# verbs that report a result or a state, not a decision
_OUTCOME_VERB = re.compile(r"(?:increas|decreas|declin|grew|grow|rose|ris(?:e|ing)|fell|fall|improv|total|compar|driv|attribut|result|reflect|impact|"
                           r"affect|report|includ|compris|consist|operat|provid|offer|serv|contain|expect|believ|remain|represent)|"
                           r"(?:is|are|was|were|has|have|had|be|been|due|use[sd]?|monitors?|recogni[sz]ed?|generated?)\b", re.I)


def _tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def quote_is_in(quote, chunk_text, share=0.8):
    """True if ``quote`` is a passage of the chunk: at least four words, and ``share`` of its three-word
    sequences occur there (a small model drops or changes a word now and then)."""
    q, src = _tokens(quote), _tokens(chunk_text)
    if len(q) < 4:
        return False
    have = set(zip(src, src[1:], src[2:]))
    grams = list(zip(q, q[1:], q[2:]))
    return sum(g in have for g in grams) >= share * len(grams)


def parse_records(response, ticker, chunk_id):
    """``A|TYPE|VERB|object|label|quote`` and ``F|KIND|...`` lines -> unchecked ticker-subject triples."""
    triples, skipped = [], 0
    for line in map(str.strip, response.splitlines()):
        if not line.startswith(("A|", "F|")):
            continue
        kind, category, verb, name, label, quote = ([f.strip() for f in line.split("|", 5)] + [""] * 6)[:6]
        verb = re.sub(r"[^A-Z]+", "_", verb.upper()).strip("_")
        if not verb or not name or not quote:
            skipped += 1
            continue
        category = re.sub(r"[^A-Z]+", "_", category.upper()).strip("_")
        triples.append({
            "subject": {"name": ticker, "label": "Ticker"}, "predicate": verb,
            "object": {"name": name, "label": label or "Entity"},
            "properties": {"role": "action" if kind == "A" else "situation", "category": category,
                           "quote": quote.strip("\"'\u201c\u201d ")[:300], "chunk_id": chunk_id},
        })
    if skipped:
        log_only(f"      ({skipped} malformed record line(s) skipped)")
    return triples


def checked(triple, chunk_text):
    """The support test for one record (proposal, "Hallucination Control"): the triple as the text supports it,
    or None. No model is asked. The quote must be in the chunk and must name the object; what may happen is not a
    fact; the verb must be the quote's; an action's type must be recognisable in the quote, else it is
    OTHER_ACTION; and a record that only reports a result or a state is a situation fact, not an action."""
    p, name = triple["properties"], triple["object"]["name"]
    quote = p["quote"]
    if (_NOT_AN_OBJECT.fullmatch(name) or not quote_is_in(quote, chunk_text) or _BOILERPLATE.search(f"{name} {quote}")
            or _HYPOTHETICAL.search(quote)):
        return None
    said = {w[:4] for w in _words(quote)}
    if not any(w[:4] in said for w in _words(name)):
        return None
    verb, atype = triple["predicate"], None
    verb_said = _tokens(verb.replace("_", " "))[0] in _tokens(quote)      # as written: "expand our presence" is not EXPANDED
    if p["role"] == "action":
        claimed = p["category"]
        atype = claimed if claimed in ACTION_TAXONOMY and _ACTION_RX[claimed].search(quote) else classify_action("", quote)
        if not verb_said:                       # e.g. a verb copied from the prompt: take the quote's own words
            m = None if atype == "OTHER_ACTION" else _ACTION_RX[atype].search(quote)
            words = _tokens(m.group(0) + re.match(r"\w*", quote[m.end():]).group(0)) if m else []
            if not any(w.endswith("ed") or w in ("sold", "bought", "withdrew") for w in words):
                return None                     # "trade tariffs" or "our acquisition of X" says nothing was done now
            verb = "_".join(words[:3]).upper()
        elif _OUTCOME_VERB.match(verb.replace("_", " ")):
            atype = classify_action(verb, name)   # "INCREASED | prices" is a decision, "INCREASED | net sales" is not
            atype = None if atype == "OTHER_ACTION" else atype
    elif not verb_said:
        verb = "CITES"
    props = {"role": "action" if atype else "situation", "quote": quote, "chunk_id": p["chunk_id"]}
    if atype:
        props["action_type"] = atype
    else:
        props["category"] = p["category"] if p["category"] in FACT_KINDS else "DRIVER"
    return {**triple, "predicate": verb, "properties": props}


def deduplicate_triples(triples):
    """Exact-duplicate collapse on (subject, predicate, object, value, reference_year); ignores
    provenance stamps so the same fact from overlapping chunks collapses to one."""
    keyed = ("value", "reference_year")
    seen, out = set(), []
    for t in triples:
        props = t.get("properties", {})
        key = (t["subject"]["name"], t["predicate"], t["object"]["name"], tuple((k, props.get(k)) for k in keyed))
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def _words(text):
    return re.findall(r"[a-z]{3,}", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(text)).lower())


def _extract_chunk_content(content, ctx, ticker, chunk_id, budget=None, depth=0, max_depth=6):
    """Extract one piece of text; on truncation split it in half by lines and recurse at the
    same budget. If it can't split further, accept the partial result and log it loudly."""
    if budget is None:
        budget = min(cfg.EXTRACT_MAX_TOKENS_START, cfg.EXTRACT_MAX_TOKENS_CEILING)
    if not content.strip():
        return []
    numbered, _ = number_lines(content)
    user = f"COMPANY CONTEXT:\n{ctx}\n\nNUMBERED SOURCE (chunk {chunk_id}):\n{numbered}"
    resp, finish = or_chat(MDA_EXTRACTION_SYSTEM_PROMPT, user, category="extract", max_tokens=budget)
    if finish != "length":
        return parse_records(resp, ticker, chunk_id)
    lines = content.split("\n")
    if len(lines) <= 1 or depth >= max_depth:
        log_only(f"      chunk {chunk_id} truncated and cannot split further (lines={len(lines)}, depth={depth}) "
                 "-- accepting PARTIAL (some triples lost)")
        return parse_records(resp, ticker, chunk_id)
    mid = len(lines) // 2
    log_only(f"      chunk {chunk_id} truncated at budget={budget} -- splitting {len(lines)} lines into "
             f"{mid}+{len(lines)-mid} and recursing (depth {depth+1})")
    out = []
    for part in ("\n".join(lines[:mid]), "\n".join(lines[mid:])):
        out += _extract_chunk_content(part, ctx, ticker, chunk_id,
                                      budget=budget, depth=depth + 1, max_depth=max_depth)
    return out


def extract_filing(text, company_metadata, cache_key=None):
    """Checked triples of ONE filing's MD&A, cached per filing: (triples, chunks as the extractor saw them, n_extracted).
    The text is split once; the text arm stores the same chunks unresolved. Coreference is resolved over the
    whole text, because an antecedent can sit in a different chunk than its pronoun."""
    if not text or not text.strip():
        return [], [], 0
    if cache_key is not None:
        hit = cache_get(cache_key)
        if hit is not None:
            return hit["triples"], hit["chunks"], hit["extracted"]
    raw = chunk_document_two_stage(text, cache_key=f"{cache_key}_chunks" if cache_key else None)
    lines = resolve_pronouns("\n".join(c["content"] for c in raw), company_metadata,
                             cache_key=f"{cache_key}_resolved" if cache_key else None).split("\n")
    chunks, pos = [], 0
    for c in raw:                                   # edits stay within a line, so line counts give the chunks back
        n = c["content"].count("\n") + 1
        chunks.append({"chunk_id": c["chunk_id"], "content": "\n".join(lines[pos:pos + n])})
        pos += n
    ctx, ticker = format_company_metadata(company_metadata), company_metadata.get("ticker", "UNKNOWN")
    kept, n_extracted = [], 0
    for ch in chunks:
        got = _extract_chunk_content(ch["content"], ctx, ticker, ch["chunk_id"])
        n_extracted += len(got)
        kept.extend(tr for tr in (checked(g, ch["content"]) for g in got) if tr)
    log_only(f"    MD&A: {len(kept)} triple(s) from {len(chunks)} chunk(s); {n_extracted - len(kept)} rejected by the support test")
    if cache_key is not None:
        cache_set(cache_key, {"triples": kept, "chunks": chunks, "extracted": n_extracted})
    return kept, chunks, n_extracted


def extract_triples(filings, company_metadata, file_date, cache_key=None):
    """One case's triples from its filings, [(cache key or None, text)]. ``file_date`` is the case's T-1 and
    chunk ids run through the case. With ``cache_key``, what the extractor read and rejected is kept for the checks."""
    triples, chunks, n_extracted, n_kept = [], [], 0, 0
    for key, text in filings:
        got, chs, n = extract_filing(text, company_metadata, cache_key=key)
        base = len(chunks)
        ids = {c["chunk_id"]: base + i for i, c in enumerate(chs, 1)}
        chunks += [{**c, "chunk_id": ids[c["chunk_id"]]} for c in chs]
        triples += [{**t, "properties": {**t["properties"], "file_date": str(file_date), "chunk_id": ids[t["properties"]["chunk_id"]]}}
                    for t in got]
        n_extracted, n_kept = n_extracted + n, n_kept + len(got)
    if cache_key is not None:
        cache_set(f"{cache_key}_chunks", chunks)
        cache_set(f"{cache_key}_support", {"extracted": n_extracted, "rejected": n_extracted - n_kept})
    return deduplicate_triples(triples)


def serialize_triples(triples):
    out = []
    for t in triples:
        line = f"{t['subject']['name']} {t['predicate']} {t['object']['name']}"
        props = t.get("properties", {})
        # a case spans four quarters, so the year alone does not say which period a figure is for
        when = "period_end" if props.get("period_end") else "reference_year"
        shown = {k: props[k] for k in ("value", when, "period_type", "yoy_pct") if props.get(k) not in (None, "", "unknown")}
        if shown:
            line += " (" + "; ".join(f"{k}={v}" for k, v in shown.items()) + ")"
        out.append(line)
    return "\n".join(out)


def build_case_text(situation_triples, action_triples):
    """The retrieval text, embedded once per case (identical for every arm). Each half has its own cap, so a
    long situation can't push the actions out."""
    cap = cfg.MAX_CONTEXT_CHARS // 2 - 20
    return ("SITUATION:\n" + serialize_triples(situation_triples)[:cap]
            + "\n\nACTION:\n" + serialize_triples(action_triples)[:cap])
