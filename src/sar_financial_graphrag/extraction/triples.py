"""Triple extraction in the compact ``T|PREDICATE|object|label|k=v;...`` format.

The subject is always the company ticker; role, file_date and chunk_id are stamped from known
values, never taken from the model. Truncated chunks are split in half and re-extracted at the
same budget (split-and-retry) so tail triples are never silently dropped.
"""
from __future__ import annotations

import re

from .. import config as cfg
from ..cache import cache_get, cache_set
from ..graph.taxonomy import ACTION_TAXONOMY
from ..llm import or_chat
from ..runtime import log_only
from ..sec.filings import format_company_metadata
from .chunking import chunk_document_two_stage, number_lines
from .pronouns import resolve_pronouns

TRIPLE_RECORD_PREFIX = "T|"
TRIPLE_END_MARKER = "<END>"

# Final prompt as used by the notebook after its 6e (period_end / change_pct / vs) and 6f
# (action_type) amendments. Cached extractions made with the earlier prompt are reused as-is.
TRIPLE_EXTRACTION_SYSTEM_PROMPT = f'''You are a knowledge graph extraction engine. The graph connects COMPANIES to the METRICS and things they report. The subject of every triple is ALWAYS the company (its ticker, given in the company context); you extract the metric/thing it relates to and the details.

Emit ONE triple per line, pipe-delimited, exactly 4 fields plus an attributes field:
{TRIPLE_RECORD_PREFIX}PREDICATE|object_name|object_label|key=value;key=value
After the last triple, output a line containing only: {TRIPLE_END_MARKER}
No prose, no JSON, no markdown -- only {TRIPLE_RECORD_PREFIX} lines then {TRIPLE_END_MARKER}.

- PREDICATE: ALL_CAPS verb phrase from the text (REACHED, GREW_AT, EXPANDED_INTO).
- object_name: the metric or thing (e.g. us-gaap_NetInterestIncome, "new branch network").
  NEVER put a numeric value as the object -- the value goes in the attributes field.
  A metric's reporting period is NEVER part of its name -- it goes in attributes
  (reference_year=2024), never appended to object_name.
- object_label: a specific PascalCase noun (Metric, Segment, Market), never generic.
- attributes: semicolon-separated key=value pairs. Use: label=<REL_CATEGORY> (e.g.
  FINANCIAL_METRIC), value=<number if the fact is a reported figure>,
  reference_year=<year the figure is for>, period_end=<YYYY-MM-DD when the text says 'as of DATE' or 'ended DATE'>, change_pct=<signed percent when the text states a change, e.g. -3.5>, vs=<what it is compared with, e.g. 'prior-year quarter'>. Omit value/reference_year for non-numeric facts.
  (The company ticker, the situation/action role, and the source file date + chunk id are
  added automatically -- do NOT emit them.)

EXAMPLE (company context says ticker: ACA)
[0001] Net Interest Income was 653615000.0, as of 2024-12-31 (FY).
{TRIPLE_RECORD_PREFIX}REACHED|us-gaap_NetInterestIncome|Metric|label=FINANCIAL_METRIC;value=653615000.0;reference_year=2024
{TRIPLE_END_MARKER}
- For ACTION facts (decisions or moves the company made) also emit action_type=<one of: {", ".join(ACTION_TAXONOMY)}, OTHER_ACTION>.'''


def parse_compact_triples(response, ticker, role, file_date, chunk_id):
    """Parse ``T|PREDICATE|object_name|object_label|k=v;...`` into ticker-subject triples:
    {subject:{name:ticker,label:"Ticker"}, predicate, object:{name,label}, properties:{...}}.
    Numeric values live in properties["value"]; a bare-number object is rejected."""
    triples, skipped = [], 0
    for raw in response.splitlines():
        line = raw.strip()
        if not line.startswith(TRIPLE_RECORD_PREFIX):
            continue
        fields = [f.strip() for f in line[len(TRIPLE_RECORD_PREFIX):].split("|")]
        if len(fields) < 3:
            skipped += 1
            continue
        pred, o_name, o_label = fields[0], fields[1], fields[2]
        attrs_field = fields[3] if len(fields) > 3 else ""
        if ";" in o_label:   # small models often write "Metric;label=...;value=..." in one field
            o_label, merged = (x.strip() for x in o_label.split(";", 1))
            attrs_field = f"{merged};{attrs_field}"
        if not pred or not o_name:
            skipped += 1
            continue
        o_name = re.sub(r"\s+Value$", "", o_name)
        if re.fullmatch(r"[-+]?[\d,.]+(e[-+]?\d+)?", o_name, re.I):
            skipped += 1
            continue
        props = {}
        for pair in attrs_field.split(";"):
            if "=" in pair:
                k, v = pair.split("=", 1)
                if k.strip():
                    props[k.strip()] = v.strip()
        props["role"] = role
        props["file_date"] = str(file_date)
        props["chunk_id"] = chunk_id
        triples.append({
            "subject": {"name": ticker, "label": "Ticker"},
            "predicate": pred,
            "object": {"name": o_name, "label": o_label or "Entity"},
            "properties": props,
        })
    if skipped:
        log_only(f"      ({skipped} malformed record line(s) skipped)")
    return triples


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


_TAG_NAME = re.compile(r"[a-z][\w-]*[_:][A-Z]\w+$")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _words(text):
    return re.findall(r"[a-z]{3,}", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", str(text)).lower())


def _significant(num):
    """'653,615,000.0', '653.615' -> '653615': the same figure in any unit."""
    s = num.replace(",", "")
    return (s.rstrip("0").replace(".", "") if "." in s else s).strip("0")


def is_supported(triple, chunk_text):
    """The string-level support test (proposal, "Hallucination Control"): False if the entity has no lexical
    support in the chunk it was extracted from, or its value's digits don't occur there. An XBRL tag must
    occur as written; other names need one of their words, because the extractor may paraphrase."""
    name = triple["object"]["name"]
    if _TAG_NAME.match(name):
        if name.lower() not in chunk_text.lower():
            return False
    elif words := _words(name):
        have = {w[:4] for w in _words(chunk_text)}
        if not any(w[:4] in have for w in words):
            return False
    value = _NUMBER.search(str(triple["properties"].get("value") or ""))
    return value is None or _significant(value.group()) in {_significant(n) for n in _NUMBER.findall(chunk_text)}


def _extract_chunk_content(content, ctx, ticker, role, file_date, chunk_id, budget=None, depth=0, max_depth=6):
    """Extract one piece of text; on truncation split it in half by lines and recurse at the
    same budget. If it can't split further, accept the partial result and log it loudly."""
    if budget is None:
        budget = min(cfg.EXTRACT_MAX_TOKENS_START, cfg.EXTRACT_MAX_TOKENS_CEILING)
    if not content.strip():
        return []
    numbered, _ = number_lines(content)
    user = f"COMPANY CONTEXT:\n{ctx}\n\nNUMBERED SOURCE (chunk {chunk_id}):\n{numbered}"
    resp, finish = or_chat(TRIPLE_EXTRACTION_SYSTEM_PROMPT, user, category="extract", max_tokens=budget)
    if finish != "length":
        return parse_compact_triples(resp, ticker, role, file_date, chunk_id)
    lines = content.split("\n")
    if len(lines) <= 1 or depth >= max_depth:
        log_only(f"      chunk {chunk_id} truncated and cannot split further (lines={len(lines)}, depth={depth}) "
                 "-- accepting PARTIAL (some triples lost)")
        return parse_compact_triples(resp, ticker, role, file_date, chunk_id)
    mid = len(lines) // 2
    log_only(f"      chunk {chunk_id} truncated at budget={budget} -- splitting {len(lines)} lines into "
             f"{mid}+{len(lines)-mid} and recursing (depth {depth+1})")
    out = []
    for part in ("\n".join(lines[:mid]), "\n".join(lines[mid:])):
        out += _extract_chunk_content(part, ctx, ticker, role, file_date, chunk_id,
                                      budget=budget, depth=depth + 1, max_depth=max_depth)
    return out


def extract_filing(text, role, company_metadata, cache_key=None):
    """Triples of ONE filing's text, cached per filing: (triples, chunks as the extractor saw them, n_extracted).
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
        got = _extract_chunk_content(ch["content"], ctx, ticker, role, None, ch["chunk_id"])
        n_extracted += len(got)
        kept.extend(tr for tr in got if is_supported(tr, ch["content"]))
    log_only(f"    {role}: {len(kept)} triple(s) from {len(chunks)} chunk(s); {n_extracted - len(kept)} rejected by the support test")
    if cache_key is not None:
        cache_set(cache_key, {"triples": kept, "chunks": chunks, "extracted": n_extracted})
    return kept, chunks, n_extracted


def extract_triples(filings, role, company_metadata, file_date, cache_key=None):
    """One case's triples from its filings, [(cache key or None, text)]. ``file_date`` is the case's T-1 and
    chunk ids run through the case. With ``cache_key``, what the extractor read and rejected is kept for the checks."""
    triples, chunks, n_extracted, n_kept = [], [], 0, 0
    for key, text in filings:
        got, chs, n = extract_filing(text, role, company_metadata, cache_key=key)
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
