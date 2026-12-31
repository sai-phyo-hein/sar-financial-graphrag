"""Extraction of qualitative facts from MD&A: ``A|`` actions and ``F|`` other facts, each with a quote.

The subject is always the company ticker; file_date and chunk_id are stamped from known values, and
every record is checked against its quote (``checked``). Truncated chunks are split in half and re-extracted at the
same budget (split-and-retry) so tail triples are never silently dropped.
"""
from __future__ import annotations

import re
from collections import Counter

from .. import config as cfg
from ..cache import cache_get, cache_set
from ..graph.taxonomy import _ACTION_RX, ACTION_TAXONOMY, classify_action, corrected_type, finer_type
from ..llm import or_chat
from ..runtime import log_only, parallel_map
from ..sec.filings import format_company_metadata
from .chunking import MIN_CHUNK_CHARS, chunk_document_two_stage, number_lines
from .pronouns import overgrown, resolve_pronouns

TRIPLE_END_MARKER = "<END>"

MAX_FACTS_PER_PASSAGE = 8      # a small model otherwise lists every noun phrase of a long passage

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
neither. List every A record, but at most {MAX_FACTS_PER_PASSAGE} F records: the ones that say most about the business. Disclaimers, accounting policies, definitions, tables and headings give no records. Many passages give none:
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
_BOILERPLATE = re.compile(r"\bASU\b|\bFASB\b|is (?:calculated|defined|computed|determined) (?:as|by)|forward-looking|no assurance|differ materially|risk factors?\b"
                          r"|fair value|\bestimat(?:e|es|ing|ion)\b|accounting (?:for|polic|standard|and)|(?:assets|liabilities) (?:acquired|assumed)"
                          r"|(?:acquired|assumed) (?:net |intangible )*(?:assets|liabilities)", re.I)
# the sentence explains a result, or states a standing aim: no decision in it is news of this filing
_EXPLAINS_OR_AIMS = re.compile(r"\b(?:increase|decrease)\b.{0,60}?\b(?:was|is|were|are)\b|primarily (?:due|related)|step-up|amortization|intangible asset|portfolio of|"
                               r"cost of product|continues? to|strategy is|\bis (?:currently )?approved (?:in|for|to)\b|shareholder value|return cash", re.I)
_OWN = re.compile(r"\b(?:we|our|us|company|registrant|subsidiary|board)\b", re.I)
_HYPOTHETICAL = re.compile(r"\b(?:(?-i:may)|whether|might|could|would|if (?:we|the)|(?:in)?ability to|failure to|risks? (?:of|that|related|associated))\b", re.I)
# An action is something decided or done, so its verb must be one of these. Any other verb ("related", "calculated",
# "exposed") describes a result or a state: the record is kept as a situation fact.
_DECISION_VERB = re.compile(
    r"(?:acquir|purchas|bought|buy|merg|complet|clos|sold|sell|divest|dispos|exit|discontinu|ceas|terminat|wind|suspend|withdr|"
    r"open|propos|launch|introduc|releas|unveil|roll|enter|expand|extend|relocat|consolidat|restructur|reorgani|streamlin|eliminat|"
    r"redirect|reallocat|shift|transition|migrat|convert|upgrad|moderni|invest|build|built|construct|develop|licens|sign|award|won|"
    r"partner|collaborat|agreed|agree|announc|declar|approv|authori|adopt|implement|initiat|begin|began|begun|start|commenc|"
    r"execut|appoint|hir|nam|promot|issu|repurchas|redemption|refinanc|borrow|repaid|repay|redeem|amend|settl|fil|submit|rais|lower|cut|"
    r"reduc|increas|pric|establish|form|join|integrat|replac|reposition)\w*$")
_AUXILIARY = {"we", "have", "has", "had", "will", "to", "be", "been", "is", "are", "was", "were", "also", "recently", "successfully"}
# decisions only if their object is one: "INCREASED | prices" is, "INCREASED | net sales" is not
_RISE_OR_FALL = re.compile(r"(?:rais|lower|cut|reduc|increas)\w*$")
_DECIDED_AMOUNT = re.compile(r"pric|dividend|guidance|outlook|store|plant|facilit|branch|capacity|workforce|headcount|position|debt|borrow|loan|credit", re.I)
_BALANCE = re.compile(r"debt|borrow|loan|credit|deposit", re.I)       # "total borrowings increased" is a result
# Done all the time, or no business decision: treasury work, reserves, pay, routine dividends, paperwork
_ROUTINE = re.compile(
    r"\b(?:typically|generally|from time to time|routinely|annually|(?:normal|ordinary) course|as needed|various (?:contractual|agreements|contracts)"
    r"|marketable securities|(?:debt|agency|treasury|sovereign debt) securities|money market|commercial paper|bank deposits|restricted (?:investments|cash)"
    r"|valuation allowance|reserves?|allowances?|discount rate|rates? of return|yield curve|asset allocation|tax returns?|income tax"
    r"|foreign currency (?:gain|loss|forward)|derivative instruments|discontinued operations|treatment duration"
    r"|(?:stock options|restricted (?:stock|shares)|RSUs|stock grants|incentive compensation|bonus)|bylaws|proxy statement"
    r"|(?:not|never) (?:declared|paid|entered|completed)|no (?:cash )?dividends|(?:qualitative|impairment|quantitative) (?:[\w]+ ){0,2}(?:analysis|test|assessment)|assumptions|intercompany|signed into law|began (?:trading|recognizing)"
    r"|judgment|registration statements?|trading plan|policies issued|product mix|mix shift|volume shift|shift in (?:product )?mix|network of|(?:LPU|PSU|FPU|HDU|H Unit|RSU)s?|limited partnership units)\b", re.I)
_PLAIN_DIVIDEND = re.compile(r"\bdividends?\b", re.I)
_DIVIDEND_NEWS = re.compile(r"increas|rais|reduc|cut|suspen|special|initiat|resum|eliminat|first (?:ever )?(?:quarterly )?(?:cash )?dividend|dividend policy", re.I)
# what the company sells, builds or plans in general ("we sell tracking devices"), unless the quote says it is under way or decided
_STANDING = re.compile(r"(?:sell|develop|enter|invest|purchase|build|expand|extend|offer|issue|acquire|open|introduce|establish|file|submit|design|hire)(?:s|es|ing)?$"
                       r"|(?:develop|build|expand|extend|invest)ing$")
_UNDER_WAY = re.compile(r"\b(?:will|plans? to|expects? to|intends? to|agreed|decided|decision|began|begun|started|approved|announced|in the process|are|is|exercised|right to)\b", re.I)
_OTHERS_ACT = re.compile(r"\b(?:regulators?|plaintiffs?|defendants?|administration|governmental authorities|(?:other )?countries|vendors|noteholders|patients|court|department of|utilities|agenc(?:y|ies))\b[^,;]{0,40}$", re.I)
_NOT_DONE = r"\b(?:not|never|n't|no longer)\s+(?:yet\s+|been\s+|declared\s+or\s+)?"      # "we have not repurchased any shares"
_FILING_YEAR = re.compile(r"=== .*? \((\d{4})-\d\d-\d\d\) ===")


def _tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def quote_is_in(quote, chunk_text, share=0.8):
    """True if ``quote`` is a passage of the chunk: at least three words, and ``share`` of its three-word
    sequences occur there (a small model drops or changes a word now and then)."""
    q, src = _tokens(quote), _tokens(chunk_text)
    if len(q) < 4:                       # "acquired Sensor Solutions": only word for word
        return len(q) == 3 and f" {' '.join(q)} " in f" {' '.join(src)} "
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


def _sentence_of(quote, chunk_text):
    """The sentence of the chunk that ``quote`` comes from: it holds the date the model often leaves out."""
    q = set(_tokens(quote))
    return max(re.split(r"(?<=[a-z\d)][.;])\s+(?=[A-Z\u2022])|\n", chunk_text), key=lambda s: len(q & set(_tokens(s))), default="")


def _done_by_another(quote, verb, company):
    """True if the words before ``verb`` name someone else as the one acting: a regulator, a customer, a rival."""
    m = re.search(rf"\b{re.escape(verb)}\b", quote, re.I)
    before = quote[:m.start()] if m else ""
    if not before.strip() or _OWN.search(before) or re.search(r"\b(?:was|were|been|be|is|are)\s+$", before):
        return False
    if _OTHERS_ACT.search(before):
        return True
    words = [w for w in re.findall(r"[A-Za-z][\w'\u2019.-]*", before) if w.lower() not in ("on", "in", "upon", "the", "subsequent", "effective")]
    if {_tokens(w)[0] for w in words} & {w for w in _tokens(company) if len(w) > 3}:
        return False
    return "customers" in before.lower() or any(w[0].isupper() and not _NOT_AN_OBJECT.fullmatch(w) for w in words)


def _names_what_was_acquired(quote):
    """"products acquired from BDSI" describes products; "we acquired from BDSI its products" is the purchase."""
    m = re.search(r"\bacquired from\b", quote, re.I)
    return m is not None and not re.search(r"\b(?:we|company|have|has)\b", quote[:m.start()], re.I)


def _no_decision(quote, name, main, atype):
    """True for what a company does all the time or only describes: "sell tracking devices", "typically invest funds"."""
    if _ROUTINE.search(quote) and atype in ("OTHER_ACTION", "CONTRACT_WIN", "PRICE_DECREASE", "CAPEX_INVESTMENT", "PRODUCT_DISCONTINUE", "PRODUCT_LAUNCH", "PARTNERSHIP"):
        return True
    if atype in ("OTHER_ACTION", "DIVIDEND_CHANGE", "FINANCING") and main.startswith(("declar", "paid", "pay", "announc", "approv")) and _PLAIN_DIVIDEND.search(f"{name} {quote}") and not _DIVIDEND_NEWS.search(quote):
        return True
    return atype == "OTHER_ACTION" and bool(_STANDING.match(main)) and not _UNDER_WAY.search(quote)


def checked(triple, chunk_text, filing_year=None, company=""):
    """The support test for one record (proposal, "Hallucination Control"): (the triple as the text supports it, None)
    or (None, why not). No model is asked. The quote must be in the chunk and must name the object, and what may
    happen is not a fact. An action needs a decision verb that the quote contains; its type must be recognisable in
    the quote. A record is kept as a situation fact if it fails only as an action (also if its type can't be told), was done by someone else, or
    if its sentence explains a result, states a standing aim, or is dated two or more years before the filing
    (company history, repeated in every filing)."""
    p, name = triple["properties"], triple["object"]["name"]
    quote = p["quote"]
    if _NOT_AN_OBJECT.fullmatch(name) or (company and set(_tokens(name)) <= set(_tokens(company))):
        return None, "object is a number, a date or generic"
    if not quote_is_in(quote, chunk_text):
        return None, "quote not in the text"
    if _BOILERPLATE.search(f"{name} {quote}"):
        return None, "disclaimer, definition or accounting"
    if _HYPOTHETICAL.search(quote):
        return None, "hypothetical"
    if p["role"] == "action" and re.search(_NOT_DONE + re.escape(triple["predicate"].split("_")[0]) + r"\b", quote, re.I):
        return None, "the quote says it was not done"
    said, spoken = {w[:4] for w in _words(quote)}, _tokens(quote)
    if not any(w[:4] in said for w in _words(name)):
        return None, "quote does not name the object"
    main = next((w for w in triple["predicate"].lower().split("_") if w not in _AUXILIARY), "")
    verb, atype = triple["predicate"] if main in spoken else "CITES", None
    if p["role"] == "action":
        claimed = p["category"]
        by_quote = classify_action(triple["predicate"] if main in spoken else "", name)      # what was done to what, first
        if by_quote == "OTHER_ACTION":
            by_quote = claimed if claimed in ACTION_TAXONOMY and _ACTION_RX[claimed].search(quote) else classify_action("", quote)
        if main in spoken and _DECISION_VERB.match(main):
            decided = _DECIDED_AMOUNT.search(name) and not (main.startswith("increas") and _BALANCE.search(name))
            atype = by_quote if not _RISE_OR_FALL.match(main) or decided else None
        elif by_quote != "OTHER_ACTION":        # the model's verb is no use: take the quote's own, if it says "acquired"
            m = _ACTION_RX[by_quote].search(quote)
            words = _tokens(m.group(0) + re.match(r"\w*", quote[m.end():]).group(0)) if m else []
            if any(_DECISION_VERB.match(w) and (w.endswith("ed") or w in ("sold", "bought", "withdrew")) for w in words):
                verb, atype = "_".join(words[:3]).upper(), by_quote
        if atype is None and main not in spoken:
            return None, "verb not in the quote"
        years = [y for text in (quote, _sentence_of(quote, chunk_text))
                 for y in map(int, re.findall(r"\b(?:19|20)\d\d\b", text)) if not filing_year or y <= filing_year]
        in_quote = [y for y in years if str(y) in quote]             # a "2029 Note" says nothing about when
        years = in_quote or years
        old = filing_year and years and max(years) < filing_year - 1
        if atype and (old or _EXPLAINS_OR_AIMS.search(quote) or _names_what_was_acquired(quote)
                      or _no_decision(quote, name, main, atype) or _done_by_another(quote, verb.split("_")[0], company)):
            atype = None
        if atype == "OTHER_ACTION":             # a decision of no known kind is no precedent for anything: a situation fact
            atype = finer_type(verb, name, quote)
        atype = corrected_type(atype, name, quote)
    props = {"role": "action" if atype else "situation", "quote": quote, "chunk_id": p["chunk_id"]}
    if atype:
        props["action_type"] = atype
    else:
        props["category"] = p["category"] if p["category"] in FACT_KINDS else "DRIVER"
    return {**triple, "predicate": verb, "properties": props}, None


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


def has_prose(content):
    """False for a chunk of headings and table rows only. Asked about one, the 8B model invents sales figures (up
    to 195 records for a single heading); their numbers are already in the graph from the statements."""
    for line in content.split("\n"):
        words, figs = re.findall(r"[A-Za-z][A-Za-z'\u2019-]+", line), re.findall(r"\d[\d,./-]*", line)
        enough = 4 if line.strip().endswith(".") else 8              # "We closed two plants."
        if not line.startswith("===") and len(words) >= enough and len(words) > 2 * len(figs) and re.search(r"[a-z)][.;:,]|\w[.;:]$", line.strip()):
            return True
    return False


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


def passages(chunks, max_chars):
    """What the extractor reads per call: [[(chunk_id, text), ...]]. Chunks with prose are cut at line ends into pieces
    of up to ``max_chars``, and neighbouring pieces share a call up to that size: the prompt is longer than most chunks."""
    out, size = [], 0
    for ch in chunks:
        if not has_prose(ch["content"]):
            continue
        pieces, buf = [], ""
        for ln in ch["content"].split("\n"):
            if buf and len(buf) + len(ln) > max_chars:
                pieces.append(buf)
                buf = ""
            buf += ("\n" if buf else "") + ln
        for piece in filter(str.strip, [*pieces, buf]):
            if not out or size + len(piece) > max_chars:
                out.append([])
                size = 0
            out[-1].append((ch["chunk_id"], piece))
            size += len(piece)
    return out


def _extract_passage(passage, ctx, ticker):
    """Records of one passage, each with the id of the chunk its quote is from, and at most MAX_FACTS_PER_PASSAGE
    different facts beside the actions."""
    out, facts = [], set()
    for rec in _extract_chunk_content("\n".join(t for _, t in passage), ctx, ticker, passage[0][0]):
        p = rec["properties"]
        if p["role"] != "action":
            facts.add(rec["object"]["name"].lower())
            if len(facts) > MAX_FACTS_PER_PASSAGE:
                continue
        p["chunk_id"] = next((cid for cid, t in passage if quote_is_in(p["quote"], t)), passage[0][0])
        out.append(rec)
    return out


def extract_filing(text, company_metadata, cache_key=None):
    """One filing's MD&A: (checked triples, chunks as the extractor saw them, Counter of extracted / rejected / why).
    What the model answered is cached per filing; the checks run on it every time, so changing a check costs
    nothing. The text is split once; the text arm stores the same chunks unresolved. Coreference is resolved over
    the whole text, because an antecedent can sit in a different chunk than its pronoun."""
    if not text or not text.strip():
        return [], [], Counter()
    hit = cache_get(f"{cache_key}_records") if cache_key else None
    if hit is None or overgrown(sum(len(c["content"]) for c in hit["chunks"]), text):
        raw = chunk_document_two_stage(text, cache_key=f"{cache_key}_chunks" if cache_key else None, min_chars=MIN_CHUNK_CHARS)
        lines = resolve_pronouns("\n".join(c["content"] for c in raw), company_metadata,
                                 cache_key=f"{cache_key}_resolved" if cache_key else None).split("\n")
        chunks, pos = [], 0
        for c in raw:                               # edits stay within a line, so line counts give the chunks back
            n = c["content"].count("\n") + 1
            chunks.append({"chunk_id": c["chunk_id"], "content": "\n".join(lines[pos:pos + n])})
            pos += n
        ctx, ticker = format_company_metadata(company_metadata), company_metadata.get("ticker", "UNKNOWN")
        found = parallel_map(lambda p: _extract_passage(p, ctx, ticker), passages(chunks, cfg.EXTRACT_PASSAGE_CHARS), cfg.MAX_TEXT_WORKERS)
        hit = {"chunks": chunks, "records": [rec for recs in found for rec in recs]}
        if cache_key is not None:
            cache_set(f"{cache_key}_records", hit)
    source = {c["chunk_id"]: c["content"] for c in hit["chunks"]}
    year, company = _FILING_YEAR.search(text), company_metadata.get("name") or ""
    kept, n = [], Counter(extracted=len(hit["records"]), rejected=0)
    for rec in hit["records"]:
        tr, why = checked(rec, source[rec["properties"]["chunk_id"]], int(year.group(1)) if year else None, company)
        if tr:
            kept.append(tr)
        else:
            n.update({"rejected": 1, why: 1})
    log_only(f"    MD&A: {len(kept)} triple(s) from {len(source)} chunk(s); {n['rejected']} rejected by the support test")
    return kept, hit["chunks"], n


def extract_triples(filings, company_metadata, file_date, cache_key=None):
    """One case's triples from its filings, [(cache key or None, text)] oldest first; the triples come newest filing
    first, because the card and the case text show the first ones. ``file_date`` is the case's T-1 and
    chunk ids run through the case. With ``cache_key``, what the extractor read and rejected is kept for the checks."""
    triples, chunks, counts = [], [], Counter()
    for key, text in filings:
        got, chs, n = extract_filing(text, company_metadata, cache_key=key)
        base = len(chunks)
        ids = {c["chunk_id"]: base + i for i, c in enumerate(chs, 1)}
        chunks += [{**c, "chunk_id": ids[c["chunk_id"]]} for c in chs]
        triples = [{**t, "properties": {**t["properties"], "file_date": str(file_date), "chunk_id": ids[t["properties"]["chunk_id"]]}}
                   for t in got] + triples
        counts.update(n)
    if cache_key is not None:
        cache_set(f"{cache_key}_chunks", chunks)
        cache_set(f"{cache_key}_support", {"extracted": 0, "rejected": 0, **counts})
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
    long situation can't push the actions out, and in the second half what the company did comes before other facts."""
    action_triples = sorted(action_triples, key=lambda t: t.get("properties", {}).get("role") != "action")
    cap = cfg.MAX_CONTEXT_CHARS // 2 - 20
    return ("SITUATION:\n" + serialize_triples(situation_triples)[:cap]
            + "\n\nACTION:\n" + serialize_triples(action_triples)[:cap])
