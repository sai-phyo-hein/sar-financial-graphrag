"""The agent loop (text protocol, notes-as-memory, seeded context, grounded decisions).

Protocol, parsed from the model's text (no native tool calling):

* ``CALL|tool|k=v;k=v``   -- run a tool; the raw result is shown ONCE and must be summarised
* ``NOTE|...``            -- the summary; NOTES are the agent's only memory
* ``DECIDE|<reason>|yes|no|abstain`` -- the comparison first, then the answer that follows from it

Four arms differ in tools and role visibility (sar vs untyped is the proposal's hypothesis H):

* plaintext    -- text chunks only
* analogical   -- DeFine-style factor profiles, analogues by profile similarity (no graph, no roles)
* simple_graph -- graph tools, ROLE-BLIND
* sar_graph    -- graph tools, roles shown ([SITUATION] / [ACTION])

Secondary control, not one of the four arms: shuffled_graph is sar_graph with situation and action
assigned at random (``shuffle.py``).

Every arm is seeded with (1) the target's own situation and (2) K precedent cases: by similarity of the filing text
(plaintext), of the factor profiles (analogical), or by links in the case graph (the graph arms, the same cases and
links in both). The graph arms are also seeded with (3) the paths from the target's situation through its actions to
the outcomes of other cases: that is what a graph has and a list of texts has not. All arms have the same call budget.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re

from .. import config as cfg
from ..graph.quant import pair_yoy
from ..llm import OpenRouterUnavailable, or_agent
from ..runtime import warn
from ..state import STATE
from ..store import find_case, get_target
from ..utils import as_date
from .cards import YEAR_RE
from .case_tools import tool_compare, tool_precedent_cases, tool_precedent_chunks, tool_situation
from .explore import tool_get_chunks, tool_neighbors, tool_path, tool_precedent_metrics, tool_precedents, tool_scan_entities
from .prompts import agent_system_prompt
from .question import outcome_period, question_line, target_question
from .shuffle import RoleShuffle

SEEDED = {
    "plaintext": [("get_chunks", {"query": "revenue results, year-over-year change, growth drivers and outlook",
                                  "ticker": "{TICKER}", "current": "yes", "k": "4"}),
                  ("precedent_chunks", {"query": "revenue results, year-over-year change and outcome"})],
    "analogical": [("profile", {}), ("analogues", {})],
    "simple_graph": [("situation", {}), ("precedent_cases", {}), ("paths", {})],
    "sar_graph": [("situation", {}), ("precedent_cases", {}), ("paths", {})],
    "shuffled_graph": [("situation", {}), ("precedent_cases", {}), ("paths", {})],
}

AGENT_CONFIGS = {
    # text tools only (clean modality split: text access vs structure access)
    "plaintext": {"kind": "plaintext", "strip_roles": True,
                  "allowed": {"get_chunks", "precedent_chunks"}},
    # DeFine-style published baseline: factor profiles, analogues by profile similarity; no graph, no roles
    "analogical": {"kind": "analogical", "strip_roles": True, "allowed": {"profile", "analogues"}},
    "simple_graph": {"kind": "simple", "strip_roles": True,
                     "allowed": {"situation", "precedent_cases", "paths", "compare", "neighbors", "precedents",
                                 "precedent_metrics", "path", "scan_entities"}},
    "sar_graph": {"kind": "sar", "strip_roles": False,
                  "allowed": {"situation", "precedent_cases", "paths", "compare", "neighbors", "precedents",
                              "precedent_metrics", "path", "scan_entities"}},
}
# secondary control: the SAR arm in every respect except that the roles are random
AGENT_CONFIGS["shuffled_graph"] = {**AGENT_CONFIGS["sar_graph"], "shuffle_roles": True}


# ---------- protocol parsing ----------------------------------------------------------------
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_SPACES = dict.fromkeys(map(ord, "\u00a0\u2007\u2009\u200a\u202f"), " ")


def plain(text):
    """The model's answer in plain characters. Some models write "10-Q" and "12 %" with typographic hyphens and spaces, thousands as
    "1 234", and the protocol words in bold: the same answer, which the parser and the grounding check would not recognise."""
    text = re.sub(r"(?<=\d)[\u00a0\u2007\u2009\u200a\u202f](?=\d{3}(?!\d))", ",", text or "").translate(_DASHES).translate(_SPACES)
    lines = [re.sub(r"\s*\|\s*", "|", ln.replace("**", "").replace("`", "").strip()) if re.match(r"[*`\s]*(?:CALL|NOTE|DECIDE)[*`\s]*\|", ln) else ln
             for ln in text.splitlines()]
    return "\n".join(lines)


def parse_agent_line(text):
    """First CALL/NOTE/DECIDE line in the model's output (tolerant of surrounding prose)."""
    lines = [raw.strip() for raw in (text or "").splitlines()]
    for i, line in enumerate(lines):
        if line.startswith("DECIDE|") and not split_decision(line)[0]:       # the reason ran over several lines
            return " ".join(filter(None, lines[i:]))
        if line.startswith(("CALL|", "NOTE|", "DECIDE|")):
            return line
    return None


def parse_decision(text):
    """Lenient yes/no extraction: DECIDE|x, then 'decide/final/answer: x', then a leading
    yes/no, then WORD-BOUNDARIED yes/no counts ('not'/'cannot' never read as 'no').
    Ambiguous -> None."""
    if not text:
        return None
    low = text.strip().lower()
    m = re.search(r"decide\s*\|.*\|\s*(yes|no)\s*\.?\s*$", low) or re.search(r"decide\s*\|\s*(yes|no)\b", low)
    if m:
        return m.group(1)
    m = re.search(r"(?:decide|final|answer)\s*[:|]?\s*(yes|no)\b", low)
    if m:
        return m.group(1)
    m = re.match(r"\s*(yes|no)\b", low)
    if m:
        return m.group(1)
    yes_n, no_n = len(re.findall(r"\byes\b", low)), len(re.findall(r"\bno\b", low))
    if yes_n and not no_n:
        return "yes"
    if no_n and not yes_n:
        return "no"
    return None


def split_decision(line):
    """(verdict, reason) of a DECIDE line, with the verdict last as asked, or first."""
    parts = [p.strip() for p in line.split("|")[1:]]
    verdict = re.compile(r"(yes|no|abstain)\b", re.I)
    if len(parts) > 1 and re.fullmatch(r"(yes|no|abstain)[.!]?", parts[-1], re.I):
        return parts[-1].lower().strip(".!"), "|".join(parts[:-1]).strip()
    m = verdict.match(parts[0]) if parts else None
    return (parts[0].lower(), "|".join(parts[1:]).strip()) if m else ("", "|".join(parts).strip())


def parse_kv(argstr):
    kv = {}
    for pair in argstr.split(";"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            k, v = k.strip(), v.strip()
            if k and v:
                kv[k] = v
    return kv


# ---------- tool routing ----------------------------------------------------------------------
def _lb_tools():
    from . import explore_ladybug
    return explore_ladybug


def _is_ladybug(view):
    return not isinstance(view, dict)


def execute_tool(name, kv, view, query_ticker, query_situation_date, strip_roles, allowed, state, shuffle=None):
    if name not in allowed:
        return f"ERROR: tool '{name}' is not available to you. Available: {', '.join(sorted(allowed))}"
    # these two tools use the typing only to print node types, which would give the true role away
    hide_kinds = strip_roles or shuffle is not None
    try:
        if shuffle is not None:
            if not _is_ladybug(view):
                raise ValueError("the shuffled-role arm needs a LadybugDB view")
            view = view.with_shuffle(shuffle)
        if name == "profile":
            from .analogical import tool_profile
            return tool_profile(query_ticker, query_situation_date)
        if name == "analogues":
            from .analogical import tool_analogues
            return tool_analogues(query_ticker, query_situation_date, k=int(kv.get("k", cfg.K_PRECEDENT_CASES)),
                                  sector=kv.get("sector"),
                                  include_own=str(kv.get("include_own", "yes")).lower() not in ("no", "false", "0"), state=state)
        if name == "situation":
            return tool_situation(query_ticker, query_situation_date, strip_roles, shuffle=shuffle)
        if name == "precedent_cases":
            return tool_precedent_cases(query_ticker, query_situation_date, strip_roles,
                                        k=int(kv.get("k", cfg.K_PRECEDENT_CASES)), sector=kv.get("sector"),
                                        include_own=str(kv.get("include_own", "yes")).lower() not in ("no", "false", "0"),
                                        state=state, shuffle=shuffle)
        if name == "compare":
            return tool_compare(kv.get("metric", ""), query_ticker, query_situation_date, strip_roles, state=state)
        if name == "precedent_chunks":
            return tool_precedent_chunks(kv.get("query", ""), query_ticker, query_situation_date,
                                         k_cases=int(kv.get("k", cfg.K_PRECEDENT_CASES)),
                                         per_case=int(kv.get("per_case", cfg.CHUNKS_PER_PRECEDENT)), state=state)
        lb = _is_ladybug(view)
        X = _lb_tools() if lb else None
        if name == "paths":
            if not lb:
                raise ValueError("paths needs a LadybugDB view")
            return X.tool_paths(view, strip_roles, start=kv.get("from"), through=kv.get("through"), shuffle=shuffle)
        if name == "scan_entities":
            return (X.tool_scan_entities if lb else tool_scan_entities)(
                view, contains=kv.get("contains"), sector=kv.get("sector"), kind=kv.get("kind"),
                limit=int(kv.get("limit", 40)), offset=int(kv.get("offset", 0)), strip_roles=hide_kinds)
        if name == "get_chunks":
            ck = dict(query=kv.get("query"), ticker=kv.get("ticker"), k=int(kv.get("k", 3)), offset=int(kv.get("offset", 0)),
                      current=str(kv.get("current", "no")).lower() in ("yes", "true", "1"))
            if lb:
                return X.tool_get_chunks(view, kv.get("entity", ""), **ck)
            return tool_get_chunks(kv.get("entity", ""), query_ticker, query_situation_date, **ck)
        if name == "neighbors":
            return (X.tool_neighbors if lb else tool_neighbors)(
                view, kv.get("entity", ""), strip_roles, ticker=kv.get("ticker"), year=kv.get("year"), offset=int(kv.get("offset", 0)))
        if name == "precedents":
            return (X.tool_precedents if lb else tool_precedents)(
                view, kv.get("metric") or kv.get("entity", ""), strip_roles, year=kv.get("year"), sector=kv.get("sector"))
        if name == "precedent_metrics":
            return (X.tool_precedent_metrics if lb else tool_precedent_metrics)(
                view, contains=kv.get("contains"), sector=kv.get("sector"), limit=int(kv.get("limit", 25)), strip_roles=hide_kinds)
        if name == "path":
            return (X.tool_path if lb else tool_path)(view, kv.get("from", ""), kv.get("to", ""), strip_roles)
    except OpenRouterUnavailable:           # an outage must stop the run, not reach the agent as a tool result
        raise
    except Exception as e:
        return f"ERROR: {type(e).__name__}: {e}"
    return "ERROR: unknown tool"


# ---------- decision grounding ----------------------------------------------------------------
NUM_RE = re.compile(r"\d[\d,]*\.?\d*\s*[%KMB]?")
_DATA_NOUN = r"(?:data|information|precedents?|metrics?|evidence|comparables?)\b"
# A bare "no" counts only right before the noun ("no usable data"): "AAA resolved no, precedent BBB ..."
# states an outcome, and rejecting it would push every arm towards "yes".
NODATA_RE = re.compile(r"\b(?:lack of|insufficient|not enough|absence of|without)\b.{0,40}\b" + _DATA_NOUN
                       + r"|(?<!resolved )(?<!outcome )(?<!outcome=)\bno (?:(?:usable|available|relevant|sufficient|historical|"
                         r"resolved|similar|comparable|clear|useful|supporting|other|prior|enough) ){0,2}" + _DATA_NOUN, re.I)
_FIG_RE = re.compile(r"(?<![\w.])-?(\d[\d,]*(?:\.\d+)?)(?:\s?(k|m|b|thousand|million|billion)\b)?", re.I)
_SCALE = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}
# not evidence figures: form names, and counts of the precedents themselves ("3 of 5 precedents")
_NOT_A_FIGURE = re.compile(r"\b10-[KQ]\b|\b\d (?:out )?of (?:the )?\d\b|\b\d (?:similar |resolved )*(?:precedents?|cases?)\b|\b\d{1,2}[- ]months?\b"
                           r"|\b[369]M(?= ?(?:FY ?)?(?:19|20)\d{2}\b)|\b(?:january|february|march|april|may|june|july|august|september|october|november|december) \d{1,2}\b(?![.,]?\d|\s?%)", re.I)
_DATE_IN_TEXT = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")


def figures(text):
    """{(digits as written, scale)}; years, signs and thousands separators are ignored."""
    out = set()
    for num, unit in _FIG_RE.findall(text or ""):
        s = num.replace(",", "")
        if s and not (YEAR_RE.fullmatch(s) and not unit):
            out.add((s, _SCALE.get(unit.lower(), 1.0)))
    return out


_PCT_RE = re.compile(r"(?<![\w.])-?(\d[\d,]*(?:\.\d+)?)\s?(?:%|percent\b)", re.I)
_STMT_FACT = re.compile(r"([A-Za-z][\w-]*[_:]\w+) was (-?\d[\d,]*(?:\.\d+)?), as of (\d{4}-\d{2}-\d{2})(?: \((\w+)\))?")


_TABLE_UNIT = re.compile(r"\bin (thousand|million|billion)s\b", re.I)


def _half_unit(s):
    return 0.5 * 10 ** -len(s.partition(".")[2])


def changes_in_text(evidence):
    """Year-over-year changes in money that the statement lines in ``evidence`` imply, as ``yoy_in_text`` for the percentages: the graph
    arms are shown them, the text arm has to subtract."""
    out = set()
    for text in evidence:
        for part in re.split(r"^---", text, flags=re.M):
            for tags in (lambda t: t.upper() != "YTD", lambda t: t.upper() == "YTD"):
                facts = [(c, float(v.replace(",", "")), as_date(d), tag) for c, v, d, tag in _STMT_FACT.findall(part) if tags(tag)]
                out |= {abs(v - p) for v, p, _ in pair_yoy(facts).values() if p is not None}
    return out


def yoy_in_text(evidence):
    """Year-over-year changes (absolute %) that the statement lines in ``evidence`` imply. The graph and profile
    arms are shown these as ``YoY``; the text arm sees only the two figures. Each filing excerpt ("---") is
    paired on its own, so two companies are never mixed."""
    out = set()
    for text in evidence:
        for part in re.split(r"^---", text, flags=re.M):
            facts = [(c, float(v.replace(",", "")), as_date(d), tag) for c, v, d, tag in _STMT_FACT.findall(part)
                     if tag.upper() != "YTD"]
            out |= {abs(yoy) * 100 for _v, _p, yoy in pair_yoy(facts).values() if yoy is not None}
    return out


_TALLY = re.compile(r"\byes[ =](\d+),? no[ =](\d+)\b")


def _shares(evidence):
    tallies = {(int(y), int(n)) for text in evidence for y, n in _TALLY.findall(text)}
    return {100 * a / (y + n) for y, n in tallies if y + n for a in (y, n)}


def _computed_percentages(reason, pool, evidence):
    """The percentages in ``reason`` that are arithmetic on shown figures: a year-over-year change of a
    statement line, or the change between two amounts the reason itself cites and the evidence contains."""
    amounts = []
    for num, unit in _FIG_RE.findall(_PCT_RE.sub(" ", reason)):
        s = num.replace(",", "")
        if YEAR_RE.fullmatch(s) and not unit:
            continue
        v, half, scale = float(s), _half_unit(s), _SCALE.get(unit.lower(), 1.0)
        if v and any(abs(e / scale - v) <= half + 1e-9 if unit else e == v for e in pool):
            amounts.append((v * scale, half / v if unit else 0.0))
    # the share of yes or no in a count that was shown ("yes 12, no 8": 60%), and a shown percentage rounded further
    changes = [(abs(a / b - 1) * 100, 100 * a / b * (ra + rb)) for a, ra in amounts for b, rb in amounts if a != b]
    changes += [(y, 0.0) for y in yoy_in_text(evidence)]
    changes += [(share, 0.0) for share in _shares(evidence)]
    n_worked = len(changes)
    changes += [(float(p.replace(",", "")), 0.0) for text in evidence for p in _PCT_RE.findall(text)]       # 12.43% cited as 12.4%
    return {s for s in (p.replace(",", "") for p in _PCT_RE.findall(reason))
            if len(s.replace(".", "").strip("0")) >= 2 and any(abs(c - float(s)) <= _half_unit(s) + slack + 1e-9 for c, slack in changes)
            or any(abs(c - float(s)) <= _half_unit(s) + slack + 1e-9 for c, slack in changes[:n_worked])}


def _is_shown(s, scale, pool):
    v = float(s)
    if scale == 1.0:
        return v in pool
    # a table "in millions" shows 273.0 and the agent rightly says $273.0M; one or two digits could be anything
    digits = len(s.replace(".", "").strip("0"))
    if v in pool and digits >= 3 or digits >= 5 and v * 1e3 in pool:            # "$168.121 M" from 168,121 in a table in thousands
        return True
    return any(abs(e / scale - v) <= _half_unit(s) + 1e-9 for e in pool)


def _worked_out(notes, pool):
    """Changes that a note works out from two figures it names beside them ("$955,481, up from $664,240, a 43.8% increase"):
    both figures must be in the evidence and the arithmetic must be right."""
    out = set()
    for note in notes:
        pcts = [(m.start(), float(m.group(1).replace(",", ""))) for m in _PCT_RE.finditer(note)]
        shown = [(at, v) for at, v in pcts if v in pool]
        for m in _FIG_RE.finditer(note):                 # "7.7% is 4.3 points below 12.0%"
            v = float(m.group(1).replace(",", ""))
            near = [p for at, p in shown if at != m.start() and abs(at - m.start()) <= 150]
            if not m.group(2) and any(abs(d - v) < 0.051 for i, a in enumerate(near) for b in near[i + 1:] for d in (abs(a - b), a + b)):
                out.add(m.group(1).replace(",", ""))
        nums = [(m.start(), m.group(1).replace(",", ""), _SCALE.get((m.group(2) or "").lower(), 1.0), bool(_PCT_RE.match(note, m.start(1))))
                for m in _FIG_RE.finditer(note)]
        amounts = [(at, float(s) * k, _half_unit(s) * k if k != 1.0 else 0.0) for at, s, k, pct in nums
                   if not pct and not (YEAR_RE.fullmatch(s) and k == 1.0) and float(s) >= 10 ** (k == 1.0) and _is_shown(s, k, pool)]
        # running totals: "Q1 +$42.22 M, Q2 +$12.50 M and Q3 -$11.04 M sum to $43.68 M", neighbours in the text with their written signs;
        # what is left to a target ("$11.55 M short of $55.23 M") then follows as a difference below
        signed = [(at, -v if re.search(r"-\s?\$?\s?$", note[max(0, at - 3):at + 1].rstrip("0123456789")) else v, err) for at, v, err in amounts]
        for at, s, k, pct in nums:
            others = [x for x in signed if x[0] != at]
            runs = [others[i:j] for i in range(len(others)) for j in range(i + 2, min(i + 4, len(others)) + 1)]
            if not pct and k != 1.0 and any(abs(abs(sum(v for _, v, _ in run)) - float(s) * k) <= _half_unit(s) * k + sum(e for *_, e in run) + 1e-6
                                            and abs(run[-1][0] - run[0][0]) <= 200 and min(abs(at - run[0][0]), abs(at - run[-1][0])) <= 250 for run in runs):
                out.add(s)
                amounts.append((at, float(s) * k, _half_unit(s) * k))
        for at, s, k, pct in nums:
            near = [(v, err) for pos, v, err in amounts if pos != at and abs(pos - at) <= 150]
            for i, (a, ea) in enumerate(near):
                for b, eb in near[i + 1:]:
                    if a == b:
                        continue
                    if pct:
                        ok = any(abs(abs(x / y - 1) * 100 - float(s)) <= _half_unit(s) + 100 * x / y * (ex / x + ey / y) + 1e-9
                                 for x, ex, y, ey in ((a, ea, b, eb), (b, eb, a, ea)))
                    else:                                # "$44.4 million (from $273.0 to $317.4)": the table is in millions
                        ok = any(abs(abs(a - b) - float(s) * u) <= _half_unit(s) * u + ea + eb + 1e-9 for u in {1.0, k})
                    if ok:
                        out.add(s)
    return out


def unsupported_figures(reason, evidence, notes=()):
    """Figures cited in a decision that occur nowhere in ``evidence`` (fabrication guard). Whole
    numbers are compared, so a cited 5 is not found inside 1500. An amount cited with a unit also
    matches the full figure it rounds (110M for 110,234,000), because the text arms are shown raw
    statement values and the graph arms formatted ones. A change also counts if it is correct arithmetic on shown
    figures: a percentage (``_computed_percentages``), or one that the agent's own ``notes`` work out from two shown
    figures (``_worked_out``). A wrong one is still a fabrication."""
    pool = {float(s) * k for text in evidence for s, k in figures(text)}
    pool |= {float(s) for text in evidence for s, _ in figures(text)}
    pool |= {float(s) * _SCALE[m.lower()] for text in evidence for m in set(_TABLE_UNIT.findall(text)) for s, k in figures(text) if k == 1.0}
    missing = {s for s, k in figures(_NOT_A_FIGURE.sub(" ", reason or "")) if not _is_shown(s, k, pool)}
    if missing:
        money = changes_in_text(evidence)
        missing -= {s for s, k in figures(reason) if k != 1.0 and _is_shown(s, k, money)}
        missing -= _computed_percentages(reason, pool, evidence)
    return sorted(missing - _worked_out([*notes, reason], pool)) if missing else []


_OUTCOME_LINE = re.compile(r"\boutcome ?= ?(?:yes|no)\b", re.I)
_OWN_WINDOW = re.compile(r"\b(?:(?:similar|comparable|prior|previous) (?:case|window|filing)s?|own [^.]{0,40}(?:case|window|filing)s?|resolved|outcomes?|earlier|precedents?|analog(?:ue|ous)?s?)\b", re.I)


def tickers_with_outcome(text):
    """Companies whose resolved outcome a tool result shows (any tool, not only the precedent cards)."""
    known = {c["ticker"] for c in STATE.case_store}
    return {w for line in text.splitlines() if _OUTCOME_LINE.search(line) for w in re.findall(r"[A-Z][A-Z0-9.-]*", line)} & known


def decision_is_grounded(reason, evidence, precedent_tickers, query_ticker=None, notes=()):
    """Must cite numbers, all of which occur in ``evidence`` (the tool output the agent was shown, not
    its own notes, which it could have written wrongly), must not be a 'no data' rationale, and must
    name a precedent ticker, in capitals ("way" is not WAY). Every reason names the target, so when the
    precedent is the target's own earlier window the reason must also say it is one."""
    if not reason or NODATA_RE.search(reason):
        return False
    if not NUM_RE.search(reason):
        return False
    if unsupported_figures(reason, evidence, notes):
        return False
    cited = {t for t in precedent_tickers if re.search(rf"\b{re.escape(t)}\b", reason)}
    return bool(cited - {query_ticker}) or (query_ticker in precedent_tickers and bool(_OWN_WINDOW.search(reason)))


def future_dates(text, qd):
    """ISO dates in ``text`` that are after T-1 (leakage audit)."""
    qd = as_date(qd)
    found = set()
    for y, m, d in _DATE_IN_TEXT.findall(text or ""):
        try:
            dt = as_date(f"{y}-{m}-{d}")
            if dt > qd:
                found.add(dt.isoformat())
        except Exception:
            pass
    return sorted(found)


def near_duplicate(note, notes, thresh=0.88):
    n = re.sub(r"\s+", " ", note.lower())
    return any(difflib.SequenceMatcher(None, n, re.sub(r"\s+", " ", o.lower())).ratio() >= thresh for o in notes)


# ---------- the loop --------------------------------------------------------------------------
LEAK_REJECTED = ("REJECTED: this tool output contained a date after T-1, so the leakage audit withheld it. "
                 "Nothing from it is shown. Narrow the call or use another tool.")


MAX_REJECTED = 3         # the same model at temperature 0 repeats itself: without a limit it does so until the loop ends


def run_agent(agent_name, view, query_ticker, query_situation_date, category, chat=None, audit=None, shuffle=None):
    """Returns (decision 'yes'|'no'|None, notes, n_calls). ``chat`` defaults to ``or_agent``.
    ``audit`` (a dict, optional) receives ``leak_rejections``, ``leaks`` [(tool, dates)] and ``grounded``:
    True for a decision that passed the grounding check, False for one converted to an abstention
    because it failed, None when the agent itself abstained. ``shuffle``: the run's ``RoleShuffle``, used
    only by an arm with ``shuffle_roles``."""
    chat = chat or or_agent
    audit = audit if audit is not None else {}
    audit.setdefault("leak_rejections", 0)
    audit.setdefault("leaks", [])
    audit["grounded"] = None
    agent_cfg = AGENT_CONFIGS[agent_name]
    shuffle = (shuffle or RoleShuffle()) if agent_cfg.get("shuffle_roles") else None
    asked = target_question(query_ticker, query_situation_date, get_target(query_ticker, query_situation_date))
    question = question_line(asked)
    form = (find_case(query_ticker, query_situation_date) or {}).get("result_form") or ""
    sys_prompt = agent_system_prompt(agent_cfg["kind"], ticker=query_ticker, question=question, annual=form.upper().startswith("10-K"),
                                     period=outcome_period(asked))
    max_calls = cfg.AGENT_MAX_TOOL_CALLS
    notes, n_calls, seen, repeat_streak = [], 0, {}, 0
    evidence = [question]   # what the agent was really shown (the question, then tool output); decisions are checked against this
    state = {"precedents": None}
    seen_precedents = {}   # tickers in the order they were shown
    nudged_abstain = False

    def _call(tool_name, kv):
        nonlocal n_calls, repeat_streak
        kv = {k: (v.replace("{TICKER}", query_ticker) if isinstance(v, str) else v) for k, v in kv.items()}
        sig = hashlib.md5(json.dumps([tool_name, sorted(kv.items())]).encode()).hexdigest()
        if sig in seen:
            repeat_streak += 1
            return f"REFUSED: identical call already made (#{seen[sig]}); its note is in NOTES. Change arguments, use another tool, or DECIDE."
        repeat_streak = 0
        n_calls += 1
        seen[sig] = n_calls
        out = execute_tool(tool_name, kv, view, query_ticker, query_situation_date, agent_cfg["strip_roles"],
                           agent_cfg["allowed"], state, shuffle=shuffle)
        out = out if isinstance(out, str) else json.dumps(out)
        # LEAKAGE AUDIT: no tool may serve text dated after T-1. The offending output is withheld
        # (the agent sees a rejection, the call still counts) and the run goes on.
        fut = future_dates(out, query_situation_date)
        if fut:
            audit["leak_rejections"] += 1
            audit["leaks"].append((tool_name, [str(d) for d in fut[:5]]))
            warn(f"LEAK withheld: {query_ticker}/{agent_name} tool {tool_name} returned dates after T-1 "
                 f"{query_situation_date}: {fut[:5]}")
            return LEAK_REJECTED
        if len(out) > cfg.AGENT_RESULT_MAX_CHARS:
            out = out[:cfg.AGENT_RESULT_MAX_CHARS] + "\n...(truncated; narrow the call)"
        if not out.startswith("ERROR:"):
            evidence.append(out)
            # every precedent shown so far may be cited, also after a later call replaced the current set
            shown = [c["ticker"] for _, c in (state["precedents"] or [])]
            seen_precedents.update(dict.fromkeys([*shown, *sorted(tickers_with_outcome(out))]))
        return out

    # seeded context: own situation, then precedents (both halves before any free move)
    pending = []
    for t, kv in SEEDED[agent_name]:
        r = _call(t, kv)
        if r.startswith("ERROR:"):
            raise RuntimeError(f"seeded tool {t} failed for {query_ticker}: {r[:200]}")
        pending.append(f"(auto-run: CALL|{t}|{';'.join(f'{k}={v}' for k, v in kv.items()).replace('{TICKER}', query_ticker)})\n" + r)
    pending_result = pending.pop(0) if pending else None
    feedback = ""

    for _turn in range(max_calls * 3 + 8):
        notes_block = "YOUR NOTES SO FAR:\n" + ("\n".join(f"- {n}" for n in notes) if notes else "(none yet)")
        if pending_result is not None:
            user = (f"{notes_block}\n\nTool result:\n{pending_result}\n\nWrite ONE line starting with 'NOTE|' that records the "
                    "concrete numbers, YoY changes, tickers and outcomes in this result (several facts per line are fine).")
            resp = plain(chat(sys_prompt, user, category=category, max_tokens=320)[0])
            line = parse_agent_line(resp)
            text = line[len("NOTE|"):].strip() if line and line.startswith("NOTE|") else (resp or "").strip()[:320]
            if text and not near_duplicate(text, notes):
                notes.append(text)
            pending_result = pending.pop(0) if pending else None
            continue

        prec_tickers = list(seen_precedents)
        force = n_calls >= max_calls or repeat_streak >= cfg.AGENT_MAX_REPEATS
        if force:
            audit["forced"] = True
            user = (f"{notes_block}\n\nNo more calls. From the notes, emit DECIDE|<reason>|yes or DECIDE|<reason>|no, "
                    f"the reason citing {query_ticker}'s numbers and at least one precedent with its outcome"
                    + (" (DECIDE|<reason>|abstain only if the precedents conflict)." if prec_tickers else " (or DECIDE|<reason>|abstain if none exist)."))
        else:
            user = (f"{notes_block}\n\n(tool calls used: {n_calls}/{max_calls}; precedents in notes: "
                    f"{', '.join(prec_tickers) if prec_tickers else 'none'})\nNext single line -- CALL|tool|args, or DECIDE|<reason>|yes/no:")
        if feedback:
            user, feedback = f"{user}\n\n{feedback}", ""
        resp = plain(chat(sys_prompt, user, category=category, max_tokens=480)[0])      # the comparison is written out before the answer
        line = parse_agent_line(resp)

        if line and line.startswith("DECIDE|"):
            verdict, reason = split_decision(line)
            if verdict.startswith("abstain"):
                if prec_tickers and not nudged_abstain:
                    nudged_abstain = True
                    pending_result = (f"ABSTAIN not accepted yet: {len(prec_tickers)} precedent case(s) with outcomes are in your notes "
                                      f"({', '.join(prec_tickers)}). Decide yes/no from the majority of the most similar ones, "
                                      "citing their outcomes; abstain only if they split evenly.")
                    continue
                audit["grounded"] = None
                notes.append(f"DECISION: abstain -- {reason}")
                return None, notes, n_calls
            d = parse_decision(f"decide|{verdict}")
            if d is not None:
                if decision_is_grounded(reason, evidence, prec_tickers, query_ticker, notes):
                    audit["grounded"] = True
                    notes.append(f"DECISION: {d} -- {reason}")
                    return d, notes, n_calls
                # proposal, "Hallucination Control": a decision that fails the check is an abstention
                # (unless a later attempt in this run passes)
                audit["grounded"] = False
                if force:
                    bad = unsupported_figures(reason, evidence, notes)
                    why = f"figures not in the evidence: {', '.join(bad[:6])}" if bad else "no figure or precedent cited"
                    notes.append(f"DECISION: abstain (wanted {d}; {why}) -- {reason}")
                    return None, notes, n_calls
                # The rejected figures are NOT echoed back: this message is itself summarised into a
                # note, and echoing them would launder a fabricated number into the notes.
                bad = unsupported_figures(reason, evidence, notes)
                audit.setdefault("rejected", []).append(f"[{', '.join(bad) or 'no figure or precedent cited'}] {reason}")
                if len(audit["rejected"]) >= MAX_REJECTED:
                    notes.append(f"DECISION: abstain (refused {MAX_REJECTED} times by the grounding check; wanted {d}) -- {reason}")
                    return None, notes, n_calls
                # shown once, beside the notes and never in them: a figure named here can't become "evidence"
                feedback = ((f"Your last DECIDE was refused (attempt {len(audit['rejected'])} of {MAX_REJECTED}): {', '.join(bad[:6])} "
                             f"{'is' if len(bad) == 1 else 'are'} in no tool result. Leave such a figure out, or write the shown figures it comes from right beside it. ")
                            if bad else f"Your last DECIDE was refused (attempt {len(audit['rejected'])} of {MAX_REJECTED}). ") + \
                                 (f"The reason must cite {query_ticker}'s numbers AND name a precedent ticker with its outcome "
                                  "(e.g. 'MGEE 2024 YoY +5% resolved yes'). Rewrite the DECIDE line, or CALL a tool first.")
                continue
        if line and line.startswith("CALL|") and not force:
            tool_name, _, argstr = line[len("CALL|"):].partition("|")
            pending_result = _call(tool_name.strip(), parse_kv(argstr))
            continue
        if force:
            d = parse_decision(resp)
            if d is not None:
                audit["grounded"] = False
                notes.append(f"DECISION: abstain (wanted {d}, but gave no checkable reason)")
                return None, notes, n_calls
            notes.append("DECISION: abstain (no parseable decision at cap)")
            return None, notes, n_calls
    notes.append("DECISION: abstain (loop exhausted)")
    return None, notes, n_calls
