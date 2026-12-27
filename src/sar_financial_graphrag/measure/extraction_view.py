"""One HTML page that shows what was extracted from the filings and where each record went: Situation, Action,
Result, or rejected (and why), with the quoted words marked in the filing's own text.

It only reads: the extractor's saved answers in ``CACHE_DIR`` (``*_records.json``) and, for the statement figures
and outcomes, the newest snapshot under ``OUTPUT_DIR/<RUN_ID>/checkpoints/``. No model or SEC call is made, so it
can run while a build is running; it then shows the filings finished so far. The checks applied are the ones in
the code now, which is what the next ``build`` will put in the graph.
"""
from __future__ import annotations

import base64
import csv
import glob
import gzip
import json
import os
import re
import time
from collections import Counter, defaultdict
from importlib.resources import files

from .. import config as cfg
from ..extraction.triples import _FILING_YEAR, checked, deduplicate_triples, has_prose
from ..runtime import StopRun, say, warn

_HEADER = re.compile(r"=== (FY\d{4} Q\d) MD&A \((\d{4}-\d\d-\d\d)\) ===")
SITUATION, ACTION, REJECTED = 0, 1, 2


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _safe_model():
    return re.sub(r"[^A-Za-z0-9_.-]", "_", cfg.CHAT_MODEL)       # as cache._cache_path writes it


def saved_answers(firms=None):
    """({ticker: [path]}, text version) of the extractor's saved answers for CHAT_MODEL. Answers of an older text
    version are used only if there are none of a newer one."""
    rx = re.compile(rf"([A-Z0-9.-]+)_.+_mdna_{re.escape(_safe_model())}_v(\d+)_records\.json")
    found = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(cfg.CACHE_DIR, "*_records.json"))):
        m = rx.fullmatch(os.path.basename(path))
        if m and (not firms or m.group(1) in firms):
            found[int(m.group(2))][m.group(1)].append(path)
    if not found:
        raise StopRun(f"no saved extraction ({_safe_model()}) in {cfg.CACHE_DIR}"
                      + (f" for {', '.join(sorted(firms))}" if firms else "") + ": run this from the folder you build in, or set CACHE_DIR")
    version = max(found)
    return dict(found[version]), version


def _company_names(snapshot):
    names = {}
    if os.path.exists(cfg.STUDY_FIRMS):
        with open(cfg.STUDY_FIRMS, encoding="utf-8", newline="") as f:
            names = {r["ticker"]: (r.get("company") or "", r.get("sector") or "") for r in csv.DictReader(f)}
    plans = os.path.join(snapshot, "plans.json") if snapshot else ""
    if os.path.exists(plans):
        for p in _read_json(plans):          # the name the build itself gives to the checks
            name = (p.get("cmeta") or {}).get("name")
            if name:
                names[p["ticker"]] = (name, names.get(p["ticker"], ("", ""))[1] or (p["cmeta"].get("industry") or ""))
    return names


def _snapshot(run_id=None):
    """The newest snapshot that holds cases: a finished build's, else one stopped after populate."""
    found = [p for stage in ("graph", "populate")
             for p in glob.glob(os.path.join(cfg.OUTPUT_DIR, run_id or "*", "checkpoints", stage, "triples.json"))]
    if run_id and not found:
        raise StopRun(f"run {run_id} has no cases saved under {cfg.OUTPUT_DIR} (a build saves them once all firms are read)")
    return os.path.dirname(max(found, key=os.path.getmtime)) if found else None


def _items(path):
    """The items of a JSON list, decoded one at a time: a full study's file is over 100 MB."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    decode, pos = json.JSONDecoder().raw_decode, text.find("[") + 1
    while True:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] == "]":
            return
        item, pos = decode(text, pos)
        yield item


def _figure(t):
    p = t["properties"]
    return [t["object"]["name"], p.get("period_end"), p.get("period_type"), p.get("value"), p.get("yoy_pct")]


def _run_cases(snapshot, firms):
    """{ticker: [case]} from a snapshot: outcome, statement figures, and the run's own MD&A facts to compare with."""
    out = defaultdict(list)
    for c in _items(os.path.join(snapshot, "triples.json")):
        if c["ticker"] not in firms:
            continue
        case = {"date": str(c["situation_date"]), "known": str(c.get("result_known_date") or ""), "outcome": c.get("result"),
                "figures": [], "results": [], "built": set()}
        for t in c["triples"]:
            p = t["properties"]
            if p.get("source") == "statement":
                case["results" if p.get("role") == "result" else "figures"].append(_figure(t))
            else:
                case["built"].add((p.get("role"), p.get("action_type"), t["predicate"], t["object"]["name"]))
        out[c["ticker"]].append(case)
    return out


def _targets(snapshot):
    """{(ticker, situation date): "FY2025 Q2"} of the quarters the arms must predict."""
    path = os.path.join(snapshot, "plans.json") if snapshot else ""
    if not os.path.exists(path):
        return {}
    return {(p["ticker"], str(tg["situation_date"])): "FY{} Q{}".format(*tg["target_label"])
            for p in _read_json(path) for tg in p.get("targets") or []}


def _case_filings(ticker, version):
    """{situation date: [filing dates]} from the per-case texts in the cache."""
    out = {}
    tail = f"_action_triples_{_safe_model()}_v{version}_chunks.json"
    for path in glob.glob(os.path.join(glob.escape(cfg.CACHE_DIR), f"{ticker}_*{tail}")):
        date = os.path.basename(path)[len(ticker) + 1:-len(tail)]
        with open(path, encoding="utf-8") as f:
            out[date] = [d for _, d in _HEADER.findall(f.read())]
    return out


def _filing(path, company):
    """One filing: its passages, and every record the model gave with what the checks made of it."""
    saved = _read_json(path)
    source = {c["chunk_id"]: c["content"] for c in saved["chunks"]}
    text = "\n".join(source.values())
    head, year = _HEADER.search(text), _FILING_YEAR.search(text)
    year = int(year.group(1)) if year else None
    records, kept = [], []
    for rec in saved["records"]:
        p = rec["properties"]
        tr, why = checked(rec, source[p["chunk_id"]], year, company)
        said_action = p["role"] == "action"
        if tr:
            q = tr["properties"]
            role = ACTION if q["role"] == "action" else SITUATION
            row = [p["chunk_id"], role, tr["predicate"], tr["object"]["name"], q.get("action_type") or q.get("category"), q["quote"], "", said_action]
            kept.append((len(records), tr))
        else:
            row = [p["chunk_id"], REJECTED, rec["predicate"], rec["object"]["name"], p.get("category"), p["quote"], why, said_action]
        records.append(row)
    return {"label": head.group(1) if head else "Filing", "date": head.group(2) if head else "",
            "chunks": [[i, t, has_prose(t)] for i, t in source.items()], "records": records, "kept": kept}


def _in_case(filings, idx):
    """What a case keeps of its filings' records, newest filing first and repeats dropped, as ``extract_triples`` does."""
    marked = [{**t, "at": [i, j]} for i in sorted(idx, key=lambda i: filings[i]["date"], reverse=True) for j, t in filings[i]["kept"]]
    return deduplicate_triples(marked)


def firm_view(ticker, paths, name, sector, run_cases, targets, version):
    """(data for the firm's page, its row in the overview)."""
    filings = sorted((_filing(p, name) for p in paths), key=lambda f: f["date"])
    at, dates = {f["date"]: i for i, f in enumerate(filings)}, _case_filings(ticker, version)
    cases, differ = [], 0
    for c in run_cases or [{"date": d, "known": "", "outcome": None, "figures": [], "results": [], "built": None} for d in sorted(dates)]:
        read = dates.get(c["date"])
        idx = [at[d] for d in read if d in at] if read else [i for i, f in enumerate(filings) if f["date"] <= c["date"]][-4:]
        facts = _in_case(filings, idx)
        if c["built"] is not None:
            now = {(t["properties"]["role"], t["properties"].get("action_type"), t["predicate"], t["object"]["name"]) for t in facts}
            differ += now != c["built"]
        cases.append({"date": c["date"], "known": c["known"], "outcome": c["outcome"], "target": targets.get((ticker, c["date"])),
                      "filings": idx, "facts": [t["at"] for t in facts], "figures": c["figures"], "results": c["results"]})
    counts = Counter(r[1] for f in filings for r in f["records"])
    row = {"ticker": ticker, "name": name, "sector": sector, "filings": len(filings), "cases": len(cases),
           "counts": [counts[SITUATION], counts[ACTION], counts[REJECTED]], "differ": differ,
           "types": Counter(r[4] for f in filings for r in f["records"] if r[1] == ACTION),
           "reasons": Counter(r[6] for f in filings for r in f["records"] if r[1] == REJECTED),
           "demoted": sum(r[7] and r[1] == SITUATION for f in filings for r in f["records"])}
    for f in filings:
        del f["kept"]
    return {"filings": filings, "cases": cases}, row


def _packed(obj):
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str).encode()
    return base64.b64encode(gzip.compress(raw, 6, mtime=0)).decode()


def write_extraction_view(out="extraction_view.html", run_id=None, firms=None, note=""):
    """Write the page and return its path. ``firms``: tickers to show (default: every firm in the cache)."""
    firms = {f.strip().upper() for f in firms} if firms else None
    answers, version = saved_answers(firms)
    snapshot = _snapshot(run_id)
    cases = {}
    if snapshot:
        try:
            cases = _run_cases(snapshot, set(answers))
        except json.JSONDecodeError:
            warn(f"[view] {snapshot} is being written right now; showing the page without figures and outcomes")
            snapshot = None
    names, targets = _company_names(snapshot), _targets(snapshot)
    rows, data = [], []
    for i, ticker in enumerate(sorted(answers), 1):
        name, sector = names.get(ticker, ("", ""))
        view, row = firm_view(ticker, answers[ticker], name, sector, cases.get(ticker), targets, version)
        rows.append(row)
        data.append(f'<script type="application/octet-stream" id="firm-{ticker}">{_packed(view)}</script>')
        s, a, r = row["counts"]
        say(f"  [{i}/{len(answers)}] {ticker}: {row['filings']} filing(s), {s} situation, {a} action, {r} rejected")
    run = os.path.basename(os.path.dirname(os.path.dirname(snapshot))) if snapshot else ""
    meta = {"made": time.strftime("%Y-%m-%d %H:%M"), "run": run, "model": cfg.CHAT_MODEL, "note": note, "firms": rows}
    page = files(__package__).joinpath("extraction_view.html").read_text(encoding="utf-8")
    page = page.replace("__META__", _packed(meta)).replace("__FIRMS__", "\n".join(data))
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    say(f"[view] {len(rows)} firm(s) -> {os.path.abspath(out)} ({os.path.getsize(out) / 1e6:.1f} MB): open it in a browser")
    if not run:
        say("[view] no finished run found, so statement figures and results are missing; MD&A records are complete for the filings read so far")
    return out
