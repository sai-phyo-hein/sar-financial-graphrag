"""SEC EDGAR filing selection with true fiscal-quarter labelling.

Fiscal quarter/year come from ``period_of_report`` (never ``filing_date``); filings are
deduplicated to one per (fiscal_year, quarter), originals only (a 10-K/A often has no statements); the target quarter is drawn at
random among those whose result was filed after the model-cutoff margin.
"""

from __future__ import annotations

import calendar
import copy
import ctypes
import gc
import os
import pickle
import random
import re
import sys
import threading
from collections import OrderedDict, defaultdict
from datetime import date, timedelta
from types import SimpleNamespace

from .. import config as cfg
from ..runtime import log_only
from ..utils import as_date

_IDENTITY_SET = False
CIK_OF: dict[str, str] = {}   # ticker -> CIK of the study firms


def sec_unreachable(e):
    """True if ``e`` means the SEC gave no answer (network, rate limit, server error), which says nothing
    about the filing. edgartools has already retried by then."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        names = {c.__name__ for c in type(e).__mro__}
        if "TransportError" in names or "HTTPStatusError" in names:
            code = getattr(e, "status_code", None) or getattr(getattr(e, "response", None), "status_code", None)
            return code != 404
        if isinstance(e, (ConnectionError, TimeoutError)) or type(e).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2"):
            return True
        e = e.__cause__ or e.__context__
    return False


def reraise_if_unreachable(e):
    if sec_unreachable(e):
        raise e


def _edgar():
    """Import edgar tools lazily and set the SEC identity once."""
    global _IDENTITY_SET
    import edgar
    if not _IDENTITY_SET:
        if not cfg.EDGAR_IDENTITY:
            raise RuntimeError("EDGAR_IDENTITY is not set. SEC requires 'Your Name your@email' "
                                "as a contact identity (put it in .env).")
        edgar.set_identity(cfg.EDGAR_IDENTITY)
        _IDENTITY_SET = True
    return edgar

def company(ticker: str):
    """By CIK when known: a ticker can be dropped or given to another company after a delisting or rename."""
    cik = CIK_OF.get(ticker)
    return _edgar().Company(int(cik) if cik else ticker)

def accession(f):
    return getattr(f, "accession_no", None) or getattr(f, "accession_number", None)

def period_of(f):
    """Period of report. The company's filing list already has it as ``report_date``; edgartools'
    ``period_of_report`` downloads the whole submission (often tens of MB) and keeps it in memory."""
    return as_date(getattr(f, "report_date", None) or f.period_of_report)


REPORT_VERSION = 1       # bump when what is kept of a filing changes
_REPORTS: OrderedDict[int, tuple] = OrderedDict()   # id(filing) -> (filing, Report)
_REPORTS_LOCK = threading.Lock()
_MAX_REPORTS = 24
_READERS = threading.BoundedSemaphore(max(1, cfg.MAX_SEC_READERS))


class Report:
    """What the build uses of a filing: its income statement, balance sheet and text, read like edgartools' report.
    The report itself holds the whole submission, the XBRL facts and the parsed page, often hundreds of MB; keeping
    the last 24 of those filled the memory of an 11 GB machine at the fifth firm."""

    def __init__(self, parts):
        self.parts = parts               # name -> ("ok", value) or ("error", what went wrong)
        self.financials = SimpleNamespace(income_statement=lambda: self._part("income_statement"),
                                          balance_sheet=lambda: self._part("balance_sheet"))
        self.doc = SimpleNamespace(text=lambda: self._part("text"))

    def _part(self, name):
        state, value = self.parts[name]
        if state == "error":
            raise ValueError(value)
        return value


def _read_parts(f):
    """Download and parse one filing, keep the parts of ``Report``, and let go of the rest."""
    from .statements import statement_df
    own = copy.copy(f)                    # a Filing holds on to its submission, and the plan keeps every Filing of the study
    try:
        rep = own.obj()
        parts = {}
        for name, get in (("income_statement", lambda: statement_df(rep.financials, "income_statement")),
                          ("balance_sheet", lambda: statement_df(rep.financials, "balance_sheet")),
                          ("text", lambda: rep.doc.text())):
            try:
                parts[name] = ("ok", get())
            except Exception as e:
                reraise_if_unreachable(e)
                parts[name] = ("error", f"{type(e).__name__}: {e}")
        return parts
    finally:
        rep = None
        own.__dict__.clear()
        own.__dict__.update(f.__dict__)
        for name in ("html", "xml", "text", "parse"):       # edgartools keeps the last pages it returned
            getattr(getattr(type(f), name, None), "cache_clear", lambda: None)()


def _free_memory():
    """A parsed report is full of reference cycles, so it stays until a full collection; glibc then keeps the pages."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (OSError, AttributeError):    # not glibc
            pass


def _parts_path(f):
    acc = accession(f)
    return os.path.join(cfg.CACHE_DIR, "filings", f"{re.sub(r'[^A-Za-z0-9-]', '_', str(acc))}_v{REPORT_VERSION}.pkl") if acc else None


def _load_parts(path):
    if path is None or not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as fh:
            return pickle.load(fh)
    except Exception as e:                   # half-written, or from another pandas version: read the filing again
        log_only(f" [cache] ignoring unreadable {path}: {e}")
        return None


def read_report(f):
    """The ``Report`` of a filing. The last few are kept in memory, because neighbouring targets and windows share
    quarters, and every one on disk, so a restarted build does not download and parse it again. At most
    MAX_SEC_READERS filings are parsed at once."""
    with _REPORTS_LOCK:
        if id(f) in _REPORTS:
            _REPORTS.move_to_end(id(f))
            return _REPORTS[id(f)][1]
    path = _parts_path(f)
    parts = _load_parts(path)
    if parts is None:
        with _READERS:
            try:
                parts = _read_parts(f)
            finally:
                _free_memory()
        if path is not None and all(state == "ok" for state, _ in parts.values()):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(parts, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, path)
    rep = Report(parts)
    with _REPORTS_LOCK:
        _REPORTS[id(f)] = (f, rep)
        while len(_REPORTS) > _MAX_REPORTS:
            _REPORTS.popitem(last=False)
    return rep


def get_company_metadata(ticker):
    c = company(ticker)
    md = {"ticker": ticker, "name": None, "industry": None, "fiscal_year_end": None}
    try:
        md["name"] = getattr(c, "name", None)
    except Exception as e:
        reraise_if_unreachable(e)
    for attr in ("industry", "sic_description"):
        try:
            v = getattr(c, attr, None)
            if v:
                md["industry"] = v
                break
        except Exception as e:
            reraise_if_unreachable(e)
    try:
        md["fiscal_year_end"] = getattr(c, "fiscal_year_end", None)
    except Exception as e:
        reraise_if_unreachable(e)
    return md


def format_company_metadata(md):
    lines = [f"Company: {md['name']} (ticker: {md['ticker']})" if md.get("name") else f"Company: (ticker: {md['ticker']})"]
    if md.get("industry"):
        lines.append(f"Industry: {md['industry']}")
    if md.get("fiscal_year_end"):
        fye = md["fiscal_year_end"]
        lines.append(f"Fiscal year end: {fye[:2]}/{fye[2:]}" if isinstance(fye, str) and len(fye) == 4 and fye.isdigit() else f"Fiscal year end: {fye}")
    return "\n".join(lines)

# 52/53-week filers end a period on a weekday near the month end, so it can fall some days past the
# nominal fiscal year end (and 29 February falls past "0228").
_FYE_SLACK_DAYS = 14


def _fiscal_year_end_for(period_of_report, fiscal_year_end):
    """The nominal fiscal-year-end date of the fiscal year this period belongs to."""
    month, day = int(fiscal_year_end[:2]), int(fiscal_year_end[2:])
    for year in range(period_of_report.year - 1, period_of_report.year + 2):
        end = date(year, month, min(day, calendar.monthrange(year, month)[1]))
        if end + timedelta(days=_FYE_SLACK_DAYS) >= period_of_report:
            return end
    raise ValueError(f"no fiscal year for {period_of_report} with year end {fiscal_year_end}")

def fiscal_quarter_of(period_of_report, fiscal_year_end):
    days_left = (_fiscal_year_end_for(period_of_report, fiscal_year_end) - period_of_report).days
    return min(4, max(1, 4 - round(days_left / 91.31)))

def fiscal_year_of(period_of_report, fiscal_year_end):
    return _fiscal_year_end_for(period_of_report, fiscal_year_end).year

def label_and_dedup_filings(filings, fiscal_year_end):
    groups = defaultdict(list)
    skipped = 0
    for f in filings:
        try:
            por = period_of(f)
            groups[(fiscal_year_of(por, fiscal_year_end), fiscal_quarter_of(por, fiscal_year_end))].append(f)
        except Exception as e:
            reraise_if_unreachable(e)
            skipped += 1
            log_only(f" could not label a filing ({accession(f)}): {e} -- skipping")
    if skipped:
        log_only(f"    {skipped} filing(s) skipped during labeling")
    return {k: max(g, key=lambda f: as_date(f.filing_date)) for k, g in groups.items()}

def quarter_minus(label, n):
    """Walk back n QUARTERS from (fiscal_year, quarter): (2026, 1) -1 = (2025, 4)."""
    fy, q = label
    total = fy * 4 + (q - 1) - n
    return (total // 4, total % 4 + 1)

def derive_required_quarters(ty, tq):
    """Quarters a target T needs, walking straight back by consecutive quarters:
    context (Situation/Action) = T-1..T-4, S (YoY point) = T-4, N (naive point) = T-8.
    S is exactly 4 quarters back, so it is always the same filing TYPE as T (10-Q vs 10-Q,
    10-K vs 10-K) -- a quarter is never compared against a full-year 10-K."""
    target = (ty, tq)
    return {target} | {quarter_minus(target, n) for n in range(1, 5)} | {quarter_minus(target, 8)}

def chain_for_target(labeled, target):
    """The filings one target needs: T-1..T-4 context, S = T-4, N = T-8 (raises if one is missing)."""
    missing = [q for q in derive_required_quarters(*target) if q not in labeled]
    if missing:
        raise ValueError(f"target {target} missing required quarters: {sorted(missing)}")
    context_labels = [quarter_minus(target, n) for n in range(1, 5)] # newest-first; [-1] is S
    s_label = quarter_minus(target, 4)
    n_label = quarter_minus(target, 8)
    return {
        "target": labeled[target], "target_label": target,
        "context_labels": context_labels,
        "context_filings": [labeled[c] for c in context_labels],
        "s_label": s_label, "yoy_baseline": labeled[s_label],
        "n_label": n_label, "naive_baseline": labeled[n_label],
    }

def get_target_chains(ticker, company_metadata, n_targets=1, rng=None, min_result_filing_date=None,
                    max_result_filing_date=None, usable=None, rejected=None):
    """Up to ``n_targets`` distinct target quarters, drawn at random among those whose result was
    filed in [cutoff + margin, data freeze] and whose required quarters are all on file, so targets
    land on different calendar quarters across firms. Oldest first. Raises if none qualifies.

    ``usable(chain) -> (ok, reason)``: with it, the complete quarters are taken in random order and
    the first ``n_targets`` that pass are kept, so the draw is random among usable quarters; each
    quarter that fails is appended to ``rejected`` as {"target_label", "reason"}."""
    # one generator per firm, so a firm's targets are the same in a trial run and in the full study
    rng = rng or random.Random(f"{cfg.RANDOM_SEED}:{ticker}")
    lo = min_result_filing_date or cfg.min_result_filing_date()
    hi = max_result_filing_date or cfg.data_freeze_date()
    fye = company_metadata.get("fiscal_year_end") or "1231"

    log_only(f" {ticker}: fetching 10-Q + 10-K history...")
    filings = company(ticker).get_filings(form=["10-Q", "10-K"], amendments=False).latest(15 if n_targets <=1 else 12 + 4 * n_targets)
    labeled = label_and_dedup_filings(filings, fye)
    log_only(f"    {ticker}: labeled into {len(labeled)} fiscal (year, quarter) slot(s)")

    in_window = sorted(k for k, f in labeled.items() if lo <= as_date(f.filing_date) <= hi)
    if not in_window:
        raise ValueError(f"{ticker}: no quarter with result filed between {lo} and {hi}")
    complete, gaps = [], []
    for t in in_window:
        try:
            complete.append(chain_for_target(labeled, t))
        except ValueError as e:
            gaps.append(str(e))
    if not complete:
        raise ValueError(f"{ticker}: {gaps[0]}")
    if usable is None:
        picked = complete if len(complete) <= n_targets else rng.sample(complete, n_targets)
    else:
        picked = []
        for c in rng.sample(complete, len(complete)):
            if len(picked) >= n_targets:
                break
            ok, reason = usable(c)
            if ok:
                picked.append(c)
            elif rejected is not None:
                rejected.append({"target_label": list(c["target_label"]), "reason": reason})
        if not picked:
            raise ValueError(f"{ticker}: no usable target quarter ({len(complete)} checked)")
    picked.sort(key=lambda c: c["target_label"])
    for c in picked:
        log_only(f"    {ticker}: target={c['target_label']} (filed {as_date(c['target'].filing_date)}); "
                 f"context={c['context_labels']} S={c['s_label']} N={c['n_label']}")
    return picked

def get_quarterly_filing_chain(ticker, company_metadata, rng=None, min_result_filing_date=None):
    """One random target quarter (result filed on/after cutoff+margin) plus T-1..T-4 context,
    S = T-4 and N = T-8. Raises if no target has all its required quarters."""
    return get_target_chains(ticker, company_metadata, 1, rng=rng, min_result_filing_date=min_result_filing_date)[0]

def get_historical_windows(ticker, boundary_date, n_windows, fye):
    """Resolved past cases as filing chains, the same shape a target has (``chain_for_target``): the
    four quarters before the result as context, S = T-4 and N = T-8 for the label. The most recent
    ``n_windows`` whose filings are all FILED before boundary_date, oldest first. A window is left out
    when a filing is missing, or when an earlier quarter was filed after T-1 or T-1 after the result:
    its situation date would then not be the day its evidence was public."""
    filings = company(ticker).get_filings(form=["10-Q", "10-K"], amendments=False).latest(40)
    labeled = label_and_dedup_filings(filings, fye)
    before = {k: f for k, f in labeled.items() if as_date(f.filing_date) < boundary_date}
    windows = []
    for label in sorted(before, reverse=True):
        if len(windows) >= n_windows:
            break
        try:
            chain = chain_for_target(before, label)
        except ValueError:
            continue
        t1, *earlier = [as_date(f.filing_date) for f in chain["context_filings"]]
        if all(d <= t1 for d in earlier) and t1 < as_date(chain["target"].filing_date):
            windows.append(chain)
        else:
            log_only(f"    {ticker}: historical window {label} skipped (filed out of order)")
    return windows[::-1]

def form_of(f):
    try:
        return str(getattr(f, "form", "") or "").upper()
    except Exception:
        return ""
