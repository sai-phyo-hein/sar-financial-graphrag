"""Statement extraction and the Situation/Action text for a case.

Statements are flattened wide-to-long, one self-contained line per (concept, period):
``<concept> was <value>, as of <period>.`` -- the quantitative graph layer parses these back.
"""
from __future__ import annotations

import re

from .. import config as cfg
from ..runtime import log_only, warn
from ..utils import as_date
from .filings import accession, read_report, reraise_if_unreachable

_XBRL_METADATA_COLUMNS = {"level", "weight", "abstract", "decimals", "scale",
                            "sign", "preferred_sign", "order", "depth"}

# Revenue is the company's TOTAL. A concept's family says what it measures; figures of different families
# are never compared. Within a family the first match in this order wins.
_TOTAL_REVENUE = ("revenues", "totalrevenues", "totalrevenue", "totalnetrevenues", "totalnetrevenue", "salesrevenuenet",
                  "revenue", "netrevenues", "netrevenue", "revenuesnetofinterestexpense")
# Only banks have these lines. Their contract revenue is fee income, a small part of revenue, so without a
# total line a bank is measured by net interest income (or, failing that, total interest income).
_BANK_LINES = ("noninterestincome", "interestanddividendincomeoperating")
_BANK_REVENUE = (("interestincomeexpensenet", "net interest income"), ("netinterestincome", "net interest income"),
                 ("interestanddividendincomeoperating", "interest income"), ("interestandfeeincome", "interest income"),
                 ("totalinterestincome", "interest income"))

# contain "revenue" but are not the company's revenue
_NOT_REVENUE = re.compile(r"costof|deferred|unearned|percent|nonoperating|otherrevenue|relatedpart")


def _local_name(concept):
    """us-gaap_SalesRevenueNet -> salesrevenuenet"""
    return re.sub(r"[^a-z0-9]", "", re.split(r"[_:]", str(concept), maxsplit=1)[-1].lower())


def _revenue_rank(name, is_bank):
    """(order, family) of a concept, or None if it is not a revenue measure."""
    if _NOT_REVENUE.search(name):
        return None
    if name in _TOTAL_REVENUE:
        return _TOTAL_REVENUE.index(name), "revenue"
    if is_bank:
        for i, (want, family) in enumerate(_BANK_REVENUE):
            if name == want:
                return 100 + i, family
        return None
    if name.startswith("revenuefromcontractwithcustomer"):
        return 50, "revenue"
    return (60, "revenue") if "revenue" in name else None


def company_totals(df):
    """The statement without its breakdown rows: edgartools repeats a concept once per segment or product
    under the same name, which can't be told apart from the company total once flattened to text."""
    return df[~df["dimension"].fillna(False).astype(bool)] if "dimension" in df.columns else df


def statement_df(financials_obj, name):
    import pandas as pd
    attr = getattr(financials_obj, name)
    obj = attr() if callable(attr) else attr
    if isinstance(obj, pd.DataFrame):
        return obj
    if hasattr(obj, "to_dataframe"):
        return obj.to_dataframe()
    raise TypeError(f"{name}: cannot get a DataFrame from {type(obj)}")

def income_statement_df(filing_obj):
    return statement_df(filing_obj.financials, "income_statement")

def find_label_column(df):
    for cand in ("concept", "label", "name", "line_item", "item", "account", "standard_concept"):
        for col in df.columns:
            if str(col).strip().lower() == cand:
                return col
    for col in df.columns:
        if df[col].dtype == object:
            return col
    return None

def numeric_value_columns(df, label_col):
    return [c for c in df.columns if c != label_col
            and str(c).strip().lower() not in _XBRL_METADATA_COLUMNS
            and str(df[c].dtype).startswith(("float", "int"))]

def clean_statement_text(df):
    """Wide-to-long: one line per (concept, period); the period goes LAST so it never fuses
    onto the entity name and each line survives chunk boundaries on its own."""
    import pandas as pd
    df = company_totals(df)
    label_col = find_label_column(df)
    numeric_cols = numeric_value_columns(df, label_col)
    if label_col is None or not numeric_cols:
        return df.to_string()
    clean = df[[label_col] + numeric_cols].dropna(how="all", subset=numeric_cols)
    lines = []
    for _, row in clean.iterrows():
        concept = row[label_col]
        for col in numeric_cols:
            val = row[col]
            if pd.isna(val):
                continue
            lines.append(f"{concept} was {val}, as of {col}.")
    return "\n".join(lines)

_SEP = r"[\s.:|\u2010-\u2015-]*"          # "Item 2.", "ITEM 2 \u2013", "Item 2:", table cells
_MDA_START = re.compile(rf"item\s*([27]){_SEP}management.{{0,2}}s\s+discussion", re.I)
_MDA_END = {"7": rf"item\s*7a{_SEP}quantitative|item\s*8{_SEP}(?:consolidated\s+)?financial\s+statements",
            "2": rf"item\s*3{_SEP}quantitative|item\s*4{_SEP}controls"}
_LINE = r"^[ \t|#*]*(?:part\s+i+\b[\s,.|\u2010-\u2015-]*)?"      # a heading starts its line; "see Item 8. Financial Statements" does not
# where a section whose own end is missing stops at the latest: any later part of the report
_NEXT_PART = re.compile(r"^[ \t|#*]*(?:item\s*(?:1|1a|3|4|5|6|7a|8|9|9a)\s*[.:|\u2010-\u2015-]|part\s+ii\b|signatures?\s*$|report\s+of\s+independent\s+registered"
                        r"|(?:condensed\s+)?(?:consolidated\s+)?(?:balance\s+sheets?|statements?\s+of\s+(?:income|operations|earnings))[^\n.]{0,40}$"
                        r"|notes\s+to\s+(?:the\s+)?(?:condensed\s+|unaudited\s+)*consolidated\s+financial\s+statements[^\n.]{0,40}$)", re.I | re.M)
MIN_MDA_CHARS = 1500                     # a table-of-contents row is a line or two; no real section is this short


_RULE_OR_PAGE = re.compile(r"[\s\u2500-\u257f_=*\u2022-]*\d{0,3}[\s\u2500-\u257f_=-]*")
_DISCLAIMER = re.compile(r"forward-looking statement|(?:should be|should) read (?:in conjunction|the following discussion)|not necessarily indicative of"
                         r"|supplement to gaap|private securities litigation reform act", re.I)


_ACCOUNTING_TITLE = re.compile(r"accounting (?:policies|estimates|pronouncements|standards)", re.I)
_ACCOUNTING_PARA = re.compile(r"accounting (?:polic|estimate|pronouncement|standard)|\bASU\b|\bFASB\b", re.I)


def _is_title(para):
    return len(para) < 160 and "\n" not in para and not re.search(r"[.;:,]$|\d{3}", para) and bool(re.search(r"[A-Za-z]{3}", para))


_BUSINESS_TITLE = re.compile(r"results of operations|overview|summary|financial condition|liquidity|income|merger|acquisition|business|outlook", re.I)


def drop_disclaimers(text, policies=True):
    """MD&A without ruled lines, page numbers, table padding and the standard disclaimers (forward-looking
    statements with their list of risk factors, "read in conjunction with", non-GAAP notices), and without the
    accounting policies: a section under a capitals title up to the next one, or single paragraphs about them. They come first in
    many filings and filled the whole text budget of some: the first trials saw nothing else of one bank."""
    out, in_list, in_policies = [], False, False
    for para in re.split(r"\n\s*\n", re.sub(r"[ \t\u00a0]{3,}", "  ", text)):
        lines = [ln for ln in para.split("\n") if not _RULE_OR_PAGE.fullmatch(ln)]
        body = "\n".join(lines).strip()
        if not body:
            continue
        if policies and _is_title(body):
            if body.isupper():
                in_policies = _ACCOUNTING_TITLE.search(body) is not None
            elif _BUSINESS_TITLE.search(body) and not re.search(r"acquisition accounting", body, re.I):
                in_policies = False
        if in_policies or _ACCOUNTING_PARA.search(body):
            continue
        if _DISCLAIMER.search(body):
            in_list = body.endswith((":", ";"))        # a list of risk factors follows
            continue
        if in_list or re.search(r";(?:\s*(?:and|or))?$", body):       # items of a list, also where its intro was not recognised
            in_list = re.search(r";(?:\s*(?:and|or))?$", body) is not None
            continue
        out.append(body)
    kept = "\n\n".join(out)
    # no title was recognised after the policies: better to read them than to lose the section
    return drop_disclaimers(text, policies=False) if policies and len(kept) < MIN_MDA_CHARS < len(text) else kept


def _section_end(full, start, end_rx):
    """(position, True if it is the section's own end). The next item's heading ends the section. A sentence that only
    mentions that item ("see Item 8. Financial Statements", in most 10-Ks) does not, unless nothing else is found."""
    m = re.compile(f"{_LINE}(?:{end_rx})", re.I | re.M).search(full, start)
    if m:
        return m.start(), True
    m = _NEXT_PART.search(full, start + MIN_MDA_CHARS) or re.compile(end_rx, re.I).search(full, start + MIN_MDA_CHARS)
    return (m.start(), False) if m else (len(full), False)


def extract_mda_text(filing_obj, max_chars=None):
    """The MD&A section. The title also appears in the table of contents and in cross-references (a 10-Q
    often points to "Item 7. Management's Discussion" of the last 10-K), so among the places where it
    starts a line the one followed by the longest section wins. A contents row never beats a real section,
    even one whose end is not recognised. Disclaimers are dropped before the cut to ``max_chars``
    (default ``MDA_MAX_CHARS``, 0 = no limit)."""
    max_chars = cfg.MDA_MAX_CHARS if max_chars is None else max_chars
    full = filing_obj.doc.text()
    found = []
    for m in _MDA_START.finditer(full):
        stop, own_end = _section_end(full, m.end(), _MDA_END[m.group(1)])
        heading = not full[full.rfind("\n", 0, m.start()) + 1:m.start()].strip(" \t|#*")
        found.append((stop - m.start() >= MIN_MDA_CHARS, heading, own_end, stop - m.start(), m.start(), stop))
    if not found or not max(found)[0]:     # no item number at the section itself: its title alone on a line
        for m in re.finditer(r"^[ \t|#*]*management.{0,2}s\s+discussion\s+and\s+analysis[^\n\d]*$", full, re.I | re.M):
            stop, own_end = _section_end(full, m.end(), "|".join(_MDA_END.values()))
            found.append((stop - m.start() >= MIN_MDA_CHARS, True, own_end, stop - m.start(), m.start(), stop))
    if not found:
        return full[8000:16000]                # no MD&A found: a sample past the cover pages, never the whole report
    *_, start, stop = max(found)
    text = drop_disclaimers(full[start:stop])
    return cap_text(text, max_chars) if max_chars else text

_PERIOD_COLUMN = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:\s*\((\w+)\))?$")

def current_period_column(cols):
    """(column, kind) of the filing's own reporting period: the latest end date and, where several
    columns share it, the full year of a 10-K, else the quarter, else year-to-date. Columns are named
    like edgartools names them: ``2025-06-30 (Q2)``, ``2025-06-30 (YTD)``, ``2024-12-31 (FY)``."""
    parsed = []
    for c in cols:
        m = _PERIOD_COLUMN.match(str(c).strip())
        if m:
            tag = (m.group(2) or "").upper()
            kind = {"FY": "annual", "YTD": "ytd", "": "plain"}.get(tag, "quarter")
            parsed.append((m.group(1), {"annual": 3, "quarter": 2, "plain": 1, "ytd": 0}[kind], c, kind))
    if not parsed:
        return (cols[0], "plain") if cols else (None, None)
    _, _, col, kind = max(parsed, key=lambda x: (x[0], x[1]))
    return col, kind

def revenue_candidates(filing_obj):
    """(kind, [(concept, value, family)]): revenue concepts with a value for the filing's OWN period, best
    first. A concept that only has a prior-year comparative is not a candidate."""
    import pandas as pd
    try:
        df = income_statement_df(filing_obj)
    except Exception as e:
        reraise_if_unreachable(e)
        log_only(f" revenue: no income statement ({e})")
        return None, []
    label_col = find_label_column(df)
    numeric_cols = numeric_value_columns(df, label_col)
    if label_col is None or not numeric_cols:
        return None, []
    df = company_totals(df)
    col, kind = current_period_column(numeric_cols)
    named = [(_local_name(row[label_col]), row[col]) for _, row in df.iterrows() if not pd.isna(row[col])]
    is_bank = any(n in _BANK_LINES for n, _ in named)
    ranked = {}
    for i, (name, value) in enumerate(named):
        rank = _revenue_rank(name, is_bank)
        if rank and name not in ranked:
            ranked[name] = (rank[0], i, float(value), rank[1])
    return kind, [(n, v, fam) for n, (_, _, v, fam) in sorted(ranked.items(), key=lambda kv: kv[1][:2])]

def revenue_value(filing_obj):
    """The filing's own-period value of its best revenue concept, or None."""
    _, cands = revenue_candidates(filing_obj)
    return cands[0][1] if cands else None

def comparable_revenues(*filing_objs):
    """One revenue figure per filing, measured the same way in all of them, so the label never
    subtracts different things: same period length, and the same concept whenever one is reported in
    every filing. Falls back to each filing's own best concept (a company can change its tag) if they are
    of the same family. Otherwise all None, which leaves the case without a label."""
    found = [revenue_candidates(f) for f in filing_objs]
    if any(not c for _, c in found):
        return [c[0][1] if c else None for _, c in found]
    if len({"quarter" if k == "plain" else k for k, _ in found}) > 1:   # untagged = a quarter of unusual length
        log_only(f" revenue: period lengths differ ({[k for k, _ in found]}) -- not comparable, no label")
        return [None] * len(found)
    values = [{n: v for n, v, _ in c} for _, c in found]
    best = [c[0] for _, c in found]
    if len({name for name, _, _ in best}) > 1:
        for concept, _, _ in found[-1][1]:
            if all(concept in v for v in values):
                return [v[concept] for v in values]
        if len({fam for _, _, fam in best}) > 1:
            log_only(f" revenue: concepts not comparable ({[n for n, _, _ in best]}), no label")
            return [None] * len(found)
        log_only(f" revenue: no shared concept ({[n for n, _, _ in best]}) -- using each filing's own")
    return [v for _, v, _ in best]

def drift_adjusted_sign(prev, base, current):
    """Binary target: sign of the drift-adjusted change (Ou & Penman 1989; Hunt, Myers & Myers
    2019; Chen et al. 2022), applied to REVENUE.

    prev = N (T-8), base = S (T-4), current = T.
    drift-adjusted change = (current - base) - (base - prev)
    "yes" if positive (the firm beat its own recent trend), else "no"; None if any is missing.
    """
    if prev is None or base is None or current is None:
        return None
    return "yes" if ((current - base) - (base - prev)) > 0 else "no"

def cap_text(text, limit):
    """At most ``limit`` characters, cut at a line end so no statement line is left half-written."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n", 0, limit + 1)
    return text[:cut if cut > 0 else limit]

def build_sar_texts(filing_chain, company_metadata):
    """Situation/Action text over the 4 consecutive quarters before T, oldest-first
    (T-4 ... T-1), each block tagged with its fiscal (year, quarter). STATEMENT_MAX_CHARS and
    MDA_MAX_CHARS cap each FILING, so the newest quarters are never cut off; a cut gives a warning.

    revenue_prev = N (T-8), revenue_n = S (T-4), revenue_next = T.
    """
    ctx = list(zip(filing_chain["context_labels"], filing_chain["context_filings"]))[::-1]
    situation_parts, action_parts = [], []
    for (fy, q), f in ctx:
        tag = f"FY{fy} Q{q}"
        fobj = read_report(f)
        block = f"=== {tag} ({as_date(f.filing_date)}) ===\n{clean_statement_text(income_statement_df(fobj))}"
        try:
            block += f"\n\n=== {tag} balance sheet ===\n{clean_statement_text(statement_df(fobj.financials, 'balance_sheet'))}"
        except Exception as e:
            reraise_if_unreachable(e)
            log_only(f"    {tag} balance sheet unavailable: {e}")
        who = f"{company_metadata.get('ticker', '?')} {tag}"
        if cfg.STATEMENT_MAX_CHARS and len(block) > cfg.STATEMENT_MAX_CHARS:
            warn(f"{who}: statements cut from {len(block)} to {cfg.STATEMENT_MAX_CHARS} characters (STATEMENT_MAX_CHARS)")
            block = cap_text(block, cfg.STATEMENT_MAX_CHARS)
        situation_parts.append(block)
        mda = extract_mda_text(fobj)
        if len(mda) < MIN_MDA_CHARS:
            warn(f"{who}: only {len(mda)} characters of MD&A found, so this filing gives almost no actions")
        elif cfg.MDA_MAX_CHARS and len(mda) > 0.98 * cfg.MDA_MAX_CHARS:
            warn(f"{who}: MD&A cut at {cfg.MDA_MAX_CHARS} characters (MDA_MAX_CHARS); its end was probably not recognised")
        log_only(f"    {who}: {len(mda)} characters of MD&A")
        action_parts.append(f"=== {tag} MD&A ({as_date(f.filing_date)}) ===\n{mda}")
    rev_prev, rev_n, rev_next = comparable_revenues(
        read_report(filing_chain["naive_baseline"]), read_report(filing_chain["yoy_baseline"]), read_report(filing_chain["target"]))
    return {
        # one text per filing, oldest first: a quarter shared by several cases is processed and paid for once
        "filing_ids": [str(accession(f) or f"{fy}Q{q}_{as_date(f.filing_date)}") for (fy, q), f in ctx],
        "situation_parts": situation_parts,
        "action_parts": action_parts,
        "situation_text": "\n\n".join(situation_parts),
        "action_text": "\n\n".join(action_parts),
        "revenue_prev": rev_prev,
        "revenue_n": rev_n,
        "revenue_next": rev_next,
        "company_metadata": company_metadata,
    }
