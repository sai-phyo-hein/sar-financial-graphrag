"""Statement extraction and the Situation/Action text for a case.

Statements are flattened wide-to-long, one self-contained line per (concept, period):
``<concept> was <value>, as of <period>.`` -- the quantitative graph layer parses these back.
"""
from __future__ import annotations

import re

from .. import config as cfg
from ..runtime import log_only
from ..utils import as_date

_XBRL_METADATA_COLUMNS = {"level", "weight", "abstract", "decimals", "scale",
                            "sign", "preferred_sign", "order", "depth"}

# Best-effort revenue concept priority (some bank filings have no plain "Revenue" line).
REVENUE_CONCEPT_PRIORITY = [
    "revenuefromcontractwithcustomer", "totalrevenue", "revenues", "revenue",
    "interestandfeeincome", "interestincomeexpensenet", "netinterestincome",
    "interestanddividendincomeoperating", "totalinterestincome"
]

# contain "revenue" but are not revenue
_NOT_REVENUE = re.compile(r"costof|deferredrevenue|percent")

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

def extract_mda_text(filing_obj, max_chars=8000):
    full = filing_obj.doc.text()
    item7 = [m.start() for m in re.finditer(r"item\s*7\.?\s*management.s\s+discussion", full, re.I)]
    item2 = [m.start() for m in re.finditer(r"item\s*2\.?\s*management.s\s+discussion", full, re.I)]
    if item7:
        matches, nxt = item7, r"item\s*7a\.?\s*quantitative|item\s*8\.?\s*financial\s+statements"
    elif item2:
        matches, nxt = item2, r"item\s*3\.?\s*quantitative"
    else:
        return full[8000:8000 + max_chars]
    start = matches[-1]
    m = re.search(nxt, full[start:], re.I)
    end = start + m.start() if m else start + max_chars
    return full[start:end][:max_chars]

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
    """(kind, [(concept, value)]): revenue concepts with a value for the filing's OWN period, by
    priority. A concept that only has a prior-year comparative is not a candidate."""
    import pandas as pd
    try:
        df = income_statement_df(filing_obj)
    except Exception as e:
        log_only(f" revenue: no income statement ({e})")
        return None, []
    label_col = find_label_column(df)
    numeric_cols = numeric_value_columns(df, label_col)
    if label_col is None or not numeric_cols:
        return None, []
    if "dimension" in df.columns:   # company totals only, never a segment's or product's revenue
        df = df[~df["dimension"].fillna(False).astype(bool)]
    col, kind = current_period_column(numeric_cols)
    out = {}
    for want in REVENUE_CONCEPT_PRIORITY:
        for _, row in df.iterrows():
            concept = str(row[label_col]).lower().replace("_", "").replace("-", "").replace(" ", "")
            if want in concept and not _NOT_REVENUE.search(concept) and not pd.isna(row[col]):
                out.setdefault(concept, float(row[col]))
    return kind, list(out.items())

def revenue_value(filing_obj):
    """The filing's own-period value of its highest-priority revenue concept, or None."""
    _, cands = revenue_candidates(filing_obj)
    return cands[0][1] if cands else None

def comparable_revenues(*filing_objs):
    """One revenue figure per filing, measured the same way in all of them, so the label never
    subtracts different things: same period length, and the same concept whenever one is reported in
    every filing. Falls back to each filing's own best concept (a company can change its tag). A
    period-length mismatch gives all None, which leaves the case without a label."""
    found = [revenue_candidates(f) for f in filing_objs]
    if any(not c for _, c in found):
        return [c[0][1] if c else None for _, c in found]
    if len({"quarter" if k == "plain" else k for k, _ in found}) > 1:   # untagged = a quarter of unusual length
        log_only(f" revenue: period lengths differ ({[k for k, _ in found]}) -- not comparable, no label")
        return [None] * len(found)
    values = [dict(c) for _, c in found]
    for concept, _ in found[-1][1]:
        if all(concept in v for v in values):
            return [v[concept] for v in values]
    log_only(f" revenue: no shared concept ({[c[0][0] for _, c in found]}) -- using each filing's own")
    return [c[0][1] for _, c in found]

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
    (T-4 ... T-1), each block tagged with its fiscal (year, quarter). MAX_CONTEXT_CHARS caps each
    FILING (as for historical cases, which have one), so the newest quarters are never cut off.

    revenue_prev = N (T-8), revenue_n = S (T-4), revenue_next = T.
    """
    ctx = list(zip(filing_chain["context_labels"], filing_chain["context_filings"]))[::-1]
    situation_parts, action_parts = [], []
    for (fy, q), f in ctx:
        tag = f"FY{fy} Q{q}"
        fobj = f.obj()
        block = f"=== {tag} ({as_date(f.filing_date)}) ===\n{clean_statement_text(income_statement_df(fobj))}"
        try:
            block += f"\n\n=== {tag} balance sheet ===\n{clean_statement_text(statement_df(fobj.financials, 'balance_sheet'))}"
        except Exception as e:
            log_only(f"    {tag} balance sheet unavailable: {e}")
        situation_parts.append(cap_text(block, cfg.MAX_CONTEXT_CHARS))
        action_parts.append(f"=== {tag} MD&A ({as_date(f.filing_date)}) ===\n{extract_mda_text(fobj)}")
    rev_prev, rev_n, rev_next = comparable_revenues(
        filing_chain["naive_baseline"].obj(), filing_chain["yoy_baseline"].obj(), filing_chain["target"].obj())
    return {
        "situation_text": "\n\n".join(situation_parts),
        "action_text": "\n\n".join(action_parts),
        "revenue_prev": rev_prev,
        "revenue_n": rev_n,
        "revenue_next": rev_next,
        "company_metadata": company_metadata,
    }
