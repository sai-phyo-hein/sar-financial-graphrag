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

def revenue_value(filing_obj):
    """First non-NaN value (most recent period) of the highest-priority revenue concept, or None."""
    import pandas as pd
    try:
        df = income_statement_df(filing_obj)
    except Exception as e:
        log_only(f" revenue: no income statement ({e})")
        return None
    label_col = find_label_column(df)
    numeric_cols = numeric_value_columns(df, label_col)
    if label_col is None or not numeric_cols:
        return None
    for want in REVENUE_CONCEPT_PRIORITY:
        for _, row in df.iterrows():
            concept = str(row[label_col]).lower().replace("_", "").replace("-", "").replace(" ", "")
            if want in concept:
                for col in numeric_cols:
                    if not pd.isna(row[col]):
                        return float(row[col])
    return None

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

def build_sar_texts(filing_chain, company_metadata):
    """Situation/Action text over the 4 consecutive quarters before T, oldest-first
    (T-4 ... T-1), each block tagged with its fiscal (year, quarter).

    revenue_prev = N (T-8), revenue_n = S (T-4), revenue_next = T.
    """
    ctx = list(zip(filing_chain["context_labels"], filing_chain["context_filings"]))[::-1]
    situation_parts, action_parts = [], []
    for (fy, q), f in ctx:
        tag = f"FY{fy} Q{q}"
        fobj = f.obj()
        situation_parts.append(f"=== {tag} ({as_date(f.filing_date)}) ===\n{clean_statement_text(income_statement_df(fobj))}")
        try:
            situation_parts.append(f"=== {tag} balance sheet ===\n{clean_statement_text(statement_df(fobj.financials, 'balance_sheet'))}")
        except Exception as e:
            log_only(f"    {tag} balance sheet unavailable: {e}")
        action_parts.append(f"=== {tag} MD&A ({as_date(f.filing_date)}) ===\n{extract_mda_text(fobj)}")
    return {
        "situation_text": "\n\n".join(situation_parts)[:cfg.MAX_CONTEXT_CHARS],
        "action_text": "\n\n".join(action_parts)[:cfg.MAX_CONTEXT_CHARS],
        "revenue_prev": revenue_value(filing_chain["naive_baseline"].obj()),
        "revenue_n": revenue_value(filing_chain["yoy_baseline"].obj()),
        "revenue_next": revenue_value(filing_chain["target"].obj()),
        "company_metadata": company_metadata,
    }
