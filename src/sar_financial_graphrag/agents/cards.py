"""Case cards: a compact, readable rendering of one case (notebook section 7d)."""
from __future__ import annotations

import re

from .. import config as cfg
from ..graph.taxonomy import action_type
from ..state import STATE
from ..utils import as_date, fmt_val
from .explore import kind_label, pred_label
from .question import question_line

_REV_HINT = re.compile(r"revenue|sales|netsales|topline", re.I)
_NOT_REV = re.compile(r"cost ?of|costs ?and|for-?sale|deferred|unearned", re.I)      # "AvailableForSaleSecurities" is not sales
ISO_RE = re.compile(r"^(19|20)\d{2}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
YEAR_RE = re.compile(r"(19|20)\d{2}")
_BASE_NAME = re.compile(r" \[(?:FY, 10-K|Q, 10-Q)\]")   # period suffix added by metric_rows


def is_revenue_like(name):
    return bool(_REV_HINT.search(name)) and not _NOT_REV.search(name)


def canon_metric(raw):
    """Canonical metric name via the entity registry (identity if unknown)."""
    R = STATE.registries.get("entity")
    if R is not None and raw in R.cache:
        return R.canonical_name.get(R.canon(R.cache[raw]), raw)
    return raw


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def safe_iso(x):
    """'2024-06-30' -> date; anything malformed ('2024-06--3', '12/3', '2024') -> None."""
    s = str(x).strip()[:10] if x is not None else ""
    if not ISO_RE.match(s):
        return None
    try:
        return as_date(s)
    except Exception:
        return None


def year_int(x):
    """First 4-digit year inside any messy value ('09/2024', 2024.0) -> int or None."""
    if x is None:
        return None
    m = YEAR_RE.search(str(x))
    return int(m.group(0)) if m else None


def plabel(p):
    """Period label: YYYY-MM-DD for a well-formed period_end, else the year."""
    d = safe_iso(p.get("period_end"))
    if d:
        return d.isoformat()
    y = year_int(p.get("reference_year")) or year_int(p.get("period_end"))
    return str(y) if y else None


def is_date_label(label):
    return isinstance(label, str) and bool(ISO_RE.match(label))


def metric_rows(triples):
    """triples -> {canonical metric: {periods, yoy, pred, role, label, text, stmt}}. Statement
    facts (deterministic, period-exact) take precedence over LLM numbers for the same metric, so
    a metric never mixes 3-month and 12-month figures."""
    rows = {}
    for t in triples:
        o = t["object"]
        p = t.get("properties", {})
        name = canon_metric(o["name"].strip())
        pt = p.get("period_type")
        if pt == "annual":
            name += " [FY, 10-K]"
        elif pt == "quarterly":
            name += " [Q, 10-Q]"
        if (p.get("role") or "") == "result":
            name += " (next period)"
        kind = action_type(p.get("action_type"), t["predicate"], o["name"]) if p.get("role") == "action" else None
        r = rows.setdefault(name, {"atype": kind, "periods": {}, "yoy": {}, "pred": t["predicate"], "role": p.get("role") or "other",
                                   "label": o.get("label") or "Entity", "text": [], "stmt": False})
        is_stmt = p.get("source") == "statement"
        lab, v = plabel(p), num(p.get("value"))
        if v is None:
            if not is_stmt:
                r["text"].append(t["predicate"])
            continue
        if is_stmt:
            if not r["stmt"]:
                r["periods"], r["yoy"], r["stmt"] = {}, {}, True
            r["periods"].setdefault(lab, v)
            if num(p.get("yoy_pct")) is not None:
                r["yoy"][lab] = num(p["yoy_pct"])
        elif not r["stmt"]:
            r["periods"].setdefault(lab or "n/a", v)
            if num(p.get("change_pct")) is not None and lab:
                r["yoy"][lab] = num(p["change_pct"])
    return rows


def yoy(r):
    """(latest_pct, latest_label, prev_pct or None): stated YoY when present, else computed on
    same-period pairs (~1 year apart) or consecutive years."""
    per = r["periods"]
    labels = sorted(lab for lab in per if lab and lab != "n/a")
    if not labels:
        return None
    pcts = []
    if r["yoy"]:
        for lab in sorted(r["yoy"]):
            pcts.append((r["yoy"][lab], lab))
    else:
        for i, lab in enumerate(labels):
            prev = None
            if is_date_label(lab):
                d = safe_iso(lab)
                for l2 in labels[:i]:
                    d2 = safe_iso(l2)
                    if d and d2 and abs((d - d2).days - 365) <= 20:
                        prev = l2
            elif i > 0 and labels[i - 1].isdigit() and lab.isdigit() and int(lab) - int(labels[i - 1]) == 1:
                prev = labels[i - 1]
            if prev is not None and per[prev] not in (None, 0):
                pcts.append(((per[lab] - per[prev]) / abs(per[prev]) * 100, lab))
    if not pcts:
        return None
    latest = pcts[-1]
    return latest[0], latest[1], (pcts[-2][0] if len(pcts) > 1 else None)


def fmt_metric_line(name, r, strip_roles, hide_kind=None):
    per = r["periods"]
    parts = [f"{name} [{kind_label(r['label'], strip_roles if hide_kind is None else hide_kind)}]"]
    if per:
        labs = sorted((lab for lab in per if lab), reverse=True)[:3]
        parts.append(" ".join(f"{lab[:7] if is_date_label(lab) else lab}:{fmt_val(per[lab])}" for lab in labs))
        yy = yoy(r)
        if yy:
            s = f"YoY {yy[0]:+.1f}% @{yy[1][:7]}"
            if yy[2] is not None:
                s += f" (YoY one period before {yy[2]:+.1f}%)"
            parts.append(s)
    else:
        parts.append(pred_label(r["pred"], strip_roles))
    if r.get("atype"):
        parts.append(f"linked to {r['atype']}")
    if not strip_roles:
        parts.append(f"role={r['role']}")
    return " | ".join(parts)


def case_card(triples, strip_roles, header, outcome=None, max_metrics=None, max_actions=None, shuffle=None, ticker=None,
              question=None, states=()):
    """The revenue line that is scored first (``question``), then revenue-like metrics, newest first, with YoY deltas.
    A precedent's card also states its own question in numbers, as in every arm. Both graph arms
    get the same facts in the same order; only the SAR arm gets the role headings and tags.
    ``states``: the case's situation types. They and the action types are the nodes that companies share, so they come
    first in their group. ``shuffle`` (a ``RoleShuffle``, with ``ticker``): the same facts under randomly assigned headings."""
    max_metrics = cfg.CARD_MAX_METRICS if max_metrics is None else max_metrics
    max_actions = cfg.CARD_MAX_ACTIONS if max_actions is None else max_actions
    rows = metric_rows(triples)
    scored = canon_metric(question["concept"]) if question else None

    def _score(kv):
        name, r = kv
        latest = max((year_int(lab) or 0 for lab in r["periods"] if lab and lab != "n/a"), default=0)
        return (0 if _BASE_NAME.sub("", name) == scored else 1 if is_revenue_like(name) else 2, 0 if r["stmt"] else 1, -latest, 0 if r["periods"] else 1)

    sit = sorted([kv for kv in rows.items() if kv[1]["role"] not in ("action", "result")], key=_score)
    act = sorted([kv for kv in rows.items() if kv[1]["role"] == "action"], key=_score)
    kinds = list(dict.fromkeys(r["atype"] for _, r in act))
    nth = {k: iter(range(len(act))) for k in kinds}                  # one of each type before a second of any
    act = [kv for _, kv in sorted(((next(nth[kv[1]["atype"]]), kv) for kv in act), key=lambda x: x[0])]
    linked = {"situation": list(states), "action": kinds}
    res = sorted([kv for kv in rows.items() if kv[1]["role"] == "result"], key=_score) if outcome is not None else []
    # facts from the text ("Belbuca revenue") must not push the statement figures off the card
    extra = {name for name, _ in [kv for kv in sit if not kv[1]["stmt"]][cfg.CARD_MAX_TEXT_FACTS:]}
    n_stmt = sum(r["stmt"] for _, r in sit)
    if n_stmt + cfg.CARD_MAX_TEXT_FACTS >= max_metrics:
        sit = [kv for kv in sit if kv[0] not in extra]
    sit, act = sit[:max_metrics], act[:max_actions]
    if shuffle is not None:
        # chosen by true role first, so this arm sees exactly the facts the other graph arms see
        facts = []
        for name, r in sit + act:
            role = shuffle.role(ticker, _BASE_NAME.sub("", name), r["role"])
            facts.append((name, {**r, "role": role, "pred": shuffle.relation(r["pred"], role)}))
        sit = [f for f in facts if f[1]["role"] != "action"]
        act = [f for f in facts if f[1]["role"] == "action"]
        roles = [(n, shuffle.role(ticker, n, true)) for true, names in linked.items() for n in names]
        linked = {role: [n for n, r in roles if r == role] for role in linked}
    link_lines = {role: [f"    linked to: {', '.join(names)}"] if names else [] for role, names in linked.items()}
    hide_kind = strip_roles or shuffle is not None
    lines = [header + (f"  ->  OUTCOME = {outcome}" if outcome is not None else "")]
    if outcome is not None:
        lines.append("  " + question_line(question))
    if strip_roles:
        # exactly the facts the SAR card shows, in the same order, without the tags: the two graph
        # arms differ only in the typing, not in which facts they see or where they see them
        for role, facts in (("situation", sit), ("action", act)):
            lines += link_lines[role] + ["    " + fmt_metric_line(name, r, True) for name, r in facts]
        if res:
            lines.append("  what followed (the following period, known only after it was filed; FY = annual 10-K figures, "
                         "Q = quarterly 10-Q)")
            for name, r in res[:6]:
                lines.append("    " + fmt_metric_line(name, r, True))
    else:
        lines += ["  [SITUATION]", *link_lines["situation"]]
        for name, r in sit:
            lines.append("    " + fmt_metric_line(name, r, False, hide_kind))
        if act or link_lines["action"]:
            lines += ["  [ACTION]", *link_lines["action"]]
            for name, r in act:
                lines.append("    " + fmt_metric_line(name, r, False, hide_kind))
        if res:
            lines.append("  [RESULT]  (the following period, known only after it was filed; FY = annual 10-K figures, Q = quarterly 10-Q)")
            for name, r in res[:6]:
                lines.append("    " + fmt_metric_line(name, r, False))
    n_more = len(rows) - min(len(rows), max_metrics + max_actions)
    if n_more > 0:
        lines.append(f"  (+{n_more} more facts; use compare|metric= or neighbors for detail)")
    return "\n".join(lines)
