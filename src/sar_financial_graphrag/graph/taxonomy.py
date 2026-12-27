"""Closed action taxonomy: matches across companies; the free text stays as the description."""
from __future__ import annotations

import re

ACTION_TAXONOMY = {
    "PRICE_INCREASE":      r"price (increase|rise|hike)|raised prices|(increas|rais)(ed|ing) (our |its |selling )*prices|pricing action|higher (selling )?prices",
    "PRICE_DECREASE":      r"price (decrease|cut|reduction)|lower(ed)? prices|discount",
    "CAPACITY_EXPANSION":  r"capacity|new (plant|facility|line|store|branch)|expan(d|sion) (of )?(production|capacity|facilit)|opened",
    "CAPACITY_REDUCTION":  r"clos(ed|ure|ing)|close (?:\w+ ){0,3}(stores?|plants?|facilit|branch|sites?|locations?)|shut ?down|idled?|consolidat(e|ed|ing|ion of) (?:\w+ ){0,2}(facilit|plant|operation|site|branch|store|warehouse)",
    "ACQUISITION":         r"acqui(re|red|sition)|merg(er|ed)|purchase of|bought",
    "DIVESTITURE":         r"divest|sold (the|its)|disposal|sale of (?:[\w-]+ ){0,4}(business|segment|unit|interest|stake|subsidiary|division)\b|exit(ed)? (the )?(business|segment)",
    "MARKET_ENTRY":        r"enter(ed|ing)? (the |a )?(new )?market|expanded into|launched in|new (geograph|region|countr)",
    "MARKET_EXIT":         r"exit(ed)? (the )?market|withdr(ew|aw)|discontinued operations in|w(?:i|ou)nd(?:ing)?[- ]?down (?:of )?(?:[\w-]+ ){0,3}operations",
    "PRODUCT_LAUNCH":      r"launch|introduc(ed|tion)|new product|released|beg[au]n shipping",
    "PRODUCT_DISCONTINUE": r"discontinu|phase[- ]?out|end of life",
    "COST_PROGRAM":        r"cost (reduction|saving|cutting)|restructur|efficiency program|headcount|layoff|workforce reduction",
    "CAPEX_INVESTMENT":    r"capital (expenditure|investment|project)|invest(ed|ment) in (plant|equipment|infrastructure|technology)",
    "R_AND_D":             r"research and development|r&d|clinical|trial|development program",
    "MARKETING_PUSH":      r"marketing|advertis|promotion|brand campaign",
    "FINANCING":           r"debt (issuance|offering)|(convertible|senior|secured|remaining [\d.]+%) notes|redemption of|credit (?:facility|agreement)|loan agreement|notes? offering|refinanc|term loan|borrow",
    "BUYBACK":             r"repurchase|buyback",
    "DIVIDEND_CHANGE":     r"dividend (increase|raise|cut|suspen)|(increas|rais|cut|reduc|suspend)(e|ed|ing)? (our |its |the |quarterly |cash )*dividend|declared (a |an )?(increased |special )?dividend",
    "GUIDANCE_RAISE":      r"raised (its )?guidance|increased (its )?(full[- ]year )?(guidance|outlook)",
    "GUIDANCE_CUT":        r"lowered (its )?guidance|reduced (its )?(full[- ]year )?(guidance|outlook)|withdrew guidance",
    "LEADERSHIP_CHANGE":   r"appoint(ed|ment)|named (a )?new (ceo|cfo|chief)|resign|succession",
    "REGULATORY_FILING":   r"rate case|regulatory (approval|filing)|tariff|filed with the (commission|fda)|approved by the (?:u\.?s\.? )?(?:fda|food and drug)",
    "PARTNERSHIP":         r"partner|joint venture|alliance|collaborat|agreement with",
    "CONTRACT_WIN":        r"awarded|contract (win|award)|signed (a )?contract|new customer",
    "LITIGATION":          r"lawsuit|litigation|settle(d|ment)|legal proceeding",
}
# whole-word starts: "trial" is not in "industrial", "purchase of" not in "repurchase of"
_ACTION_RX = {k: re.compile(rf"\b(?:{v})", re.I) for k, v in ACTION_TAXONOMY.items()}


def classify_action(predicate, obj_name, extra_text=""):
    """Keyword-map a free-form action triple to a taxonomy type (the extractor may also emit
    ``action_type=`` directly; the caller checks that first)."""
    text = f"{predicate.replace('_', ' ')} {obj_name} {extra_text}"
    for k, rx in _ACTION_RX.items():
        if rx.search(text):
            return k
    return "OTHER_ACTION"


def action_type(raw, predicate, obj_name):
    """The taxonomy type of an action. The extractor's own ``action_type`` counts only if it is a type of the
    closed taxonomy (or OTHER_ACTION: the quote was read and matched none); anything else is classified from
    the text, so no invented type becomes a node."""
    k = re.sub(r"[^A-Z]+", "_", str(raw or "").upper()).strip("_")
    return k if k in ACTION_TAXONOMY or k == "OTHER_ACTION" else classify_action(predicate, obj_name)
