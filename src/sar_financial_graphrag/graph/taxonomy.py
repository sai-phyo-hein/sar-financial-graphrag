"""Closed action taxonomy: matches across companies; the free text stays as the description."""
from __future__ import annotations

import re

ACTION_TAXONOMY = {
    "PRICE_INCREASE":      r"price (increase|rise|hike)|raised prices|(increas|rais)(ed|ing) (our |its |selling )*prices|pricing action|higher (selling )?prices",
    "PRICE_DECREASE":      r"price (decrease|cut|reduction)|lower(ed)? prices|discount",
    "CAPACITY_EXPANSION":  r"capacity|new (plant|facility|line|store|branch)|expan(d|sion) (of )?(production|capacity|facilit)|opened|opening of\b|(?:construct|expand)(?:ed|ing) (?:[\w'\u2019-]+ ){0,5}(?:facilit|plant|factory|locations|headquarters)|expansion of .{0,50}\b(?:headquarters|center)\b|center infrastructure",
    "CAPACITY_REDUCTION":  r"closure|clos(?:e|ed|ing) (?:[\w'\u2019&.-]+ ){0,5}(stores?|plants?|factor|warehouse|facilit|branch|sites?|locations?|offices?|restaurants?|communit|center|campus)|shut ?down|idled?|consolidat(e|ed|ing|ion of) (?:\w+ ){0,2}(facilit|plant|operation|site|branch|store|warehouse)",
    "ACQUISITION":         r"acqui(re|red|sition)|merg(er|ed)|purchase of|bought",
    "DIVESTITURE":         r"divest|sold (the|its)|disposal|sale of (?:[\w-]+ ){0,4}(business|segment|unit|interest|stake|subsidiary|division)\b|exit(ed)? (the )?(business|segment)",
    "MARKET_ENTRY":        r"enter(ed|ing)? (the |a )?(new )?market|expanded into|launched in|(?:began|announced) service to|new (geograph|region|countr)",
    "MARKET_EXIT":         r"exit(ed)? (the )?market|withdr(ew|aw)|w(?:i|ou)nd(?:ing)?[- ]?down (?:of )?(?:[\w.-]+ ){0,4}(?:operations|business|portfolio|programs?)|ceased? (?:[\w-]+ ){0,4}(?:operations|operational activities|originations)",
    "PRODUCT_LAUNCH":      r"launch|introduc(ed|tion)|new product|released (?!on\b)|beg[au]n shipping",
    "PRODUCT_DISCONTINUE": r"discontinu(?!ed operations|ed treatment)|phase[- ]?out|end of life|wind[- ]?down (?:[\w-]+ ){0,5}platform",
    "COST_PROGRAM":        r"cost (reduction|saving|cutting)|restructur|efficiency program|headcount|layoff|workforce reduction|reduction in (?:force|workforce)",
    "CAPEX_INVESTMENT":    r"capital (expenditure|investment|project)|invest(ed|ment) in (property|plant|equipment|infrastructure|technology)|purchased? (?:[$\w.]+ ){0,5}(?:property|equipment|real property|capital items)",
    "R_AND_D":             r"research and development|r&d|clinical|trial|development program",
    "MARKETING_PUSH":      r"marketing(?! authori)|advertis|promotion|brand campaign",
    "FINANCING":           r"debt (issuance|offering)|(convertible|senior|secured|remaining [\d.]+%) notes|redemption of|credit (?:facility|agreement)|loan agreement|notes? offering|refinanc|term loan|borrow(?:s|ed|ings?)?\b|factoring|receivables? purchase|facility agreement|preferred (?:stock|shares)|preference shares|(?:issued|redeem|redeemed|repaid|repurchased|settled) .{0,80}\bnotes\b|repaid .{0,60}\boutstanding|asset[- ]backed securities|exchange offer\b(?! registration)|underwriting agreement|(?:term|credit|atm|loan|revolving) facility|at-the-market|line of credit|term debt|sold (?:certain )?accounts receivable|unsecured notes|(?:private|public|secondary|equity|debt) offering|private placement|forward sale agreement|(?:interest rate|currency) swap",
    "BUYBACK":             r"purchased (?:an additional |approximately )?[\d.,]+ (?:million )?(?:of our )?shares|shares of (?:our )?common stock were purchased|(?:share|stock) repurchase|repurchase(?!d? (?:agreement|(?:[$\w.]+ ){0,3}loans?))|buyback",
    "DIVIDEND_CHANGE":     r"dividend (increase|raise|cut|suspen)|(increas|rais|cut|reduc|suspend)(e|ed|ing)? (our |its |the |quarterly |cash )*dividend|declared (a |an )?(increased |special )?dividend",
    "GUIDANCE_RAISE":      r"raised (its )?guidance|increased (its )?(full[- ]year )?(guidance|outlook)",
    "GUIDANCE_CUT":        r"lowered (its )?guidance|reduced (its )?(full[- ]year )?(guidance|outlook)|withdrew guidance",
    "LEADERSHIP_CHANGE":   r"appoint(ed|ment)|named (a )?new (ceo|cfo|chief)|resign|succession|retired as|executive transition",
    "REGULATORY_FILING":   r"rate case|regulatory (approval|filing)|tariff|filed with the (commission|fda)|marketing authori[sz]ation|new drug application|\bs?NDA\b|\bMAA\b|\bBLA\b|510\(k\)|approved in the (?:u\.?s|united states|eu)|approved by the (?:u\.?s\.? )?(?:fda|food and drug)",
    "PARTNERSHIP":         r"partner(?!ship units?|s\b)|joint venture|alliance|collaborat|agreement with",
    "CONTRACT_WIN":        r"awarded|contract (win|award)|signed (a )?contract|new customer",
    "LITIGATION":          r"lawsuit|litigation|settlement|settled (?:[\w'\u2019-]+ ){0,5}(?:claims?|cases?|actions?|dispute|matter|complaint)|legal proceeding",
}
# Phrases that say the type outright; tried on the quote before the keywords, which name other things in the same sentence
_SAID_OUTRIGHT = [(k, re.compile(v, re.I)) for k, v in (
    ("DIVESTITURE", r"\bagreements? to (?:sell|divest)\b(?!.*(?:shares of|\bnotes\b|receivable|loans))"
                    r"|\b(?:completed|closed|announced) (?:the|its|our) (?:final close of the |previously announced )*(?:sale|divestiture) of\b(?!.*(?:\bnotes\b|shares of|stock\b|securities|loans))"
                    r"|\bsold\b.{0,60}\b(?:royalty|business|subsidiary|equity interest)\b"
                    r"|\bexit(?:ed|ing)? (?:the |our |its |a )?(?:[\w%-]+ ){0,3}(?:business|segment|ownership)\b"),
    ("ACQUISITION", r"\bagreements? to (?:acquire|purchase)\b(?!.*(?:shares of (?:our|common|class)|\bnotes\b|receivable|loans))"
                    r"|\bpurchased (?:the |a )?(?:remaining |additional )?(?:[\d.]+% )?(?:remaining |equity |ownership )*(?:interest|stake) in\b"
                    r"|\b(?:completed|closed) (?:the|its|our) (?:previously announced )?(?:acquisition|merger|purchase) of\b"
                    r"|\bcompleted (?:[\w'\u2019]+ ){1,3}business combination\b"),
)]
# whole-word starts: "trial" is not in "industrial", "purchase of" not in "repurchase of"
_ACTION_RX = {k: re.compile(rf"\b(?:{v})", re.I) for k, v in ACTION_TAXONOMY.items()}


def classify_action(predicate, obj_name, extra_text=""):
    """Keyword-map a free-form action triple to a taxonomy type (the extractor may also emit
    ``action_type=`` directly; the caller checks that first)."""
    text = f"{predicate.replace('_', ' ')} {obj_name} {extra_text}"
    for k, rx in _SAID_OUTRIGHT:
        if rx.search(text):
            return k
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
