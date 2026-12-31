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
# Types without a keyword above. The extraction prompt does not list them, so its saved answers stay valid.
NEW_TYPES = ("REORGANIZATION", "LICENSE_OR_SUPPLY", "LEASE", "WORKFORCE_EXPANSION", "CONTRACT_CHANGE")
# Tried last, on verb, object and quote, for a decision that nothing above recognised. The order matters: the first match counts.
_FINER = [(k, re.compile(v, re.I)) for k, v in (
    ("LITIGATION", r"\b(?:derivative action|class action|filed (?:a )?(?:suit|complaint|claim)\b|(?:resolve|settle)d? (?:an? |the )?(?:investigation|dispute))"),
    ("BUYBACK", r"\bASR\b|accelerated share|\bpurchased (?:a total of )?[\d.,]+ (?:thousand |million )?shares\b|\breturn of capital to shareholders|capital return program|\bredeemed\b.{0,40}\b(?:common stock|partnership units)\b"),
    ("DIVIDEND_CHANGE", r"\b(?:adopt|approv|initiat|declar)\w* (?:[\w'\u2019-]+ ){0,6}(?:dividend policy|special (?:cash )?dividend)|\bsuspension of (?:\w+ )?dividends"),
    ("FINANCING", r"\b(?:revolver|bridge facilit|capped call|indenture|promissory note|royalty (?:purchase|transaction)|subordinated (?:debt|debentures|notes)|debt (?:agreement|financing)"
                  r"|indebtedness|lenders['\u2019]? commitments|loan modification|credit and guaranty|registration rights|equity financing|equity distribution|securities purchase agreement|financing agreement|balance sheet repositioning|warrants?\b)"
                  r"|\bmaturity date\b|\b(?:issued|repay|repaid|purchased|completed the issuance of|replaced)\b.{0,60}\b(?:notes?|debt|advances|debentures)\b"
                  r"|\bissued?\b.{0,50}\bshares\b|\b(?:issued|sold)\b.{0,60}\bcommon stock\b|\btender offer\b.{0,80}\bnotes\b|\bamended and restated the (?:\w+ )?facility\b|\bstock offering\b|\binvestor agreement\b|\bclosed the \w+ investment\b"),
    ("DIVESTITURE", r"\bdisposition of\b(?!.{0,20}(?:loans|securities))|\bsales? of\b.{0,60}\b(?:real estate|land|building|corporation|ltd|subsidiary)\b.{0,40}\bcompleted\b|\bsell\b.{0,60}\bbuilding\b"
                    r"|\bsale agreement\b(?<!purchase and sale agreement)|\bceased to have a controlling interest|\bspin[- ]?(?:off|co)\b|\bseparate the\b.{0,60}\bsegment\b|\btransferred the operations\b|\bexit(?:ed|ing)? of (?-i:[A-Z])"),
    ("ACQUISITION", r"\basset purchase agreement\b|\bpurchase and sale agreement\b|\bpurchased from\b.{0,60}\b(?:assets|business|stores)\b|\bmerger agreement\b|\bpurchased the (?-i:[A-Z]).{0,40}\bportfolio\b"),
    ("MARKET_EXIT", r"\b(?:suspend|ceas|clos|exit|wind)\w*\b.{0,30}\b(?:operations|doing business|business)\b.{0,30}\b(?:in|with)\b|\b(?:cessation of|completed residual origination)\b"
                    r"|\bwind\w*[- ]down\b.{0,60}\b(?:business|manufacturing|operations|platform)\b|\bshifting away from\b|\beliminating (?:these |certain )?services\b"),
    ("REGULATORY_FILING", r"\b(?:FDA|EMA|CHMP|MHLW|ANVISA|Ministry of Health|European Medicines Agency|Food and Drug|Type II variation|J-code|label (?:application|extension)|clearance)\b"
                          r"|\bapplication\b.{0,50}\b(?:approved|submitted)\b|\b(?:submitted|filed)\b.{0,40}\bapplication\b"),
    ("R_AND_D", r"\bphase [123]|\b(?:pilot|pediatric|open label|first-in-human|efficacy|safety|preclinical) (?:\w+ )?stud(?:y|ies)\b|\bIND application|\bpatient enrollment\b"
                r"|\benrollment in\b.{0,30}\bstud|\binterim (?:data|results)\b|\bdrug candidates?\b|\bpatents?\b|\bresearch agreement\b|\bdose (?:escalation|expansion)\b|\bcompleted enrollment\b|\bwind down studies\b|\banti-tumor"),
    ("LICENSE_OR_SUPPLY", r"\b(?:licen[sc]e|supply|supplier|subcontracting|reseller|distribution|manufacturing services|sourcing|offtake)\b.{0,30}\b(?:agreements?|arrangements?|contracts?)\b"
                          r"|\bagreements? with (?:certain )?suppliers\b|\bcontract manufacturers?\b(?!ing)"),
    ("LEASE", r"\b(?:signed|entered|executed|extended|amended)\b.{0,60}\bleases?\b"),
    ("CONTRACT_WIN", r"\bwon (?:a|an|the)\b.{0,30}\b(?:project|contract|award)\b|\b(?:entered|executed|signed|extended|renewed)\b.{0,40}\b(?:contract(?: extension)?|agreement) with (?:the |a )?(?-i:[A-Z])(?!.{0,60}(?:Bank|Financial Institutions))|\bcontract extension\b"),
    ("CAPACITY_EXPANSION", r"\b(?:expand|establish|upgrad|built)\w*\b.{0,60}\b(?:manufacturing|production|plants?|facilit(?:y|ies))\b|\bincreased store investments\b"
                           r"|\bexpansion\b.{0,80}\bfacilit(?:y|ies)\b.{0,30}\bcompleted\b|\bdeveloping\b.{0,60}\bdata center\b"),
    ("REORGANIZATION", r"\bintegrated into\b.{0,60}\b(?:segments?|business)\b|\b(?:transformation|optimi[sz]ation|realignment|turnaround|simplification) (?:program|plan|initiative|actions)"
                       r"|\boptimi[sz]e\b.{0,60}\b(?:network|operations|footprint)\b|\borgani[sz]ational changes\b|\b(?:reallocat|align)\w* resources\b|\brelocat(?:e|ed|ing)\b|\breorgani[sz]ed\b|\bshift(?:ed|ing)?\b.{0,30}\bproduction\b|\bstreamlin\w* (?:our|the company)"
                       r"|\btransition\w*\b.{0,60}\b(?:third-party|stores|website|functions|operations|manufacturing)\b|\bconverted\b.{0,40}\bstores\b|\bstrategic plan\b|\bnew operating (?:model|structure)\b"),
    ("COST_PROGRAM", r"\breduc\w*\b.{0,40}\bworkforce\b|\breduction[- ]in[- ]force\b|\bfactory consolidation\b|\blowered\b.{0,40}\bexpenses?\b|\bfacility consolidation\b"),
    ("MARKET_ENTRY", r"\b(?:new|increased|additional|expansion of|return to)\b.{0,30}\b(?:service|routes?)\b|\bnew cities\b|\breturn to (?-i:[A-Z])"
                     r"|\bexpanded\b.{0,60}\b(?:presence|across (?-i:[A-Z])|additional (?:\w+ )?(?:states|countries|markets))|\bapproved to offer\b.{0,60}\bstates\b|\btarget client size\b|\bexpanded our end markets\b|\bestablished\b.{0,20}\bcommercial presence\b"),
    ("PRODUCT_LAUNCH", r"\b(?:began|begun|begin|started|initial|first)\b.{0,25}\b(?:commerciali[sz]ing|commerciali[sz]ation|shipments?|shipping|selling|commercial sales|accepting pre-orders)\b"
                       r"|\bintroducing new\b|\broll\w* out\b|\bannounced\b.{0,40}\bnew (?:product|solution|platform|service|version|co-?branded|premium)"),
    ("CAPEX_INVESTMENT", r"\bpurchased?\b.{0,40}\b(?:aircraft|airframes|land|building|vessels?|machinery|miners)\b|\bincreased purchases of property\b|\b(?:acquiring|invested in|developing)\b.{0,30}\b(?:land development|lots)\b"
                         r"|\b(?:implement|invest)\w*\b.{0,40}\b(?:technology|software|ERP|digiti[sz]ation|automation|AI)\b"),
    ("WORKFORCE_EXPANSION", r"\b(?:hired|expanded|added)\b.{0,40}\b(?:sales (?:force|team)|employees|headcount|bankers|advisors)\b|\bsales team was hired\b"),
    ("PRICE_DECREASE", r"\beliminated\b.{0,60}\bfees\b|\bcompetitive pricing adjustments\b"),
    ("PRICE_INCREASE", r"\bincrease[sd]?\b.{0,20}\blist prices?\b|\bimplemented\b.{0,30}\bmenu price"),
    ("MARKETING_PUSH", r"\bnaming rights\b|\bsponsorship\b|\btraffic-driving\b|\bTV commercials\b"),
    # what was still left was read once more, grouped by what was decided, and joined to the type that says the same
    ("BUYBACK", r"\bauthoriz\w*\b.{0,30}\$[\d.,]+ (?:million|billion)\b(?!.{0,60}\b(?:notes|debt|loan))|\b(?:P?PSU|NPP?SU|units)[-\w]*\b.{0,100}\bredeemed\b|\bpurchased shares of common stock\b"),
    ("FINANCING", r"\bcompleted an offering\b|\b(?:lower|reduc)\w*\b.{0,30}\b(?:outstanding )?debt\b|\b(?:terminate|settled)\b.{0,20}\b(?:swaps?|derivatives?)\b|\bswap was terminated\b|\bloan was repaid\b|\bissued\b.{0,40}\bterms? loans\b|\bcompleted\b.{0,15}\bIPO\b"),
    ("DIVESTITURE", r"\b(?:completed|closed) the sale of\b(?!.{0,40}\b(?:loans|securities|receivable))|\bdisposed of (?:a|an|our|the|its) \w+"),
    ("ACQUISITION", r"\bpurchased (?-i:[A-Z][\w&.' ]{2,40}, (?:Inc|LLC|Ltd|Corp))"),
    ("LICENSE_OR_SUPPLY", r"\blicensed from (?-i:[A-Z])|\blicensed (?:our|its) .{0,30}\bto\b"),
    ("CAPACITY_EXPANSION", r"\bcompleted (?:the|our|its) expansion\b"),
    ("MARKET_EXIT", r"\bexit of (?:the |our )?.{0,30}\bchannel\b"),
    ("CAPACITY_REDUCTION", r"\bexit(?:ed|ing)?\b.{0,60}\bfacilit(?:y|ies)\b"),
    ("CAPEX_INVESTMENT", r"\b(?:purchased|replaced)\b.{0,40}\b(?:miners?|Antminer|equipment|systems|fleet)\b|\b(?:implement(?:ed|ing)?|invest(?:ed|ing|ment in)?)\b.{0,60}\b(?:EHR|APIs?|e-commerce|digital)\b|\bdigital \w+ pilot\b"),
    ("R_AND_D", r"\bannounced\b.{0,40}(?:\bdata\b|\bresults from\b)|\binitiated? (?:a |the )?(?:(?:[\w-]+,? ){1,4}stud(?:y|ies)|(?-i:[A-Z]{3,}-\d))|\bwind-down of stud|\bclosed to enrollment\b"),
    ("REORGANIZATION", r"\brelocation\b|\bstrategic (?:review|alternatives)\b|\bcorporate conversion\b|\bpipeline prioriti[sz]ation"),
    ("COST_PROGRAM", r"\bimplement\w*\b.{0,40}\bmitigat|\bto mitigate the impact of higher\b"),
    ("MARKET_ENTRY", r"\bexpand(?:ed|ing)? (?:of )?.{0,40}\b(?:into|distribution|markets)\b|\bfirst platform company in\b|\bexpanded the availability of\b.{0,40}\bservice to\b|\bdiversify the markets\b|\bexpanded (?:our|its) global footprint\b"),
    ("CONTRACT_CHANGE", r"\b(?:terminat|amend|extend|renew|renegotiat|restat)\w*\b.{0,60}\b(?:agreements?|contracts?|arrangements?|MSA|leases?)\b|\b(?:agreements?|contracts?|MSA)\b.{0,60}\b(?:terminated|amended|extended|renewed)\b"
                        r"|\bentered into (?:the |an? )?(?:\w+ )?amendment\b"),
)]
# no decision of the company, whatever words follow: share counts in a charter, pay in stock, others' investments, amounts that rose
_NOT_A_DECISION = re.compile(r"\bauthorized to issue\b|\bequity award|\bstock purchase plan\b|\bfirms like ours\b|\bour customers['\u2019]|\bOPEC|\bletters? of credit\b|\bonly FDA\b"
                             r"|\blease portfolio\b|\bincrease in (?:the |facilit)|\bhave the option\b|\boption to\b"
                             r"|\bauthorized to write\b|\bissued under (?:our|its|the|[\w., ]{3,40}) equity|\bpotentially\b|\btrade agreements\b|\bindemnification agreements\b|\btransfer pricing\b"
                             r"|\bpolicy limits?\b|\bimpairment test", re.I)
# The keyword is there, but the sentence names no decision of this period: an earlier deal used as a label ("facilities acquired during
# the prior year", "stores opened for less than 14 months"), a condition, terms of a contract, bookkeeping, or somebody else's act
_ONLY_MENTIONED = re.compile(
    r"\bconsolidated (?:\w+ )?statements? of\b|\bin the event\b|\bwhen (?:we|our|[A-Z][\w., ]{2,40}?) (?:increase|implement|raise)s?\b|\b(?:investigating|evaluating|considering|exploring) (?:potential|possible)\b"
    r"|\bviews? on\b|\bavailable[- ]for[- ]sale\b|\bconvertible into\b|\bstock options\b|\bnegative opinion\b|\bemployment\b"
    r"|\b(?:facilit(?:y|ies)|stores?|compan(?:y|ies)|business(?:es)?|branches|restaurants|locations|loans|entities|investments?) (?:that were |we )?(?:acquired|opened|closed)(?: \(or \w+\))? (?:during|for|in|within|since|prior|before|after|subsequent|(?:january|february|march|april|may|june|july|august|september|october|november|december)\b)"
    r"|\b(?:newly|previously|recently|subsequently) (?:acquired|opened|closed)\b|\b(?:the|from|of|by|on|an|with) acquired (?!by\b)|^acquired (?:in-process|IPR|loans|non-)|\bacquisitions? completed\b|\battributable to (?:\w+ ){0,3}acqui"
    r"|\binvested significantly through\b|\bborrowed funds\b|\b(?:debt|securities|notes) issued by\b(?!.{0,30}\b(?:we|our|us|the company)\b)|\bborrowed as part of\b"
    r"|\b(?:liens?|guarantee|guarantor|security interests?|patch|collateral)\b.{0,80}\breleased\b|\breleased\b.{0,60}\b(?:liens?|guarantee|patch|collateral|escrow)\b"
    r"|\btariffs\b.{0,60}\b(?:by|government|administration)\b|\badvising that\b|\bcreation and adoption\b|\bnot at full capacity\b"
    r"|\bcustomers? had issued\b|\bon borrowed amounts\b|\bfuel price\b|\bexcise tax is\b|\bfiled a stipulation\b|\bmust repay\b|\bfor a key customer\b|\bcustomer program that launched\b"
    r"|\bwhich programs\b|\binvestment portfolio\b|\b(?:strategically aligned|seek to)\b|\bactivities related to\b|\bcontingent shares\b|\bfinal number of shares\b", re.I)
# A keyword of one type inside a decision of another
_RATHER = [(k, re.compile(v, re.I)) for k, v in (
    ("R_AND_D", r"\blaunch\w*\b.{0,30}\b(?:phase \d|clinical|trial|pharmacokinetic|stud(?:y|ies))\b"),
    ("COST_PROGRAM", r"\brestructuring (?:program|plan)\b.{0,40}\blaunch|\blaunch\w*\b.{0,40}\brestructuring\b"),
    ("WORKFORCE_EXPANSION", r"\b(?:increas|expand|grow)\w*\b.{0,60}\bheadcount\b"),
    ("CAPACITY_REDUCTION", r"\bcut(?:ting)? back\b.{0,50}\bcapacity\b|\breduc\w*\b(?!.{0,30}\b(?:borrowing|settlement)\b).{0,30}\bcapacity\b"),
    ("FINANCING", r"\bborrowing capacity\b|\b(?:debt|mortgage) repurchase\b|\brepurchase of\b(?!.{0,40}\bshares\b).{0,60}\b(?-i:Notes)\b"),
    ("MARKET_ENTRY", r"\bexpanded (?:our|its) end markets\b"),
)]
ACTION_TYPES = (*ACTION_TAXONOMY, *NEW_TYPES)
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
    return k if k in ACTION_TYPES or k == "OTHER_ACTION" else classify_action(predicate, obj_name)


def corrected_type(kind, obj_name, quote):
    """``kind`` as the quote supports it: None if the quote only mentions such an action, another type if it says so."""
    if kind is None or _ONLY_MENTIONED.search(quote or ""):
        return None
    text = f"{obj_name} | {quote or ''}"
    return next((k for k, rx in _RATHER if rx.search(text)), kind)


def finer_type(predicate, obj_name, quote):
    """The type of a decision that the taxonomy's keywords did not recognise, or None if its own quote does not say
    what kind of decision it is. There is no "other" type: a precedent for "other" is a precedent for nothing."""
    text = f"{predicate.replace('_', ' ')} {obj_name} | {quote or ''}"
    if _NOT_A_DECISION.search(text):
        return None
    return next((k for k, rx in _FINER if rx.search(text)), None)
