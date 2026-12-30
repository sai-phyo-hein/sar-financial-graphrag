"""Pre-registered evaluation: base rate, Wilson CIs, balanced accuracy, MCC, abstentions, and the
ladder read as paired differences with an exact McNemar test. No external stats packages."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from .. import config as cfg
from ..runtime import say

ARMS = [("majority", "naive"), ("always yes", "always_yes"), ("trend rule", "trend_rule"), ("plaintext", "plaintext"), ("analogical", "analogical"), ("untyped", "simple_graph"),
        ("sar", "sar_graph")]
NO_MODEL = ("naive", "always_yes", "trend_rule")
CONTROL = ("shuffled", "shuffled_graph")   # secondary control arm, reported when it was run


def wilson(k, n, z=1.96):
    """Wilson CI for k/n -> (point, lo, hi). Robust at small n and near 0/1."""
    if n == 0:
        return (None, None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def majority_baseline(case_store, targets=()):
    """Majority class from HISTORICAL (precedent) cases only -- leakage-safe: the scored targets'
    own outcomes are excluded (``targets``: (ticker, situation_date) pairs)."""
    from ..utils import as_date
    skip = {(t, as_date(d)) for t, d in targets}
    counts = Counter(c["result"] for c in case_store
                     if c.get("result") in ("yes", "no")
                     and (c.get("ticker"), as_date(c["situation_date"]) if c.get("situation_date") else None) not in skip)
    if not counts:
        return None, None
    cls = counts.most_common(1)[0][0]
    return cls, counts[cls] / sum(counts.values())


def confusion(rows, pred_key, abstain_policy=None):
    """abstain_policy "incorrect": an abstention counts as the wrong class for the true label;
    "skip": attempted cases only (secondary)."""
    pol = abstain_policy or cfg.ABSTAIN_POLICY
    tp = tn = fp = fn = n_abs = 0
    for r in rows:
        a, p = r["actual"], r.get(pred_key)
        if a is None:
            continue
        if p is None:
            n_abs += 1
            if pol == "incorrect":
                if a == "yes":
                    fn += 1
                else:
                    fp += 1
            continue
        if p == "yes" and a == "yes":
            tp += 1
        elif p == "no" and a == "no":
            tn += 1
        elif p == "yes" and a == "no":
            fp += 1
        else:
            fn += 1
    return tp, tn, fp, fn, n_abs


def mcc(tp, tn, fp, fn):
    d = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / d if d else None


def balanced_accuracy(tp, tn, fp, fn):
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    return (tpr + tnr) / 2 if tpr is not None and tnr is not None else None


def mcnemar_exact(b, c):
    """Exact two-sided binomial test on discordant pairs (b = A only right, c = B only right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def clustered(diffs_by_firm, z=1.96, draws=10000, seed=0):
    """Firm-clustered inference on the mean paired difference: (ci95, p). The interval uses the cluster-
    robust variance; the p-value flips the sign of whole firms at random (under H0 the arms are
    exchangeable within a firm). Both allow any dependence between the targets of one firm."""
    sums = [sum(d) for d in diffs_by_firm]
    n, g = sum(len(d) for d in diffs_by_firm), len(sums)
    if g < 2:
        return None, None
    mean = sum(sums) / n
    se = math.sqrt(g / (g - 1) * sum((s - mean * len(d)) ** 2 for s, d in zip(sums, diffs_by_firm))) / n
    moving = [s for s in sums if s]
    if not moving:
        return (mean - z * se, mean + z * se), 1.0
    if len(moving) <= 13:   # few enough to enumerate
        totals = [0]
        for s in moving:
            totals = [t + x for t in totals for x in (s, -s)]
        p = sum(abs(t) >= abs(sum(moving)) for t in totals) / len(totals)
    else:
        rng = random.Random(seed)
        hits = sum(abs(sum(s if rng.random() < 0.5 else -s for s in moving)) >= abs(sum(moving)) for _ in range(draws))
        p = (hits + 1) / (draws + 1)
    return (mean - z * se, mean + z * se), p


def paired_delta_ci(rows, key_a, key_b, z=1.96, abstain_policy=None):
    """Accuracy(B) - Accuracy(A) on paired cases with a Wald CI on the paired differences.
    Primary rule pairs every scored case and counts an abstention as WRONG."""
    pol = abstain_policy or cfg.ABSTAIN_POLICY
    diffs, by_firm = [], defaultdict(list)
    for r in rows:
        if r["actual"] is None:
            continue
        pa, pb = r.get(key_a), r.get(key_b)
        if pol != "incorrect" and (pa is None or pb is None):
            continue
        diffs.append(int(pb is not None and pb == r["actual"]) - int(pa is not None and pa == r["actual"]))
        by_firm[r.get("ticker")].append(diffs[-1])
    n = len(diffs)
    if n == 0:
        return None
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / max(n - 1, 1)
    se = math.sqrt(var / n)
    b = sum(1 for d in diffs if d < 0)
    c = sum(1 for d in diffs if d > 0)
    ci_firm, p_firm = clustered(list(by_firm.values()), z)
    return {"n_paired": n, "delta": mean, "ci95": (mean - z * se, mean + z * se), "b_A_only": b, "c_B_only": c,
            "mcnemar_p": mcnemar_exact(b, c), "n_firms": len(by_firm), "ci95_firm_clustered": ci_firm, "p_firm_clustered": p_firm}


def independence_note(rows):
    """Several targets per firm are not independent: says which statistics allow for it."""
    scored = [r for r in rows if r.get("actual") is not None]
    n_firms = len({r.get("ticker") for r in scored})
    if len(scored) <= n_firms:
        return None
    return (f"{len(scored)} targets come from {n_firms} firms (several per firm), so they are not independent. "
            "Read the paired differences with their firm-clustered interval and p. The Wilson intervals and McNemar's "
            "p treat every target as independent and are too optimistic.")


def grounding_rate(rows, arm):
    """Share of the arm's yes/no decisions whose cited figures and precedent were found in the evidence
    it retrieved (the rest became abstentions). None if the arm made no decision."""
    checked = [g for g in ((r.get("grounded") or {}).get(arm) for r in rows) if g is not None]
    return sum(checked) / len(checked) if checked else None


def evaluate(rows):
    n_targets = sum(1 for r in rows if r["actual"] is not None)
    ev = {"abstain_policy": cfg.ABSTAIN_POLICY, "abstain_rate_flag": cfg.ABSTAIN_RATE_FLAG,
          "n_targets": n_targets, "n_firms": len({r.get("ticker") for r in rows if r["actual"] is not None}),
          "independence_note": independence_note(rows),
          "base_rate_yes": sum(1 for r in rows if r["actual"] == "yes") / max(1, n_targets),
          "arms": {}, "ladder": {}}
    has_control = any(CONTROL[1] in r for r in rows)
    arms = [(lbl, key) for lbl, key in ARMS if key == "naive" or key not in NO_MODEL or any(key in r for r in rows)]
    for lbl, key in arms + ([CONTROL] if has_control else []):
        tp, tn, fp, fn, n_abs = confusion(rows, key)
        n = tp + tn + fp + fn
        acc = wilson(tp + tn, n)
        tp2, tn2, fp2, fn2, _ = confusion(rows, key, "skip")
        n2 = tp2 + tn2 + fp2 + fn2
        ev["arms"][lbl] = {"scored": n, "abstained": n_abs, "abstain_rate": n_abs / max(n_targets, 1),
                           "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                           "accuracy": acc[0], "accuracy_ci95": (acc[1], acc[2]),
                           "balanced_accuracy": balanced_accuracy(tp, tn, fp, fn), "mcc": mcc(tp, tn, fp, fn),
                           "pred_yes_rate": (tp2 + fp2) / n2 if n2 else None,
                           "selective_accuracy": (tp2 + tn2) / n2 if n2 else None, "coverage": n2 / max(n_targets, 1),
                           "grounding_rate": grounding_rate(rows, key),
                           "agent_errors": sum(1 for r in rows if (r.get("errors") or {}).get(key)),
                           "flagged": n_abs / max(n_targets, 1) > cfg.ABSTAIN_RATE_FLAG}
    # the proposal's ladder: text floor -> analogical -> untyped graph -> SAR graph (only the last is H)
    ev["ladder"]["analogical_vs_plaintext (baseline)"] = paired_delta_ci(rows, "plaintext", "analogical")
    ev["ladder"]["untyped_vs_analogical (baseline: meta-path vs profile retrieval)"] = paired_delta_ci(rows, "analogical", "simple_graph")
    ev["ladder"]["untyped_vs_plaintext (baseline, confirm)"] = paired_delta_ci(rows, "plaintext", "simple_graph")
    ev["ladder"]["sar_vs_untyped (HYPOTHESIS H)"] = paired_delta_ci(rows, "simple_graph", "sar_graph")
    ev["ladder"]["sar_vs_majority"] = paired_delta_ci(rows, "naive", "sar_graph")
    for _, key in arms:       # what a forecast is worth without any model
        if key in ("always_yes", "trend_rule"):
            ev["ladder"][f"sar_vs_{key}"] = paired_delta_ci(rows, key, "sar_graph")
    # secondary control (not H): does the MEANING of the roles help, or only the headings and tags?
    ev["control"] = {
        "sar_vs_shuffled (meaning of the roles)": paired_delta_ci(rows, CONTROL[1], "sar_graph"),
        "shuffled_vs_untyped (formatting alone)": paired_delta_ci(rows, "simple_graph", CONTROL[1]),
    } if has_control else {}
    # stability check: H within each sector cohort (descriptive, never a separate test)
    cohorts = sorted({r["cohort"] for r in rows if r.get("cohort")})
    ev["sar_vs_untyped_by_cohort"] = {c: paired_delta_ci([r for r in rows if r.get("cohort") == c], "simple_graph", "sar_graph")
                                      for c in cohorts}
    ev["no_answer_because"] = {lbl: abstention_reasons(rows, key) for lbl, key in ARMS + ([CONTROL] if has_control else []) if key not in NO_MODEL}
    ev["secondary_attempted_by_both"] = {
        "analogical_vs_plaintext": paired_delta_ci(rows, "plaintext", "analogical", abstain_policy="skip"),
        "untyped_vs_analogical": paired_delta_ci(rows, "analogical", "simple_graph", abstain_policy="skip"),
        "untyped_vs_plaintext": paired_delta_ci(rows, "plaintext", "simple_graph", abstain_policy="skip"),
        "sar_vs_untyped": paired_delta_ci(rows, "simple_graph", "sar_graph", abstain_policy="skip"),
    }
    return ev


def _f(x, pct=False):
    if x is None:
        return "  n/a "
    return f"{x*100:5.1f}%" if pct else f"{x:6.3f}"


def abstention_reasons(rows, arm):
    """Why ``arm`` gave no answer: {"rejected by the grounding check" | "abstained itself" | "error": n}."""
    out = Counter()
    for r in rows:
        if r.get("actual") is not None and arm in r and r[arm] is None:
            key = ("error" if (r.get("errors") or {}).get(arm) else
                   "rejected by the grounding check" if (r.get("grounded") or {}).get(arm) is False else "abstained itself")
            out[key] += 1
    return dict(out)


def _firm_txt(d):
    if d.get("p_firm_clustered") is None:
        return ""
    lo, hi = d["ci95_firm_clustered"]
    return f"  | clustered by {d['n_firms']} firms: CI [{lo*100:+.1f}, {hi*100:+.1f}] p={d['p_firm_clustered']:.3f}"


def print_evaluation(ev, majority_class):
    say("\n" + "=" * 92)
    say(f"EVALUATION  |  targets={ev['n_targets']}  base rate(yes)={ev['base_rate_yes']:.2f}  majority='{majority_class}'  "
        f"|  PRIMARY rule: abstain = incorrect on all N; flag if abstain-rate > {cfg.ABSTAIN_RATE_FLAG:.0%}")
    say("=" * 92)
    say(f"{'arm':10s} {'abst':>5s} {'acc':>7s} {'95% CI':>16s} {'bal.acc':>8s} {'MCC':>7s} | "
        f"{'coverage':>8s} {'sel.acc':>8s} {'yes-rate':>9s} {'grounded':>9s} flag")
    for lbl in ev["arms"]:
        a = ev["arms"][lbl]
        lo, hi = a["accuracy_ci95"]
        ci = f"[{lo*100:4.0f}%,{hi*100:4.0f}%]" if lo is not None else "      n/a       "
        say(f"{lbl:10s} {a['abstained']:5d} {_f(a['accuracy'], 1):>7s} {ci:>16s} {_f(a['balanced_accuracy'], 1):>8s} "
            f"{_f(a['mcc']):>7s} | {_f(a['coverage'], 1):>8s} {_f(a['selective_accuracy'], 1):>8s} "
            f"{_f(a['pred_yes_rate'], 1):>9s} {_f(a['grounding_rate'], 1):>9s} {'!' if a['flagged'] else ''}")
    failed = {lbl: a["agent_errors"] for lbl, a in ev["arms"].items() if a["agent_errors"]}
    if failed:
        say(f"WARNING: agent runs that crashed (API or other error) are counted as wrong answers: {failed}. Rerun before reading results.")
    why = {lbl: w for lbl, w in ev["no_answer_because"].items() if w}
    if why:
        say("no answer because: " + "; ".join(f"{lbl}: " + ", ".join(f"{k} {n}" for k, n in w.items()) for lbl, w in why.items()))
    say("-" * 92)
    for name, d in [*ev["ladder"].items(), *((f"[secondary control] {k}", v) for k, v in ev["control"].items())]:
        if d is None:
            say(f"{name}: no paired cases")
            continue
        lo, hi = d["ci95"]
        say(f"{name}: Δacc={d['delta']*100:+.1f} pts  95% CI [{lo*100:+.1f}, {hi*100:+.1f}]  "
            f"discordant b={d['b_A_only']} c={d['c_B_only']}  McNemar exact p={d['mcnemar_p']:.3f}  (n={d['n_paired']}){_firm_txt(d)}")
    for c, d in ev["sar_vs_untyped_by_cohort"].items():
        if d:
            say(f"  sar_vs_untyped in {c}: Δacc={d['delta']*100:+.1f} pts (n={d['n_paired']}, {d['n_firms']} firms; descriptive)")
    say("Secondary (attempted-by-both pairing): " + "; ".join(
        f"{k} Δ={d['delta']*100:+.1f} p={d['mcnemar_p']:.2f} n={d['n_paired']}" if d else f"{k}: none"
        for k, d in ev["secondary_attempted_by_both"].items()))
    if ev.get("independence_note"):
        say("NOTE: " + ev["independence_note"])
    say("At pilot n these are descriptive; the confirmatory run reads H from the sar_vs_untyped row "
        "(primary rule) against the pre-registered criterion.")


def accuracy_counts(rows, key):
    """(correct, N) under the primary rule: an abstention is a wrong answer, so N is every scored
    target. (0, 0) for an arm that was not run at all."""
    if all(r.get(key) is None for r in rows):
        return 0, 0
    return sum(bool(r.get(key)) for r in rows), len(rows)


def verdict(d, alpha=0.05):
    """Reads one ladder step (a ``paired_delta_ci`` result) by the acceptance criterion: supported only
    if the paired difference is positive AND McNemar p < alpha. Says so when that does not survive
    clustering by firm."""
    if d is None:
        return "inconclusive (missing predictions)"
    tail = f"{d['delta']*100:+.1f} pts, McNemar p={d['mcnemar_p']:.3f}, n={d['n_paired']}"
    p_firm = d.get("p_firm_clustered")
    if p_firm is not None:
        tail += f", firm-clustered p={p_firm:.3f}"
        if d["mcnemar_p"] < alpha <= p_firm:
            tail += " -- NOT significant once clustered by firm"
    if d["mcnemar_p"] < alpha:
        return f"{'supported' if d['delta'] > 0 else 'reversed'} ({tail})"
    return f"not significant ({tail})"
