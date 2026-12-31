"""Shuffled roles: the control arm that separates the MEANING of the SAR roles from their formatting.

The ``shuffled_graph`` arm gets the SAR arm's prompt, tools, headings and ``role=`` tags, but which
facts are called situation and which action is random. If SAR beats it, the roles' meaning helps; if
the two tie, any gain over the untyped arm comes from the extra structure on the page.

* Only situation and action are shuffled. Result facts keep their tag: they are dated after the
  situation and every graph arm already shows them apart, so a wrong tag would be false information.
* A fact is identified by (ticker, name), so it has the same random role in every tool and call.
* The share of facts called action matches the share the SAR cards show.
* Schema relation names follow the random role, and ``ActionType`` is shown as ``Entity``; either one
  would otherwise give the true role away. Predicates taken from the filing text stay, as in every arm.
"""
from __future__ import annotations

import hashlib

from .. import config as cfg
from ..state import STATE

SHUFFLED = ("situation", "action")
_ACTION_RELATIONS = frozenset({"TOOK", "ACTS_ON"})
_SITUATION_RELATIONS = frozenset({"SHOWS", "REPORTS", "REPORTED", "CITES"})


def action_share(cases=None, max_metrics=8, max_actions=4):
    """Share of situation/action facts tagged action on the precedent cards of the SAR arm."""
    from .cards import metric_rows
    n_sit = n_act = 0
    for c in STATE.case_store if cases is None else cases:
        roles = [r["role"] for r in metric_rows(c["triples"]).values()]
        n_act += min(sum(r == "action" for r in roles), max_actions)
        n_sit += min(sum(r not in ("action", "result") for r in roles), max_metrics)
    return n_act / (n_act + n_sit) if n_act + n_sit else 0.0


class RoleShuffle:
    """Random but fixed roles. ``share`` is computed once per run and must be the same for all targets."""

    def __init__(self, share=None, seed=None):
        self.share = action_share() if share is None else share
        self.seed = cfg.RANDOM_SEED if seed is None else seed

    def role(self, ticker, name, true_role):
        if true_role not in SHUFFLED:
            return true_role
        h = hashlib.sha256(f"{self.seed}|{ticker}|{name}".encode()).digest()
        return "action" if int.from_bytes(h[:8], "big") / 2 ** 64 < self.share else "situation"

    def relation(self, pred, role):
        """A schema relation name that fits the random role; names from the filing text are kept."""
        if role == "action" and pred in _SITUATION_RELATIONS:
            return "TOOK"
        if role == "situation" and pred in _ACTION_RELATIONS:
            return "CITES"
        return pred

    def edge(self, e, name):
        """A copy of one graph fact (``name``: the entity it is about) carrying its random role."""
        p = e["properties"]
        if p.get("role") not in SHUFFLED or e["predicate"] == "IN_SECTOR":   # sector membership is not a case fact
            return e
        role = self.role(p.get("ticker"), name, p["role"])
        return {**e, "predicate": self.relation(e["predicate"], role), "properties": {**p, "role": role}}
