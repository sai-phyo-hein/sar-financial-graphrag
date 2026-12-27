"""Three-tier normalisation registries (entity / predicate / label).

Per item: cosine >= 0.95 auto-merge; 0.65..0.95 batched LLM SAME/DIFFERENT with an A/B choice
of canonical form (logged in ``change_log``); < 0.65 new canonical. Names containing a digit
need >= 0.999 to auto-merge. Tickers are exact identifiers and never go through a registry.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from .. import config as cfg
from ..cache import cache_get, cache_set
from ..llm import OpenRouterBadRequest, or_chat, or_embed
from ..runtime import parallel_map, warn

HIGH_CONFIDENCE_THRESHOLD = 0.95
LLM_REFINEMENT_THRESHOLD = 0.65
DIGIT_GUARD_THRESHOLD = 0.999
LLM_PAIR_BATCH = 40
NEAREST_BLOCK = 512
_STANDARD_TAG = re.compile(r"us-gaap[_:]\w+$", re.I)

REG_PROMPTS = {
    "entity": (
        "You curate a financial knowledge graph. For each numbered pair, A is an EXISTING canonical "
        "entity and B is an INCOMING one (each with an ontology label). Decide if they are the SAME "
        "real-world concept (aliases / abbreviations / surface variants).\n"
        "Rules: different labels -> DIFFERENT unless clearly the same thing; whole != part; "
        "cause != effect; a metric != a process on that metric; a metric for a different period or "
        "segment is DIFFERENT. When in doubt: DIFFERENT.\n"
        "If SAME, choose the canonical form: A (keep existing) unless B is clearly more specific or "
        "more standard (e.g. a us-gaap_ tag beats a plain phrase), then B.\n"
        "Output exactly one line per pair, nothing else:  <id>|SAME|A  or  <id>|SAME|B  or  <id>|DIFFERENT"
    ),
    "predicate": (
        "You normalise relationship types in a financial knowledge graph. For each numbered pair, "
        "A is an EXISTING canonical predicate and B is an INCOMING one. Decide if they express the "
        "SAME relationship type. Synonyms and near-synonyms are SAME (GREW_AT / INCREASED_TO / "
        "ROSE_TO); opposites are DIFFERENT (INCREASED vs DECREASED); a state verb (REACHED, "
        "REPORTED) is DIFFERENT from a change verb (GREW, DECLINED) and from an action verb "
        "(ACQUIRED, LAUNCHED, EXPANDED_INTO).\n"
        "If SAME, choose the canonical: A unless B is clearly more standard or concise, then B.\n"
        "Output exactly one line per pair, nothing else:  <id>|SAME|A  or  <id>|SAME|B  or  <id>|DIFFERENT"
    ),
    "label": (
        "You normalise ontology class labels (PascalCase nouns) in a knowledge graph. For each "
        "numbered pair, A is an EXISTING canonical label and B is an INCOMING one. SAME if they name "
        "the same class (Metric / FinancialMetric / KPI); DIFFERENT if one is a subclass or a "
        "different kind of thing (Segment vs Market, Product vs ProductLine is SAME only if used "
        "interchangeably). If SAME, choose the canonical: A unless B is the more generic standard "
        "term, then B.\n"
        "Output exactly one line per pair, nothing else:  <id>|SAME|A  or  <id>|SAME|B  or  <id>|DIFFERENT"
    ),
}

_DECISION_RE = re.compile(r"\s*(\d+)\s*\|\s*(SAME|DIFFERENT)(?:\s*\|\s*([AB]))?", re.I)


def parse_pair_decisions(resp, n):
    """-> list of (same, 'A'|'B') for ids 1..n; unparseable -> (False, 'B')."""
    decided = {}
    for line in resp.splitlines():
        m = _DECISION_RE.match(line.strip())
        if m:
            decided[int(m.group(1))] = (m.group(2).upper() == "SAME", (m.group(3) or "A").upper())
    return [decided.get(i + 1, (False, "B")) for i in range(n)]


def llm_pair_decisions(kind, pairs):
    """pairs: list of (A_desc, B_desc). Safer to keep separate than to merge wrongly."""
    def decide(batch):
        user = "Pairs:\n" + "\n".join(f"{i+1}. A: {a}\n   B: {b}" for i, (a, b) in enumerate(batch))
        key = "resolve_" + hashlib.sha256(f"{cfg.CHAT_MODEL}\n{REG_PROMPTS[kind]}\n{user}".encode()).hexdigest()
        hit = cache_get(key)
        if hit is not None:
            return [(bool(same), side) for same, side in hit]
        try:
            resp, _ = or_chat(REG_PROMPTS[kind], user, category="resolve", max_tokens=8 * len(batch) + 32)
            decided = parse_pair_decisions(resp, len(batch))
            cache_set(key, decided)
            return decided
        except OpenRouterBadRequest as e:
            warn(f"[resolve/{kind}] request rejected ({e}) -- keeping {len(batch)} pair(s) separate")
            return [(False, "B")] * len(batch)

    batches = [pairs[i:i + LLM_PAIR_BATCH] for i in range(0, len(pairs), LLM_PAIR_BATCH)]
    return [d for part in parallel_map(decide, batches, cfg.MAX_POPULATE_WORKERS * cfg.MAX_TEXT_WORKERS) for d in part]


class Registry:
    """In-memory canonical registry for one kind. ``resolve(items) -> {raw_name: canonical_id}``;
    items are strings or {name, label}. Every decision is recorded for the audit export."""

    def __init__(self, kind, high=HIGH_CONFIDENCE_THRESHOLD, low=LLM_REFINEMENT_THRESHOLD,
                 embed=None, decide=None):
        self.kind, self.high, self.low = kind, high, low
        self.names, self.vecs, self.labels = [], [], []
        self.cache, self.canonical_name = {}, {}
        self.decisions, self.change_log = [], []
        self._alias = {}
        self._mat, self._filled = None, 0   # self.vecs as one array
        # injectable for tests / offline use
        self._embed = embed or (lambda names: or_embed(names, category="resolve_embed"))
        self._decide = decide or llm_pair_decisions

    def __getstate__(self):
        # the embed / decide callables are not saved; a loaded registry uses the live defaults
        return {k: v for k, v in self.__dict__.items() if k not in ("_embed", "_decide", "_mat", "_filled")}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._mat, self._filled = None, 0
        self._embed = lambda names: or_embed(names, category="resolve_embed")
        self._decide = llm_pair_decisions

    def canon(self, cid):
        while cid in self._alias:
            cid = self._alias[cid]
        return cid

    def _matrix(self):
        n = len(self.vecs)
        if self._mat is None or len(self._mat) < n:   # grow by doubling: rebuilding it per name is quadratic
            self._mat, self._filled = np.empty((max(1024, 2 * n), len(self.vecs[0])), dtype=np.float32), 0
        if self._filled < n:
            self._mat[self._filled:n] = self.vecs[self._filled:n]
            self._filled = n
        return self._mat[:n]

    def _nearest_of_block(self, vecs):
        """The nearest known name of each vector as (index, similarity), in one matrix product: name by name, the
        100,000 names of a full study take the better part of an hour."""
        if not self.vecs:
            return [(None, -1.0)] * len(vecs)
        sims = np.stack(vecs) @ self._matrix().T
        best = sims.argmax(axis=1)
        return [(int(j), float(row[j])) for j, row in zip(best, sims)]

    def _nearest(self, v, known, n_known):
        """``known`` is the answer among the first ``n_known`` names; the ones added since are compared here."""
        if len(self.vecs) == n_known:
            return known
        sims = self._matrix()[n_known:] @ v
        j = int(np.argmax(sims))
        return (n_known + j, float(sims[j])) if sims[j] > known[1] else known

    @staticmethod
    def _desc(name, label):
        return f'"{name}"' + (f" [{label}]" if label else "")

    def resolve(self, items):
        norm = []
        for it in items:
            if isinstance(it, dict):
                norm.append((str(it.get("name", "")).strip(), (it.get("label") or "").strip()))
            else:
                norm.append((str(it).strip(), ""))
        unique = list(dict.fromkeys(n for n in norm if n[0]))
        todo = sorted((n for n in unique if n[0] not in self.cache), key=lambda n: not _STANDARD_TAG.match(n[0]))
        pending = []
        if todo:
            # several labels can share one name; embed each name once
            todo_names = list(dict.fromkeys(n for n, _ in todo))
            vec_by_name = dict(zip(todo_names, self._embed(todo_names)))
            known = {}
            for i, (name, label) in enumerate(todo):
                if i % NEAREST_BLOCK == 0:
                    names, n_known = list(dict.fromkeys(n for n, _ in todo[i:i + NEAREST_BLOCK])), len(self.vecs)
                    known = dict(zip(names, self._nearest_of_block([np.asarray(vec_by_name[n], dtype=np.float32) for n in names])))
                if name in self.cache:
                    continue
                v = np.asarray(vec_by_name[name], dtype=np.float32)
                # a standard tag is a metric of its own, however similar another name is; other names may join it
                j, sim = (None, -1.0) if _STANDARD_TAG.match(name) else self._nearest(v, known[name], n_known)
                has_digit = bool(re.search(r"\d", name)) or (j is not None and j >= 0 and re.search(r"\d", self.names[j]))
                auto = DIGIT_GUARD_THRESHOLD if has_digit else self.high
                if j is not None and j >= 0 and sim >= auto:
                    cid, method = j, "auto"
                else:
                    cid = len(self.names)
                    self.names.append(name)
                    self.vecs.append(v)
                    self.labels.append(label)
                    if j is not None and j >= 0 and sim >= self.low:
                        pending.append((cid, j, sim, name, label))
                        method = "llm_pending"
                    else:
                        method = "new"
                self.cache[name] = cid
                self.decisions.append({"kind": self.kind, "name": name, "label": label,
                                       "nearest": self.names[j] if j is not None and j >= 0 else None,
                                       "similarity": round(sim, 4), "method": method, "cid": cid})
        if pending:
            pairs = [(self._desc(self.names[self.canon(t)], self.labels[self.canon(t)]), self._desc(n, lab))
                     for (_c, t, _s, n, lab) in pending]
            latest = {d["cid"]: d for d in self.decisions}
            for (cid, t, _sim, name, label), (same, canonv) in zip(pending, self._decide(self.kind, pairs)):
                t = self.canon(t)
                rec = latest[cid]
                if not same:
                    rec["method"] = "llm_reject"
                    continue
                self._alias[cid] = t
                rec["method"] = "llm_merge"
                rec["cid"] = t
                if canonv == "B" and self.names[t] != name and not _STANDARD_TAG.match(self.names[t]):
                    self.change_log.append({"kind": self.kind, "old_canonical": self.names[t], "new_canonical": name})
                    self.names[t] = name
                    self.labels[t] = label or self.labels[t]
        for cid_i in range(len(self.names)):
            self.canonical_name[cid_i] = self.names[self.canon(cid_i)]
        return {n: self.canon(self.cache[n]) for n, _ in unique}

    def export(self):
        return {"kind": self.kind,
                "thresholds": {"auto": self.high, "llm_band": self.low, "digit_guard": DIGIT_GUARD_THRESHOLD},
                "canonical": {str(i): self.names[self.canon(i)] for i in range(len(self.names)) if self.canon(i) == i},
                "raw_to_canonical": {k: self.names[self.canon(v)] for k, v in self.cache.items()},
                "decisions": self.decisions, "change_log": self.change_log}


def new_registries(**kw):
    """Predicate registries are ROLE-SCOPED: a situation verb can never merge with an action verb."""
    return {"entity": Registry("entity", **kw), "label": Registry("label", **kw),
            "predicate:situation": Registry("predicate", **kw), "predicate:action": Registry("predicate", **kw),
            "predicate:other": Registry("predicate", **kw)}
