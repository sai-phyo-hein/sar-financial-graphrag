"""Targeted pronoun / self-reference resolution before chunking.

The model returns only ``R|line|exact|replacement`` edits, applied as local substitutions:
lines without an edit are byte-for-byte unchanged (numbers can't be altered). Unresolved
"the Company"/"we"/"it" would otherwise become orphan nodes that fragment the graph.
"""
from __future__ import annotations

import re

from .. import config as cfg
from ..cache import cache_get, cache_set
from ..llm import OpenRouterBadRequest, or_chat
from ..runtime import log_only, parallel_map
from ..sec.filings import format_company_metadata

PRONOUN_RESOLUTION_SYSTEM_PROMPT = """You will be given NUMBERED lines from a financial filing (format:
[NNNN] text). Find every pronoun or vague self-reference ("it", "this",
"that", "the Company", "we", "our", "the Bank") that should be replaced
with its explicit referent, using the company context provided below.

For EACH one you find, output ONE line in this exact format:
R|line_number|exact_text_to_replace|replacement_text

- line_number: the 4-digit number from that line's [NNNN] marker
- exact_text_to_replace: the pronoun/phrase EXACTLY as it appears on that
  line (verbatim, case-sensitive)
- replacement_text: what it should become

Output ONLY these R| lines, one per replacement -- no explanation, no
preamble, nothing else. If a line has no pronouns needing resolution, do
not output anything for it. If a pronoun's referent is genuinely ambiguous
even with the company context, leave it out entirely rather than guessing.

Example:
[0042] We reported strong net interest income this quarter.
[0043] The Company also expanded its branch network.

Output:
R|0042|We|Cathay General Bancorp
R|0043|The Company|Cathay General Bancorp
R|0043|its|Cathay General Bancorp's"""


def parse_replacement_instructions(response, n_lines):
    """Parse ``R|line|exact|replacement``; malformed or out-of-range lines are skipped."""
    out = []
    for line in response.split("\n"):
        line = line.strip()
        if not line.startswith("R|"):
            continue
        parts = line.split("|")
        if len(parts) != 4:
            continue
        _, line_num_str, exact_text, replacement = parts
        try:
            line_num = int(line_num_str)
        except ValueError:
            continue
        if not (1 <= line_num <= n_lines) or not exact_text:
            continue
        out.append((line_num, exact_text, replacement))
    return out


def apply_replacements(lines, instructions):
    """Apply edits in place, on whole words only ("it" never inside "profit"); returns the number skipped.
    An edit is skipped when its text is not on the named line, or when it would touch a number."""
    skipped = 0
    for line_num, exact_text, replacement in instructions:
        idx = line_num - 1
        if re.search(r"\d", exact_text):
            skipped += 1
            continue
        lines[idx], n = re.subn(rf"(?<!\w){re.escape(exact_text)}(?!\w)", lambda _m, r=replacement: r, lines[idx])
        skipped += n == 0
    return skipped


PRONOUN_BLOCK_CHARS = 8000     # one call answers for about this much text: its reply has room for every edit in it


def _blocks(lines):
    """Runs of whole lines of about PRONOUN_BLOCK_CHARS."""
    out, size = [[]], 0
    for ln in lines:
        if out[-1] and size + len(ln) > PRONOUN_BLOCK_CHARS:
            out.append([])
            size = 0
        out[-1].append(ln)
        size += len(ln) + 1
    return out


def resolve_pronouns(text, company_metadata, cache_key=None):
    """The text with the same lines, block by block. A block the model rejects keeps its original text. Cached."""
    if not text or not text.strip():
        return text
    if cache_key is not None:
        cached = cache_get(cache_key)
        if cached is not None:
            return cached["text"]
    ctx = format_company_metadata(company_metadata)

    def resolve(lines):
        """-> (lines, edits applied, edits skipped, rejected)"""
        if not re.search(r"[a-z]{2}", "".join(lines)):
            return lines, 0, 0, False
        numbered = "\n".join(f"[{i+1:04d}] {ln}" for i, ln in enumerate(lines))
        try:
            response, _ = or_chat(PRONOUN_RESOLUTION_SYSTEM_PROMPT, f"COMPANY CONTEXT:\n{ctx}\n\nNUMBERED TEXT:\n{numbered}",
                                  category="pronoun", max_tokens=2000)
        except OpenRouterBadRequest as e:   # an outage is raised: the case is then redone, not stored unresolved
            log_only(f"    pronoun resolution failed ({e}) -- using original text")
            return lines, 0, 0, True
        instructions, lines = parse_replacement_instructions(response, len(lines)), list(lines)
        skipped = apply_replacements(lines, instructions)
        return lines, len(instructions) - skipped, skipped, False

    done = parallel_map(resolve, _blocks(text.split("\n")), cfg.MAX_TEXT_WORKERS)
    log_only(f"    pronoun resolution: {sum(d[1] for d in done)} replacement(s) applied, {sum(d[2] for d in done)} skipped (text not found on named line)")
    resolved = "\n".join(ln for d in done for ln in d[0])
    if cache_key is not None and not any(d[3] for d in done):
        cache_set(cache_key, {"text": resolved})
    return resolved
