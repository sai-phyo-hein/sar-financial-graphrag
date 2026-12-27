"""Targeted pronoun / self-reference resolution before chunking.

The model returns only ``R|line|exact|replacement`` edits, applied as local substitutions:
lines without an edit are byte-for-byte unchanged (numbers can't be altered). Unresolved
"the Company"/"we"/"it" would otherwise become orphan nodes that fragment the graph.
"""
from __future__ import annotations

import re

from ..cache import cache_get, cache_set
from ..llm import OpenRouterBadRequest, or_chat
from ..runtime import log_only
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


def resolve_pronouns(text, company_metadata, cache_key=None):
    """Falls back to the original text if the model rejects the request. Cached."""
    if not text or not text.strip():
        return text
    if cache_key is not None:
        cached = cache_get(cache_key)
        if cached is not None:
            return cached["text"]
    lines = text.split("\n")
    numbered = "\n".join(f"[{i+1:04d}] {ln}" for i, ln in enumerate(lines))
    user = f"COMPANY CONTEXT:\n{format_company_metadata(company_metadata)}\n\nNUMBERED TEXT:\n{numbered}"
    try:
        response, _ = or_chat(PRONOUN_RESOLUTION_SYSTEM_PROMPT, user, category="pronoun", max_tokens=2000)
        instructions = parse_replacement_instructions(response, len(lines))
        skipped = apply_replacements(lines, instructions)
        log_only(f"    pronoun resolution: {len(instructions) - skipped} replacement(s) applied"
                 + (f", {skipped} skipped (text not found on named line)" if skipped else ""))
        resolved = "\n".join(lines)
        if cache_key is not None:
            cache_set(cache_key, {"text": resolved})
        return resolved
    except OpenRouterBadRequest as e:   # an outage is raised: the case is then redone, not stored unresolved
        log_only(f"    pronoun resolution failed ({e}) -- using original text")
        return text
