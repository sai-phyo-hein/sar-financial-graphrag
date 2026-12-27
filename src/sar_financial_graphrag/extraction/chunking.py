"""Two-stage chunking.

Stage 1 (deterministic, no API call): pack paragraphs into large sections by token count,
carrying an overlap paragraph across seams. Stage 2 (one LLM call per section): ask for
semantic line-range boundaries ``C|start-end``, validate/gap-fill, slice the text.
"""
from __future__ import annotations

import re

from .. import config as cfg
from ..cache import cache_get, cache_set
from ..llm import OpenRouterBadRequest, or_chat
from ..runtime import log_only, parallel_map

_ENC = None


def tok_len(s):
    """Token count for section packing: tiktoken when available, else a ~4 chars/token proxy
    (packing only needs to be roughly right). The encoder is loaded lazily on first use."""
    global _ENC
    if _ENC is None:
        try:
            import tiktoken
            _ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:  # offline / encoding data unavailable
            _ENC = False
    return len(_ENC.encode(s)) if _ENC else max(1, len(s) // 4)


LARGE_SECTION_TOKENS = 3000
OVERLAP_PARAGRAPHS = 1
CHUNK_RECORD_PREFIX = "C|"
CHUNK_END_MARKER = "###END###"

CHUNKING_SYSTEM_PROMPT = f'''You are a document segmentation engine. You are given NUMBERED lines
(format: [NNNN] text). Split them into coherent semantic chunks -- each chunk one distinct
topic, metric group, table, or sub-section. Chunks must be contiguous and cover every line
with no gaps and no overlaps; the first chunk starts at line 1.

Output ONE line per chunk, nothing else:
{CHUNK_RECORD_PREFIX}start-end
After the last chunk, a line containing only: {CHUNK_END_MARKER}
No prose, no content, no explanation -- only {CHUNK_RECORD_PREFIX} lines then {CHUNK_END_MARKER}.

EXAMPLE (a 9-line section split into three topics):
{CHUNK_RECORD_PREFIX}1-3
{CHUNK_RECORD_PREFIX}4-6
{CHUNK_RECORD_PREFIX}7-9
{CHUNK_END_MARKER}'''


def number_lines(text):
    lines = text.split("\n")
    return "\n".join(f"[{i+1:04d}] {ln}" for i, ln in enumerate(lines)), lines


def split_paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def chunk_into_large_sections(text, max_tokens=LARGE_SECTION_TOKENS, overlap_paragraphs=OVERLAP_PARAGRAPHS):
    """Stage 1: deterministic paragraph packing with paragraph overlap across seams."""
    paras = split_paragraphs(text)
    sections, current, cur_tokens = [], [], 0
    for para in paras:
        p_len = tok_len(para)
        if p_len > max_tokens:
            # oversized single paragraph: flush, then hard-split it by lines
            if current:
                sections.append("\n\n".join(current))
                current, cur_tokens = [], 0
            buf, buf_tok = [], 0
            for ln in para.split("\n"):
                l_tok = tok_len(ln)
                if buf_tok + l_tok > max_tokens and buf:
                    sections.append("\n".join(buf))
                    buf, buf_tok = [], 0
                buf.append(ln)
                buf_tok += l_tok
            if buf:
                sections.append("\n".join(buf))
            continue
        if cur_tokens + p_len > max_tokens and current:
            sections.append("\n\n".join(current))
            current = current[-overlap_paragraphs:]
            cur_tokens = sum(tok_len(p) for p in current)
        current.append(para)
        cur_tokens += p_len
    if current:
        sections.append("\n\n".join(current))
    return sections


def parse_chunk_ranges(response, section_line_count):
    """Parse ``C|start-end`` lines; validate, sort, start at 1, gap-fill, extend the last range
    to the section end. Falls back to one whole-section range (never drops content)."""
    raw = []
    for line in response.splitlines():
        line = line.strip()
        if not line.startswith(CHUNK_RECORD_PREFIX):
            continue
        m = re.match(r"^(\d+)-(\d+)$", line[len(CHUNK_RECORD_PREFIX):].strip())
        if m:
            raw.append({"start": int(m.group(1)), "end": int(m.group(2))})
    valid = []
    for r in raw:
        s, e = r["start"], r["end"]
        if s < 1 or e < s or s > section_line_count:
            continue
        valid.append({"start": s, "end": min(e, section_line_count)})
    valid.sort(key=lambda x: x["start"])
    if not valid:
        return [{"start": 1, "end": section_line_count}]
    if valid[0]["start"] != 1:
        valid.insert(0, {"start": 1, "end": valid[0]["start"] - 1})
    for i in range(1, len(valid)):
        if valid[i]["start"] > valid[i - 1]["end"] + 1:
            valid[i - 1]["end"] = valid[i]["start"] - 1
    if valid[-1]["end"] < section_line_count:
        valid[-1]["end"] = section_line_count
    return valid


MIN_CHUNK_CHARS = 500     # MD&A: a heading or a one-line table stays with the text next to it


def merge_small(contents, min_chars):
    """Join a chunk shorter than ``min_chars`` to the next one (the last to the one before)."""
    out = []
    for c in contents:
        if out and len(out[-1]) < min_chars:
            out[-1] += "\n" + c
        else:
            out.append(c)
    if len(out) > 1 and len(out[-1]) < min_chars:
        last = out.pop()
        out[-1] += "\n" + last
    return out


def chunk_document_two_stage(text, cache_key=None, min_chars=0):
    """Returns [{chunk_id, content}]. Cached: the stage-2 calls are the expensive part."""
    if cache_key is not None:
        cached = cache_get(cache_key)
        if cached is not None:
            log_only(f"    [chunk] loaded {len(cached)} chunk(s) from cache ({cache_key})")
            return cached
    sections = chunk_into_large_sections(text)
    log_only(f"    [chunk] stage 1: {len(sections)} large section(s)")

    def split(numbered_section):
        si, section = numbered_section
        numbered, lines = number_lines(section)
        user = f"SECTION {si} ({len(lines)} lines):\n{numbered}"
        try:
            resp, _ = or_chat(CHUNKING_SYSTEM_PROMPT, user, category="chunk", max_tokens=1024)
            ranges = parse_chunk_ranges(resp, len(lines))
        except OpenRouterBadRequest as e:   # an outage is raised, so the fallback is never cached for one
            log_only(f"    [chunk] section {si} failed ({e}) -- using whole section as one chunk")
            ranges = [{"start": 1, "end": len(lines)}]
        return ["\n".join(lines[r["start"] - 1:r["end"]]).strip() for r in ranges]

    parts = parallel_map(split, enumerate(sections, 1), cfg.MAX_TEXT_WORKERS)
    contents = merge_small([c for part in parts for c in part if c], min_chars)
    all_chunks = [{"chunk_id": i, "content": c} for i, c in enumerate(contents, 1)]
    log_only(f"    [chunk] stage 2: {len(all_chunks)} semantic chunk(s) total")
    if cache_key is not None:
        cache_set(cache_key, all_chunks)
    return all_chunks
