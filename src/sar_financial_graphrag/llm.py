"""OpenRouter client: chat + embeddings on one endpoint, with error-class-aware retries."""
from __future__ import annotations

import base64
import hashlib
import json
import random
import re
import time

import numpy as np
import requests

from . import config as cfg
from .cache import cache_get, cache_set
from .runtime import API, API_LOCK, USAGE, StopRun, say, warn

EMBED_BATCH_SIZE = 64    # chunk the input list so one big call can't 400 on size

class OpenRouterBadRequest(RuntimeError):
    """A permanent 4xx (other than 429). Retrying fails identically, so it is raised at once,
    carrying the response body so the real reason is visible."""

class OpenRouterUnavailable(RuntimeError):
    """Still failing after every retry: the work was not done, and a later run can do it."""

# every further call would fail the same way
_STOP = {401: "the API key was rejected: check OPENROUTER_API_KEY",
         402: "the account is out of credit, or the key's limit is reached: add credit",
         403: "the key may not use this model or provider",
         404: "the model, or every provider allowed for it, is gone: check the *_MODEL and *_PROVIDER_ONLY settings"}

def _require_key():
    if not cfg.OPENROUTER_API_KEY:
        raise StopRun("OPENROUTER_API_KEY is not set (put it in .env or the environment)")

def _limited_by(r):
    """Who refused with a 429 and why, for the log: the provider, or OpenRouter itself."""
    try:
        err = r.json().get("error") or {}
        meta = err.get("metadata") or {}
        said = " | ".join(str(x) for x in (meta.get("provider_name"), meta.get("limit_source"), meta.get("raw") or err.get("message")) if x)
    except (ValueError, AttributeError):
        said = getattr(r, "text", "")
    return " ".join(said.split())[:160] or "no reason given"


def _refused_for_now(r):
    """A 429, also one that OpenRouter reports inside a 200."""
    if r.status_code != 200:
        return r.status_code == 429
    try:
        d = r.json()
        return not (d.get("choices") or d.get("data")) and str((d.get("error") or {}).get("code")) == "429"
    except (ValueError, AttributeError):
        return False


def _retry_after(r):
    try:
        return max(0.0, float(r.headers.get("Retry-After") or 0))
    except (ValueError, TypeError, AttributeError):
        return 0.0


def openrouter_post(path, payload, max_retries=8, base_wait=2, max_wait=60, timeout=180):
    """POST to /chat/completions or /embeddings.

    * 5xx and network errors are TRANSIENT: retried with exponential backoff.
    * 429 is waited out for up to RATE_LIMIT_PATIENCE_SECS and does not use up those retries. The waits are spread at
      random, so that workers refused together do not all come back together.
    * 401, 402, 403 and 404 stop the whole run (StopRun): no later call can succeed either.
    * Any other 4xx is PERMANENT: raised immediately as OpenRouterBadRequest.
    After about two minutes of other retries, or that patience, raises OpenRouterUnavailable.
    """
    _require_key()
    headers = {
        "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": cfg.OPENROUTER_REFERER,
        "X-Title": cfg.OPENROUTER_TITLE,
    }
    last_err, attempt, limited, waited = None, 0, 0, 0.0
    while attempt < max_retries:
        try:
            with API_LOCK:
                API["calls"] += 1
                API["inflight"] += 1
            try:
                r = requests.post(f"{cfg.OPENROUTER_BASE}{path}", headers=headers, json=payload, timeout=timeout)
            finally:
                with API_LOCK:
                    API["inflight"] -= 1
            if _refused_for_now(r):
                last_err = RuntimeError(f"429 rate limited: {_limited_by(r)}")
                if waited >= cfg.RATE_LIMIT_PATIENCE_SECS:
                    raise OpenRouterUnavailable(f"OpenRouter {path} refused for {waited / 60:.0f} minutes: {last_err}")
                wait = max(_retry_after(r), min(max_wait, base_wait ** min(limited, 10)) * random.uniform(0.5, 1.0))
                wait = min(wait, max(1.0, cfg.RATE_LIMIT_PATIENCE_SECS - waited))
                limited += 1
                warn(f"[openrouter] rate-limited (429) on {path}: {_limited_by(r)}; waiting {wait:.0f}s (refused {limited}x, waited {waited:.0f}s so far)")
                time.sleep(wait)
                waited += wait
                continue
            if r.status_code in (401, 403, 404) and re.match(r"\s*<(?:!doctype|html)", r.text, re.I):
                # a web page, not an answer of the API: its bot protection ("Just a moment..."), which passes
                raise RuntimeError(f"{r.status_code} with a web page instead of an answer (OpenRouter's bot protection)")
            moderated = r.status_code == 403 and re.search(r"moderat|flagged", r.text, re.I)   # this input only
            if r.status_code in _STOP and not moderated:
                raise StopRun(f"OpenRouter returned {r.status_code} for {payload.get('model')}: {_STOP[r.status_code]}. "
                              f"Response: {r.text[:300]}")
            if 400 <= r.status_code < 500 and r.status_code != 408:   # 408 = upstream timeout, transient
                raise OpenRouterBadRequest(
                    f"OpenRouter {path} returned {r.status_code} (permanent, not retried). Response body: {r.text[:500]}"
                )
            r.raise_for_status()
            data = r.json()
            if not (data.get("choices") or data.get("data")):   # OpenRouter reports provider failures inside a 200
                raise RuntimeError(f"no result in the response: {str(data.get('error') or data)[:200]}")
            return data
        except (OpenRouterBadRequest, OpenRouterUnavailable):
            raise
        except Exception as e:
            last_err = e
            wait = min(max_wait, base_wait ** attempt)
            warn(f"[openrouter] {path} attempt {attempt+1}/{max_retries} failed ({str(e)[:120]}); waiting {wait}s")
            time.sleep(wait)
            attempt += 1
    raise OpenRouterUnavailable(f"OpenRouter {path} failed after {max_retries} transient attempts: {last_err}")

def chat_model(model, system_prompt, user_message, category, max_tokens=1024, temperature=0.0, provider=None, thinking=None, thinking_tokens=None):
    """One chat completion on an explicit model. Returns (text, finish_reason)."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "usage": {"include": True}
    }
    if provider:
        payload["provider"] = provider
    if thinking:
        payload["reasoning"] = {"effort": thinking}
        payload["max_tokens"] += cfg.AGENT_THINKING_TOKENS if thinking_tokens is None else thinking_tokens
    data = openrouter_post("/chat/completions", payload)
    choice = data["choices"][0]
    text = (choice.get("message") or {}).get("content") or ""
    USAGE.record(category, data.get("usage", {}) or {}, provider=data.get("provider"), empty=not text.strip())
    return text, choice.get("finish_reason")

def or_chat(system_prompt, user_message, category, max_tokens=4096, temperature=0.0):
    """Chat on CHAT_MODEL with the pinned provider. finish_reason == 'length' means truncated."""
    return chat_model(cfg.CHAT_MODEL, system_prompt, user_message, category,
                        max_tokens=max_tokens, temperature=temperature, provider=cfg.CHAT_PROVIDER)

def or_agent(system_prompt, user_message, category, max_tokens=4096, temperature=0.0):
    """Chat on AGENT_MODEL, the one model every prediction arm shares. Every answer is kept, so a ``measure`` that was
    stopped goes on where it was and pays only for what is missing. The key holds everything the answer depends on,
    and the arm (``category``): no arm ever reads another arm's answer."""
    think = [cfg.AGENT_THINKING, cfg.AGENT_THINKING_TOKENS] if cfg.AGENT_THINKING else []      # without it, the key of earlier answers
    asked = json.dumps([cfg.AGENT_MODEL, cfg.AGENT_PROVIDER, category, system_prompt, user_message, max_tokens, temperature, *think], sort_keys=True)
    key = f"agent_{hashlib.sha256(asked.encode('utf-8')).hexdigest()}"
    hit = cache_get(key)
    if hit is None:
        hit = chat_model(cfg.AGENT_MODEL, system_prompt, user_message, category,
                         max_tokens=max_tokens, temperature=temperature, provider=cfg.AGENT_PROVIDER, **({"thinking": cfg.AGENT_THINKING} if think else {}))
        if hit[0].strip():
            cache_set(key, hit)
    return tuple(hit)

def or_judge(system_prompt, user_message, model, category="judge", max_tokens=1024):
    """Chat on one of JUDGE_MODELS (no provider pin). Returns the text only; a verdict is kept, so a stopped check goes on."""
    asked = json.dumps([model, cfg.JUDGE_THINKING, category, system_prompt, user_message, max_tokens])
    key = f"judge_{hashlib.sha256(asked.encode('utf-8')).hexdigest()}"
    hit = cache_get(key)
    if hit is None:
        hit, finish = chat_model(model, system_prompt, user_message, category, max_tokens=max_tokens,
                                 thinking=cfg.JUDGE_THINKING or None, thinking_tokens=cfg.JUDGE_THINKING_TOKENS)
        if hit.strip() and finish != "length":
            cache_set(key, hit)
    return hit


def preflight_judges():
    """One tiny call to each judge: a retired model shows up at once."""
    for model in cfg.JUDGE_MODELS:
        r = openrouter_post("/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 1024,
                                                  "usage": {"include": True}})
        say(f"[check] judge {model}: OK, served by {r.get('provider') or 'an unnamed provider'}")

def preflight():
    """One tiny call to each model a run needs, so a bad key, an empty account or a retired model shows up
    before the long planning step and not hours later."""
    chat = {"messages": [{"role": "user", "content": "Reply with OK."}], "max_tokens": 16}
    for model, provider in dict.fromkeys([(cfg.CHAT_MODEL, repr(cfg.CHAT_PROVIDER)), (cfg.AGENT_MODEL, repr(cfg.AGENT_PROVIDER))]):
        p = cfg.CHAT_PROVIDER if (model, provider) == (cfg.CHAT_MODEL, repr(cfg.CHAT_PROVIDER)) else cfg.AGENT_PROVIDER
        r = openrouter_post("/chat/completions", {"model": model, **chat, "usage": {"include": True}, **({"provider": p} if p else {})})
        u = r.get("usage") or {}
        n = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
        price = f", about ${1e6 * u['cost'] / n:.2f} per million tokens" if n and u.get("cost") else ""
        thinks = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if thinks and model == cfg.AGENT_MODEL and not cfg.AGENT_THINKING:
            raise StopRun(f"{model} thinks before it answers, and the thinking would use up the limit of each call. "
                          "Set AGENT_THINKING=low, medium or high in .env")
        say(f"[check] {model}: OK, served by {r.get('provider') or 'an unnamed provider'}{price}")
    openrouter_post("/embeddings", {"model": cfg.EMBED_MODEL, "input": ["ok"]})
    say(f"[check] {cfg.EMBED_MODEL}: OK")

def or_embed(texts, category="embed"):
    """Embed strings -> list of L2-normalized numpy vectors (dot == cosine).

    Batched (EMBED_BATCH_SIZE) and cache per string by content hash, so a failure partway
    loses nothing already embedded. Empty strings becomes a single space (an empty element can
    itself trigger a 400). Preserves input order and length.
    """
    if isinstance(texts, str):
        texts = [texts]
    safe = [(t[:8000 * 4] if (t and t.strip()) else " ") for t in texts]
    out = [None] * len(safe)
    pending = []
    for i, s in enumerate(safe):
        ck = f"emb_{cfg.EMBED_MODEL}_{hashlib.sha256(s.encode('utf-8')).hexdigest()}"
        cached = cache_get(ck)
        if cached is not None:
            out[i] = (np.frombuffer(base64.b64decode(cached["f32"]), dtype="<f4").astype(np.float32) if "f32" in cached
                      else np.asarray(cached["v"], dtype=np.float32))       # written before December 2026
        else:
            pending.append((i, s, ck))
    for start in range(0, len(pending), EMBED_BATCH_SIZE):
        chunk = pending[start:start + EMBED_BATCH_SIZE]
        data = openrouter_post("/embeddings", {
            "model": cfg.EMBED_MODEL,
            "input": [s for (_i, s, _ck) in chunk],
        })
        USAGE.record(category, data.get("usage", {}) or {})
        for (idx, _s, ck), item in zip(chunk, data["data"], strict=True):
            v = np.asarray(item["embedding"], dtype=np.float32)
            n = np.linalg.norm(v)
            v = v / n if n > 0 else v
            out[idx] = v
            cache_set(ck, {"f32": base64.b64encode(v.astype("<f4").tobytes()).decode()})     # a quarter of the size of a list
    return out
