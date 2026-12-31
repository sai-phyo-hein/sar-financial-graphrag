"""Logging, progress reporting and API usage accounting.

Everything goes through the ``sar`` logger:

* ``say(...)``-> console AND the in-memory build log (INFO)
* ``warn(...)`` -> same, prefixed "!" (WARNING)
* ``log_only(...)`` -> build log only; console too if VERBOSE (DEBUG)

Long steps report progress, elapsed time and an ETA through ``Stage``.
"""
from __future__ import annotations

import concurrent.futures as futures
import io
import logging
import os
import sys
import threading
import time
from collections import defaultdict

from . import config as cfg

BUILD_LOG = io.StringIO()


class StopRun(BaseException):
    """Nothing further can succeed until the user acts (bad key, no credit, model gone, SEC unreachable).
    Not an ``Exception``, so the handlers that skip one bad filing or agent can't swallow it and let the
    run go on without data. The CLI prints it and exits with status 1."""


class _ConsoleHandler(logging.Handler):
    """Writes to whatever sys.stdout is *right now* (safe across notebook kernel restarts)."""

    def emit(self, record):
        try:
            sys.stdout.write(self.format(record) + "\n")
            sys.stdout.flush()
        except Exception:
            pass

LOG = logging.getLogger("sar")
LOG.setLevel(logging.DEBUG)
LOG.propagate = False
for _h in list(LOG.handlers):
    LOG.removeHandler(_h)
_h_buf = logging.StreamHandler(BUILD_LOG)
_h_buf.setLevel(logging.DEBUG)
_h_buf.setFormatter(logging.Formatter("%(asctime)s %(levelname).1s %(message)s", "%H:%M:%S"))
_h_console = _ConsoleHandler()
_h_console.setLevel(logging.DEBUG if cfg.VERBOSE else logging.INFO)
_h_console.setFormatter(logging.Formatter("%(message)s"))
LOG.addHandler(_h_buf)
LOG.addHandler(_h_console)

def set_verbose(verbose: bool) -> None:
    _h_console.setLevel(logging.DEBUG if verbose else logging.INFO)

def _join(args, sep):
    return sep.join(str(arg) for arg in args)

def say(*args, sep=" "):
    msg = _join(args, sep)
    for line in (msg.split("\n") if msg else [""]):
        LOG.info(line)

def warn(*args, sep=" "):
    LOG.warning("! " + _join(args, sep))

def log_only(*args, sep=" ", **_kwargs):
    """Detail that would flood the console: build log only (console too when VERBOSE)."""
    LOG.debug(_join(args, sep))

# ----- API call counters (incremented by OpenRouter client) for the heartbeat -----
API = {"calls": 0, "inflight": 0}
API_LOCK = threading.Lock()

def run_parallel(fn, items, max_workers, on_done):
    """``fn`` over ``items`` in threads. The first error cancels what has not started and is raised."""
    with futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fn, it) for it in items]
        try:
            for f in futures.as_completed(futs):
                on_done(f.result())
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise

def parallel_map(fn, items, max_workers):
    """``fn`` over ``items`` in threads, results in order. The first error cancels what has not started and is raised."""
    items = list(items)
    if len(items) < 2 or max_workers < 2:
        return [fn(it) for it in items]
    with futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fn, it) for it in items]
        try:
            return [f.result() for f in futs]
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise

def memory_used():
    """", memory 3.1 GB": what this process holds now, or "" where the system does not tell (Linux only)."""
    try:
        with open("/proc/self/statm") as f:
            return f", memory {int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 1e9:.1f} GB"
    except (OSError, ValueError, AttributeError):
        return ""

def fmt_secs(s):
    s = int(max(0, s))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s//60}m{s%60:02d}s"
    return f"{s//3600}h{(s%3600)//60:02d}m"

class Stage:
    """Progress + waiting-time reporter for a long step.

        with Stage("Extracting triples", total=len(plans)) as st:
            for item in ...:
                ...
                st.step("PFS") # [k/n] PFS +12s elapsed 1m05s ETA 3m
    While the block runs, a heartbeat line every HEARTBEAT_SECS shows elapsed, items done,
    API calls made and in flight. ``every=N`` prints a step line only every N steps.
    """

    def __init__(self, name, total=None, every=1, heartbeat=None):
        self.name, self.total, self.every = name, total, every
        self.heartbeat = cfg.HEARTBEAT_SECS if heartbeat is None else heartbeat
        self.done, self.last, self._lock = 0, "", threading.Lock()
        self._stop = threading.Event()

    def _elapsed(self):
        return time.time() - self.t0

    def _eta(self):
        if not self.total or self.done == 0:
            return ""
        rem = self._elapsed() / self.done * (self.total - self.done)
        return f" ETA {fmt_secs(rem)}"

    def _status(self):
        prog = f"{self.done}/{self.total}" if self.total else f"{self.done} done"
        return (f" ... {self.name}: {prog}, elapsed {fmt_secs(self._elapsed())}{self._eta()}, "
                f"api calls : {API['calls']} {API['inflight']} in flight{memory_used()}"
                + (f", last: {self.last}" if self.last else ""))

    def _beat(self):
        while not self._stop.wait(self.heartbeat):
            say(self._status())

    def __enter__(self):
        self.t0 = self._t_last = time.time()
        say(f"▶ {self.name}" + (f" - {self.total} item(s)" if self.total else "") + " ...")
        if self.heartbeat and self.heartbeat > 0:
            self._thr = threading.Thread(target=self._beat, daemon=True)
            self._thr.start()
        return self

    def step(self, label="", detail=None):
        """Mark one item finished. ``detail`` (multi-line) goes to the build log only."""
        with self._lock:
            self.done += 1
            now = time.time()
            dt = now - self._t_last
            self._t_last = now
            self.last = label
            if detail:
                log_only(detail)
            if self.every and self.done % self.every == 0:
                tot = f"/{self.total}" if self.total else ""
                say(f" [{self.done}{tot}] {label} (+{fmt_secs(dt)}, elapsed {fmt_secs(self._elapsed())}{self._eta()}{memory_used()})")

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        tag = "✗" if exc_type else "✓"
        say(f"{tag} {self.name} - {fmt_secs(self._elapsed())}"
            + (f", {self.done} item(s)" if self.done else "")
            + f", api calls so far {API['calls']}")
        return False


class UsageTracker:
    """Tokens (and cost, when OpenRouter returns it) per call category."""

    def __init__(self):
        self.by_cat = defaultdict(lambda: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "thinking_tokens": 0, "empty": 0, "cost": 0.0})
        self.providers = defaultdict(float)      # which provider was paid how much
        self._lock = threading.Lock()

    def record(self, category, usage, provider=None, empty=False):
        with self._lock:
            c = self.by_cat[category]
            c["calls"] += 1
            c["prompt_tokens"] += usage.get("prompt_tokens") or 0
            c["completion_tokens"] += usage.get("completion_tokens") or 0
            c["thinking_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            c["empty"] += bool(empty)           # paid for, but no answer: the thinking used up the limit
            if usage.get("cost"):
                c["cost"] += usage["cost"]
            if provider:
                self.providers[provider] += usage.get("cost") or 0.0

    def cost(self):
        with self._lock:
            return sum(c["cost"] for c in self.by_cat.values())

    def as_dict(self):
        return {cat: dict(stats) for cat, stats in self.by_cat.items()}

    def summary(self):
        say("\n===== OpenRouter Usage Summary =====")
        tot_p = tot_c = 0
        tot_cost = 0.0
        for cat, stats in sorted(self.by_cat.items()):
            say(f" {cat:16s} calls={stats['calls']:4d} prompt={stats['prompt_tokens']:8d} "
                f"completion={stats['completion_tokens']:8d} cost=${stats['cost']:.4f}")
            tot_p += stats["prompt_tokens"]
            tot_c += stats["completion_tokens"]
            tot_cost += stats["cost"]
        if self.providers:
            say("  paid to: " + ", ".join(f"{p} ${c:.4f}" for p, c in sorted(self.providers.items())))
        say(f"  {'TOTAL':16s}            prompt={tot_p:8d}  completion={tot_c:8d}  cost=${tot_cost:.4f}")

USAGE = UsageTracker()
RUN_T0 = time.time()
