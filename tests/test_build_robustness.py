"""A long build must fail fast on bad settings, stop when money or a service runs out, and never quietly leave data out."""
import json
import os
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sar_financial_graphrag import build, cache, checkpoint, cli, llm
from sar_financial_graphrag import config as cfg
from sar_financial_graphrag.build import steps
from sar_financial_graphrag.build.sampling import load_study_ciks, target_usable
from sar_financial_graphrag.extraction import chunking, triples
from sar_financial_graphrag.graph import registry
from sar_financial_graphrag.runtime import StopRun, run_parallel
from sar_financial_graphrag.sec import filings as sf
from sar_financial_graphrag.state import STATE

from .fake_filings import _chat, _Filings


class TransportError(Exception):   # same name as edgartools' class, which is what the code goes by
    status_code = None


def reply(code, body=None, text=""):
    def fail():
        raise RuntimeError(f"HTTP {code}")
    return NS(status_code=code, text=text or json.dumps(body), json=lambda: body, raise_for_status=fail if code >= 400 else lambda: None)


@pytest.fixture
def http(monkeypatch):
    """Scripted OpenRouter: http.replies is consumed one per request; the last one repeats."""
    h = NS(replies=[], calls=[])

    def post(url, headers=None, json=None, timeout=0):
        h.calls.append(json)
        return h.replies.pop(0) if len(h.replies) > 1 else h.replies[0]
    monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(llm.requests, "post", post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return h


OK = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "data": [{"embedding": [1.0]}]}


@pytest.mark.parametrize("code", [401, 402, 403, 404])
def test_errors_no_later_call_can_survive_stop_the_run_at_once(http, code):
    http.replies = [reply(code, {"error": {"message": "no"}})]
    with pytest.raises(StopRun, match=str(code)):
        try:
            llm.or_chat("s", "u", "c")
        except Exception:                      # the skip-one-item handlers must not see it
            pytest.fail("swallowed")
    assert len(http.calls) == 1


def test_a_moderated_input_is_only_that_inputs_problem(http):
    http.replies = [reply(403, text="input was flagged by moderation")]
    with pytest.raises(llm.OpenRouterBadRequest):
        llm.or_chat("s", "u", "c")


def test_a_short_outage_is_waited_out(http):
    http.replies = [reply(503)] * 7 + [reply(200, OK)]
    assert llm.or_chat("s", "u", "c")[0] == "ok"
    http.replies = [reply(503)]
    with pytest.raises(llm.OpenRouterUnavailable):
        llm.or_chat("s", "u", "c")


def test_out_of_credit_stops_populate_and_the_rest_is_not_tried(fake_world, monkeypatch):
    calls = []

    def broke(system, user, category, **_):
        calls.append(category)
        raise StopRun("402")
    build.plan(["AAA", "BBB"])
    monkeypatch.setattr(cfg, "MAX_POPULATE_WORKERS", 1)
    monkeypatch.setattr("sar_financial_graphrag.extraction.pronouns.or_chat", broke)
    with pytest.raises(StopRun, match="402"):
        build.populate()
    assert len(calls) <= 2


def test_an_outage_stops_before_the_graph_and_a_rerun_fills_the_gap(fake_world, monkeypatch):
    down = {"on": True}

    def flaky(system, user, category, **kw):
        if down["on"] and "ticker: BBB" in user:
            raise llm.OpenRouterUnavailable("down")
        return _chat(system, user, category, **kw)
    monkeypatch.setattr("sar_financial_graphrag.extraction.triples.or_chat", flaky)
    build.plan(["AAA", "BBB"])
    with pytest.raises(StopRun, match="Run the same command"):
        build.populate()
    with open(os.path.join(cfg.run_dir(), "populate.json")) as f:
        aaa, bbb = json.load(f)
    assert not aaa["failed"] and bbb["targets"] == 0 and all(x["retry"] for x in bbb["failed"])
    assert {c["ticker"] for c in STATE.chunk_store} == {"AAA"}
    monkeypatch.setattr(cfg, "ALLOW_INCOMPLETE", True)
    build.populate()
    monkeypatch.setattr(cfg, "ALLOW_INCOMPLETE", False)
    down["on"] = False
    seen = []
    monkeypatch.setattr("sar_financial_graphrag.extraction.triples.or_chat",
                        lambda s, u, category, **kw: seen.append(u) or _chat(s, u, category, **kw))
    build.populate()
    assert len(STATE.case_store) == 2 * (2 + cfg.N_HISTORICAL_WINDOWS)
    assert seen and all("ticker: BBB" in u for u in seen)                     # AAA is not paid for twice


def test_an_outage_does_not_cache_a_degraded_chunking(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))

    def down(*a, **k):
        raise llm.OpenRouterUnavailable("down")
    monkeypatch.setattr(chunking, "or_chat", down)
    with pytest.raises(llm.OpenRouterUnavailable):
        chunking.chunk_document_two_stage("a\nb", cache_key="k")
    monkeypatch.setattr("sar_financial_graphrag.extraction.pronouns.or_chat", down)
    monkeypatch.setattr(triples, "chunk_document_two_stage", lambda text, **k: [{"chunk_id": 1, "content": text}])
    with pytest.raises(llm.OpenRouterUnavailable):
        triples.extract_triples([("f", "we grew")], {"ticker": "A"}, "2025-01-01", cache_key="k")
    assert os.listdir(tmp_path) == []


def test_a_window_without_a_label_is_replaced_by_an_older_one(fake_world, monkeypatch):
    real = steps.drift_adjusted_sign
    n = {"calls": 0}

    def sign(*a):
        n["calls"] += 1
        return None if n["calls"] == 3 else real(*a)       # after the two targets: the newest window
    monkeypatch.setattr(steps, "drift_adjusted_sign", sign)
    build.plan(["AAA"])
    build.populate()
    assert len(STATE.case_store) == 2 + cfg.N_HISTORICAL_WINDOWS


def test_an_unreachable_sec_never_changes_the_sample(fake_world, monkeypatch):
    def down(t):
        raise TransportError("429")
    monkeypatch.setattr(sf, "company", down)
    with pytest.raises(StopRun, match="SEC could not be reached"):
        steps.plan_ticker("AAA")
    f = NS(obj=lambda: (_ for _ in ()).throw(TransportError("reset")))
    with pytest.raises(TransportError):
        target_usable({"context_labels": [(2025, 1)], "context_filings": [f]})
    gone = TransportError("x")
    gone.status_code = 404
    assert not sf.sec_unreachable(gone) and not sf.sec_unreachable(ValueError("no statement"))
    try:
        try:
            raise ConnectionResetError
        except ConnectionResetError as e:
            raise ValueError("wrapped") from e
    except ValueError as e:
        assert sf.sec_unreachable(e)


def test_nothing_planned_stops_with_the_reason(fake_world, monkeypatch):
    monkeypatch.setattr(sf, "company", lambda t: NS(name=t, industry="x", fiscal_year_end="1231", get_filings=lambda **_: _Filings()))
    with pytest.raises(StopRun, match="no firm could be planned"):
        build.plan(["AAA"])


def test_study_firms_are_looked_up_by_cik(monkeypatch):
    asked = []
    monkeypatch.setattr(sf, "_edgar", lambda: NS(Company=asked.append))
    ciks = load_study_ciks(cfg.STUDY_FIRMS)
    assert ciks["AUB"] == "0000883948" and len(ciks) > 400
    monkeypatch.setattr(sf, "CIK_OF", {"AUB": ciks["AUB"]})
    sf.company("AUB")
    sf.company("ZZZ")
    assert asked == [883948, "ZZZ"]


def test_settings_are_checked_before_planning(http, monkeypatch, capsys):
    planned = []
    monkeypatch.setattr(cli, "run_build", lambda **k: planned.append(k))
    monkeypatch.setattr(cfg, "EDGAR_IDENTITY", "")
    assert cli.main(["build"]) == 1 and "EDGAR_IDENTITY" in capsys.readouterr().out
    monkeypatch.setattr(cfg, "EDGAR_IDENTITY", "A B a@b.c")
    http.replies = [reply(404, {"error": {"message": "No allowed providers"}})]
    assert cli.main(["build"]) == 1 and "PROVIDER_ONLY" in capsys.readouterr().out and not planned
    http.replies, http.calls[:] = [reply(200, OK)], []
    monkeypatch.setattr(cfg, "AGENT_MODEL", "big/model")
    assert cli.main(["build"]) == 0 and planned
    assert [c["model"] for c in http.calls] == [cfg.CHAT_MODEL, "big/model", cfg.EMBED_MODEL]


def test_threads_can_cache_the_same_key_at_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    gate = threading.Barrier(8)

    def put(_):
        gate.wait()
        for _i in range(60):
            cache.cache_set("same", {"v": [0.5] * 2000})
    run_parallel(put, range(8), 8, lambda _: None)
    assert os.listdir(tmp_path) == ["same.json"]


def test_merge_decisions_are_paid_for_once(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(registry, "or_chat", lambda *a, **k: calls.append(1) or ("1|SAME|B", "stop"))
    assert registry.llm_pair_decisions("entity", [("a", "b")]) == registry.llm_pair_decisions("entity", [("a", "b")]) == [(True, "B")]
    assert len(calls) == 1


def test_nearest_matches_a_plain_scan_while_the_registry_grows(monkeypatch):
    monkeypatch.setattr(registry, "NEAREST_BLOCK", 100)
    rng = np.random.default_rng(0)
    names = ["n" + "".join(chr(97 + int(d)) for d in str(i)) for i in range(1500)]
    vecs = {n: v / np.linalg.norm(v) for n, v in zip(names, rng.normal(size=(1500, 8)).astype(np.float32))}
    r = registry.Registry("entity", high=2.0, low=2.0, embed=lambda ns: [vecs[n] for n in ns])     # every name stays a new one
    r.resolve(names[:700])
    r.resolve(names)
    for i in range(1, 1500, 97):
        sims = np.stack([vecs[n] for n in names[:i]]) @ vecs[names[i]]
        assert r.decisions[i]["nearest"] == names[int(sims.argmax())]
        assert r.decisions[i]["similarity"] == pytest.approx(float(sims.max()), abs=1e-3)


def test_local_snapshots_leave_out_the_cache(fake_world, monkeypatch):
    build.run_build(["AAA"])
    snap = os.path.join(cfg.run_dir(), "checkpoints", "graph")
    assert not os.path.exists(os.path.join(snap, "cache")) and os.path.exists(os.path.join(snap, "case_store.json"))
    checkpoint.checkpoint("predict")
    assert not os.path.exists(os.path.join(cfg.run_dir(), "checkpoints", "predict", "case_store.json"))


class _Heavy:
    """A filing that, like edgartools', keeps everything it downloaded."""
    accession_no = "x"
    submission = None

    def __init__(self, report_date="2025-03-31"):
        self.report_date = report_date

    def obj(self):
        _Heavy.reads += 1
        self.submission = "x" * 1000
        return NS(of=self.report_date)

    @property
    def period_of_report(self):
        self.obj()
        return "2024-12-31"


def test_listing_filings_downloads_none_and_reading_one_does_not_keep_it():
    _Heavy.reads = 0
    f = _Heavy()
    assert str(sf.period_of(f)) == "2025-03-31" and _Heavy.reads == 0
    assert str(sf.period_of(_Heavy(""))) == "2024-12-31"
    _Heavy.reads = 0
    assert sf.read_report(f) is sf.read_report(f) and _Heavy.reads == 1 and f.submission is None
    for _ in range(sf._MAX_REPORTS + 5):
        sf.read_report(_Heavy())
    assert len(sf._REPORTS) == sf._MAX_REPORTS


def test_a_firm_gets_the_same_targets_in_any_run(fake_world):
    def labels(tickers):
        return {p["ticker"]: [t["target_label"] for t in p["targets"]] for p in build.plan(tickers)}
    assert labels(["BBB"])["BBB"] == labels(["AAA", "BBB"])["BBB"]


def test_a_report_is_read_once_kept_small_and_survives_a_restart(monkeypatch, tmp_path):
    import gc
    import weakref

    import pandas as pd
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))
    df = pd.DataFrame({"concept": ["us-gaap_Revenues"], "2025-03-31 (Q1)": [5.0]})
    parsed = []

    class Parsed:
        """Holds itself in a cycle and has the filing's downloads, like edgartools' report."""
        def __init__(self):
            self.me = self
            self.financials = NS(income_statement=lambda: df, balance_sheet=lambda: df)
            self.doc = NS(text=lambda: "the text")

    class Filing:
        def __init__(self, acc, broken=False):
            self.accession_no, self.broken = acc, broken

        def obj(self):
            self.submission = "x" * 1000
            rep = Parsed()
            if self.broken:
                rep.financials = None
            parsed.append(weakref.ref(rep))
            return rep

    f = Filing("0001-25-000001")
    rep = sf.read_report(f)
    assert rep.doc.text() == "the text" and rep.financials.income_statement().equals(df) and not hasattr(f, "submission")
    gc.collect()
    assert parsed[0]() is None
    again = sf.read_report(Filing("0001-25-000001"))                 # another run: same filing, new object
    assert len(parsed) == 1 and again.financials.balance_sheet().equals(df)
    for _ in range(2):                                               # what could not be read is not remembered on disk
        with pytest.raises(ValueError):
            sf.read_report(Filing("0001-25-000002", broken=True)).financials.income_statement()
    assert len(parsed) == 3


def test_an_unreachable_sec_is_raised_and_never_stored(monkeypatch, tmp_path):
    monkeypatch.setattr(cfg, "CACHE_DIR", str(tmp_path))

    def down():
        raise ConnectionError("no answer")
    f = NS(accession_no="0001-25-000003", obj=lambda: NS(financials=NS(income_statement=down, balance_sheet=down), doc=NS(text=down)))
    with pytest.raises(ConnectionError):
        sf.read_report(f)
    assert not os.path.exists(tmp_path / "filings")
