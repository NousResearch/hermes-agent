"""An opt-in hard cap ends compaction even while a slow local summarizer keeps reading the prompt.

llama-server reports prompt reading as progress, and each report pushes the compaction deadline
back, so a server that reads slowly enough can hold the session for as long as it keeps reading.
``compression.context_hard_ceiling_seconds`` is the caller's outer limit: compaction stops once at
that budget, a summary that arrives later never commits, and the prior transcript is kept.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from openai import OpenAI

from agent import auxiliary_client
from agent.compaction import conversation_compression
from agent.compaction.conversation_compression import run_compress_context_with_progress_timeout
from agent.compaction.persistence.locks import compression_deadline_scope
from tests.waiting import wait_until

READING_SECONDS = 4.0  # the stub reads the prompt this long before its first summary token


class _SlowLocalSummarizer(BaseHTTPRequestHandler):
    """OpenAI-compatible stub: streams llama-server prompt progress, then one summary token."""

    def do_POST(self):
        warm_up = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))["model"] == "warm-up"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        started = time.monotonic()
        processed = 0

        def send(payload):
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
            self.wfile.flush()

        base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "stub"}
        try:
            while not warm_up and time.monotonic() - started < READING_SECONDS:
                processed += 1_000
                send({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                      "prompt_progress": {"total": 1_000_000, "cache": 0, "processed": processed,
                                          "time_ms": int((time.monotonic() - started) * 1000)}})
                time.sleep(0.1)
            send({**base, "choices": [{"index": 0, "delta": {"content": "summary"}, "finish_reason": "stop"}]})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


@pytest.fixture
def summarizer_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowLocalSummarizer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    finally:
        server.shutdown()
        server.server_close()


def _summarizing_worker(base_url, commits, finished):
    client = OpenAI(base_url=base_url, api_key="stub", max_retries=0)
    # Pay the one-time import and plugin-discovery cost before the clock starts.
    auxiliary_client._create_with_progress_once(
        client, {"model": "warm-up", "messages": [{"role": "user", "content": "hi"}]}, task="compression",
        force_stream=True)

    def worker(fence):
        try:
            return _summarize(fence)
        finally:
            finished.set()

    def _summarize(fence):
        # The same scopes compress_context() opens around its summary call.
        with auxiliary_client.aux_progress_hook(fence.touch_progress), compression_deadline_scope(fence):
            try:
                auxiliary_client._create_with_progress_once(
                    client,
                    {"model": "stub", "messages": [{"role": "user", "content": "summarize"}], "timeout": 300},
                    task="compression", force_stream=True,
                )
            except TimeoutError:
                return HISTORY, ""
        if fence.begin_commit():
            commits.append(time.monotonic())
            fence.finish_commit()
            return [{"role": "user", "content": "summary"}], "compacted"
        return HISTORY, ""
    return worker


HISTORY = [{"role": "user", "content": "the prior checkpoint"}]


def _silent_worker(fence):
    wait_until(lambda: fence.is_cancelled, timeout=10)
    return HISTORY, ""


@pytest.mark.parametrize("stalled_primary", [False, True], ids=["primary", "fallback-retry"])
def test_hard_ceiling_stops_prompt_reading_once_and_keeps_history(summarizer_url, monkeypatch, stalled_primary):
    commits, finished = [], threading.Event()
    summarize = _summarizing_worker(summarizer_url, commits, finished)
    if stalled_primary:
        # The configured route goes silent; the fallback route is the slow local server.
        monkeypatch.setattr(conversation_compression, "resolve_compression_fallback_route",
                            lambda: {"label": "local", "model": "stub", "timeout": 1.0})
    started = time.monotonic()
    messages, prompt = run_compress_context_with_progress_timeout(
        worker=_silent_worker if stalled_primary else summarize, fallback_worker=summarize,
        messages=HISTORY, system_prompt_fallback="prior prompt",
        idle_timeout_seconds=1.0, total_ceiling_seconds=2.0, stall_fallback=stalled_primary,
        hard_deadline_monotonic=started + 2.5,
    )
    elapsed = time.monotonic() - started
    assert (messages, prompt) == (HISTORY, "prior prompt")
    assert 2.4 <= elapsed < 3.5, elapsed  # stopped at the budget, not when reading finished
    assert finished.wait(READING_SECONDS + 2)  # the summary worker has unwound
    assert commits == []


@pytest.mark.parametrize("bad_value", [True, float("nan"), float("inf"), -5, 10**400, "nan"])
def test_resolve_hard_ceiling_rejects_bool_nonfinite_and_overflow(bad_value):
    from agent.compaction.persistence.locks import resolve_context_compression_hard_ceiling

    assert resolve_context_compression_hard_ceiling({"context_hard_ceiling_seconds": bad_value}) == 0.0
    assert resolve_context_compression_hard_ceiling({"context_hard_ceiling_seconds": 30}) == 30.0


def test_deterministic_fallback_keeps_independent_budget_after_short_hard_ceiling(monkeypatch):
    import agent.compaction.conversation_compression as cc
    from agent.compaction.conversation_compression import run_compress_context_with_progress_timeout

    captured = {}
    release = threading.Event()

    def fake_retry(**kwargs):
        captured["idle"] = kwargs["idle_timeout_seconds"]
        captured["ceiling"] = kwargs["total_ceiling_seconds"]
        return ([{"role": "user", "content": "recovered"}], "sys")

    monkeypatch.setattr(cc, "_retry_compression_on_fallback_chain", fake_retry)

    def slow_worker(fence):
        release.wait(2.0)
        return ([{"role": "user", "content": "late"}], "sys")

    msgs = [{"role": "user", "content": "orig"}]
    try:
        out_msgs, _ = run_compress_context_with_progress_timeout(
            worker=slow_worker,
            messages=msgs,
            system_prompt_fallback="sys",
            idle_timeout_seconds=12.0,
            total_ceiling_seconds=30.0,
            stall_fallback=True,
            hard_deadline_monotonic=time.monotonic() + 0.15,
        )
    finally:
        release.set()
    assert out_msgs == [{"role": "user", "content": "recovered"}]
    assert captured["idle"] == 12.0
    assert captured["ceiling"] == 30.0


def test_hard_ceiling_still_enforced_when_idle_timeout_is_disabled(monkeypatch):
    import agent.compaction.turn.runtime_bridge as cf
    import agent.compaction.conversation_compression as cc
    from agent import session_activity
    import agent.compaction.persistence.locks as ccd
    from types import SimpleNamespace

    captured = {}

    monkeypatch.setattr(cc, "resolve_context_compression_timeouts", lambda: (0.0, 0.0))
    monkeypatch.setattr(ccd, "resolve_context_compression_hard_ceiling", lambda cfg=None: 5.0)
    monkeypatch.setattr(session_activity, "compaction_persists_session_activity", lambda agent, trigger: False)

    def fake_run_under_timeout(agent, _run, messages, system_message, **kwargs):
        captured.update(kwargs)
        return messages, system_message

    monkeypatch.setattr(cf, "_run_under_progress_timeout", fake_run_under_timeout)
    monkeypatch.setattr(cf, "_mirror_result_onto_live_lists", lambda *a, **kw: None)
    monkeypatch.setattr(cf, "_rebind_caller_session_context", lambda *a, **kw: None)

    agent = SimpleNamespace(
        _conversation_root_id=lambda: None,
        _compression_commit_fence_stack=[],
    )
    # Call unbound method via CompressionFacadeMixin
    msgs = [{"role": "user", "content": "hello"}]
    cf.CompressionFacadeMixin._compress_context(agent, msgs, "sys")
    assert captured["hard_deadline"] is not None
    assert captured["idle_timeout"] == 5.0
    assert captured["total_ceiling"] == 5.0
