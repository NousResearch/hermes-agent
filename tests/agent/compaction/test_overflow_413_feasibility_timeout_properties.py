"""Zero-mock properties: provider overflow (HTTP 413 and the context-length 400), compression feasibility, the
compression time budgets (idle window, total ceiling, hard ceiling, aux request floor), and the per-turn
compression budget that real provider usage re-arms.

* **Overflow recovery, end to end** (real ``AIAgent``, real SQLite store, real ``ContextCompressor``): a loopback
  provider rejects the first request with a 413 or a context-length 400. With compression on, the next request
  is the rebuilt (shorter) transcript carrying the summary, exactly one summary is paid for, the turn completes
  and the store holds the recovered turn. With ``compression.enabled: false`` the turn ends as
  ``compaction_disabled`` after one request and no summary.
* **Timeouts, end to end**: ``compression.context_timeout_seconds: 0`` plus a 1 s
  ``compression.context_hard_ceiling_seconds`` and a summariser that stays silent past it. An overflow
  rejection then ends the turn without re-sending (typed ``context_compression_timeout``, never
  ``compression_exhausted``, history kept). A timed-out pre-request pass on a request that still fits the window
  sends it unchanged and the turn completes.
* **Budget re-arm, end to end**: ``compression.max_attempts: 1`` over a turn of tool rounds whose usage stays
  over the threshold. Usage that drops under the threshold right after a compaction proves it worked and
  re-arms the budget (more compactions than the cap); usage that stays over keeps the cap.
* **Feasibility**: a summariser window (``auxiliary.compression.context_length``) below the minimum refuses the
  session, one below the trigger lowers the trigger to it and warns, one at or above leaves it; the probe waits
  for a request of at least the minimum window.
* **The time-budget wrapper** (``run_compress_context_with_progress_timeout``) on real worker threads: a silent
  worker is abandoned after the idle window with the input untouched, streamed progress keeps the wait alive
  until the worker answers, the hard ceiling stops a worker whose progress would extend it forever, and an
  admitted commit is always waited for (the overrun surfaced once, a raising callback ignored).
* **Pure policy**: the aux request timeout floor, the idle/ceiling clamps, the hard-ceiling parser, the re-arm
  predicate and the thread-local timeout outcome, each against an independent oracle.

No ``unittest.mock`` and no monkeypatching. Stand-ins: the model server (a loopback HTTP server, the network
boundary) and the summariser behind it. Config reaches production through ``$HERMES_HOME/config.yaml`` (written
before the agent is built) or ``session_auxiliary_scope``; the compressor window/threshold are set on the real
compressor the way a model switch sets them.
"""

from __future__ import annotations

import contextvars
import json
import math
import os
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, event, example, given, settings
from hypothesis import strategies as st

_WINDOW, _THRESHOLD = 64_000, 48_000
_SUMMARY = "## Goal\nKeep going.\n## Progress\nEarlier turns were summarised.\n" + "detail " * 40
_SUMMARY_MARK = "summarization agent creating a context checkpoint"
_E2E = settings(max_examples=5, deadline=None,
                suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
_PURE = settings(max_examples=150, deadline=None)

_OVERFLOW_400 = {"error": {"message": f"This model's maximum context length is {_WINDOW} tokens. However, your "
                                      "messages resulted in more tokens.",
                           "type": "invalid_request_error", "code": "context_length_exceeded"}}
_TOO_LARGE_413 = {"error": {"message": "Request entity too large", "type": "invalid_request_error"}}
_REJECTIONS = {413: _TOO_LARGE_413, 400: _OVERFLOW_400}


# -- a scripted provider on loopback --------------------------------------------------------------------------


@dataclass
class Provider:
    """Chat completions on loopback. ``main(index, messages)`` answers each main (tools-bearing) request with
    ``(status, body)``: a non-200 status sends ``body`` as the error, a 200 sends ``body`` as the assistant message
    (``None`` = a plain ``done``), or ``(message, usage)``. The summariser's request gets ``_SUMMARY`` after
    ``summary_delay`` seconds of silence (no byte written)."""

    main: Callable[[int, list], tuple[int, Any]]
    summary_delay: float = 0.0
    events: list[str] = field(default_factory=list)  # "summary" / "main:<status>", in arrival order
    bodies: list[list[dict[str, Any]]] = field(default_factory=list)  # each main request's messages

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._release = threading.Event()
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
                if "messages" not in body:
                    self.send_error(404)
                    return
                code, payload = provider._answer(body)
                try:
                    if code == 200 and body.get("stream") is True:
                        self._stream(payload)
                        return
                    data = json.dumps(payload).encode()
                    self.send_response(code)
                    self.send_header("content-type", "application/json")
                    self.send_header("content-length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:  # the client gave up on a stalled summary
                    pass

            def _stream(self, payload: dict) -> None:
                choice = payload["choices"][0]
                delta = dict(choice["message"])
                if delta.get("tool_calls"):
                    delta["tool_calls"] = [{**call, "index": i} for i, call in enumerate(delta["tool_calls"])]
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for chunk in (
                    {"id": "m", "object": "chat.completion.chunk", "model": "m",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                    {"id": "m", "object": "chat.completion.chunk", "model": "m",
                     "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
                     **({"usage": payload["usage"]} if "usage" in payload else {})},
                ):
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def _answer(self, body: dict) -> tuple[int, dict]:
        if "tools" not in body:  # side tasks: the summariser, or a background title request
            if _SUMMARY_MARK not in json.dumps(body["messages"]).lower():
                return 200, _completion(body, {"role": "assistant", "content": "A title"})
            with self._lock:
                self.events.append("summary")
            if self.summary_delay:
                self._release.wait(self.summary_delay)
            return 200, _completion(body, {"role": "assistant", "content": _SUMMARY})
        with self._lock:
            index = len(self.bodies)
            self.bodies.append(body["messages"])
            status, payload = self.main(index, body["messages"])
            self.events.append(f"main:{status}")
        if status != 200:
            return status, payload
        usage = None
        if isinstance(payload, tuple):
            payload, usage = payload
        return 200, _completion(body, payload or {"role": "assistant", "content": "done"}, usage)

    def close(self) -> None:
        self._release.set()
        self._server.shutdown()
        self._server.server_close()


def _completion(body: dict, message: dict, usage: dict | None = None) -> dict:
    out: dict[str, Any] = {
        "id": "x", "object": "chat.completion", "created": 0, "model": body.get("model", "m"),
        "choices": [{"index": 0, "message": message,
                     "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}]}
    if usage:
        out["usage"] = usage
    return out


def _todo_call(i: int) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": f"call_{i}", "type": "function", "function": {"name": "todo_list", "arguments": "{}"}}]}


def _write_config(text: str) -> None:
    """The profile's config.yaml, written before the agent (and any config read) exists."""
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _store(home: Path, sid: str, history: list[tuple[str, str]]) -> tuple[Any, list[dict]]:
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    db = open_persistence(profile_scope(home=home / "state"), eager=True)
    db.sessions.create(NewSession(session_id=sid, source="cli"))
    for role, content in history:
        db.messages.append(sid, NewMessage(role=role, content=content))
    return db, _stored(db, sid)


def _stored(db: Any, sid: str) -> list[dict]:
    return [m.as_openai_message() for m in db.messages.read_conversation(sid)]


def _agent(provider: Provider, db: Any, sid: str, *, max_iterations: int = 4, window: int = _WINDOW,
           threshold: int = _THRESHOLD) -> Any:
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key", base_url=provider.base_url, provider="custom", model="loopback-model",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
        max_iterations=max_iterations, session_id=sid, persistence=db,
    )
    agent.context_compressor.prepared_compaction = None  # summaries inline, in one order
    agent.context_compressor.context_length = window
    agent.context_compressor.threshold_tokens = threshold
    return agent


def _history(turns: int, chars: int) -> list[tuple[str, str]]:
    return [("user" if i % 2 == 0 else "assistant", f"record {i} " + "x" * chars) for i in range(turns)]


class _Run:
    """One provider + store + agent, closed in order (agent before the server it talks to)."""

    def __init__(self, home: Path, provider: Provider, history: list[tuple[str, str]], **agent_kw: Any) -> None:
        self.provider = provider
        self.db, self.rows = _store(home, "s", history)
        self.agent = _agent(provider, self.db, "s", **agent_kw)

    def __enter__(self) -> _Run:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.agent.close()
        self.db.close()
        self.provider.close()


# -- overflow recovery, end to end ----------------------------------------------------------------------------


@_E2E
@given(status=st.sampled_from([413, 400]), pairs=st.integers(12, 14), chars=st.sampled_from([5_000, 6_000]))
def test_provider_overflow_compresses_once_and_resends_the_rebuilt_request(
        tmp_path_factory: Any, status: int, pairs: int, chars: int) -> None:
    """A 413 or a context-length 400 on the first request: one summary, then the resend carries the rebuilt
    transcript (fewer rows and bytes, the summary in it, the new user turn last) and is answered; the store
    keeps the recovered turn once."""
    provider = Provider(main=lambda i, _m: (status, _REJECTIONS[status]) if i == 0 else (200, None))
    with _Run(tmp_path_factory.mktemp("overflow"), provider, _history(2 * pairs, chars)) as run:
        result = run.agent.run_conversation("continue", conversation_history=run.rows)
        event(f"status={status}")
        assert provider.events == [f"main:{status}", "summary", "main:200"], provider.events
        rejected, resent = provider.bodies
        assert len(resent) < len(rejected) and len(json.dumps(resent)) < len(json.dumps(rejected))
        assert any("Earlier turns were summarised" in str(m.get("content")) for m in resent), resent
        assert [m.get("content") for m in resent if m.get("role") == "user"][-1] == "continue"
        assert result.get("completed") is True and not result.get("failed"), result.get("final_response")
        assert result.get("final_response") == "done"
        assert not result.get("compression_exhausted")
        stored = _stored(run.db, run.agent.session_id)
        assert stored[-1]["role"] == "assistant" and stored[-1]["content"] == "done", stored[-3:]
        assert [m["content"] for m in stored if m["role"] == "user"].count("continue") == 1


@_E2E
@given(status=st.sampled_from([413, 400]), pairs=st.integers(5, 11))
def test_overflow_with_compression_disabled_ends_the_turn_without_a_summary(
        tmp_path_factory: Any, status: int, pairs: int) -> None:
    """``compression.enabled: false``: the rejection ends the turn as ``compaction_disabled`` after exactly one
    request, nothing is summarised, and the history is kept."""
    _write_config("compression:\n  enabled: false\n")
    provider = Provider(main=lambda i, _m: (status, _REJECTIONS[status]))
    turns = 2 * pairs
    with _Run(tmp_path_factory.mktemp("disabled"), provider, _history(turns, 1_500)) as run:
        result = run.agent.run_conversation("continue", conversation_history=run.rows)
        assert provider.events == [f"main:{status}"], provider.events
        assert result.get("failed") is True and result.get("completed") is False
        assert result.get("compaction_disabled") is True
        assert result.get("failure_reason") == "context_overflow", result.get("failure_reason")
        assert not result.get("compression_exhausted")
        stored = _stored(run.db, "s")
        assert len(stored) >= turns and all("Earlier turns were summarised" not in str(m.get("content"))
                                            for m in stored)


# -- compression timeouts, end to end -------------------------------------------------------------------------

# How long a summariser or worker holds out when nothing stops it: a host that waits it out fails the test.
_HOLD_S = 60.0
_HARD_CEILING_CONFIG = "compression:\n  context_timeout_seconds: 0\n  context_hard_ceiling_seconds: 1\n"


@_E2E
@given(status=st.sampled_from([413, 400]), pairs=st.integers(5, 9))
def test_overflow_recovery_that_times_out_ends_the_turn_without_resending(
        tmp_path_factory: Any, status: int, pairs: int) -> None:
    """The summariser stays silent past the 1 s hard ceiling while recovering a provider rejection: the turn
    fails after the one rejected request (no re-entry), never as ``compression_exhausted`` (a timed-out pass
    proved nothing about the history, so no fresh session is forced), and no row is lost. The context-length
    rejection is typed ``context_compression_timeout``. A pass scheduled so late that the ceiling passed before
    its summary request went out timed out all the same."""
    from agent.compaction.persistence.locks import context_compression_timed_out

    turns = 2 * pairs
    _write_config(_HARD_CEILING_CONFIG)
    provider = Provider(main=lambda i, _m: (status, _REJECTIONS[status]) if i == 0 else (200, None),
                        summary_delay=_HOLD_S)
    with _Run(tmp_path_factory.mktemp("timeout"), provider, _history(turns, 1_500)) as run:
        result = run.agent.run_conversation("continue", conversation_history=run.rows)
        # Waiting for the summary instead of the ceiling would have resent the request.
        assert provider.events in ([f"main:{status}", "summary"], [f"main:{status}"]), provider.events
        assert context_compression_timed_out(run.agent)
        assert result.get("failed") is True and result.get("completed") is False
        if status == 400:
            assert result.get("turn_exit_reason") == "context_compression_timeout", result.get("turn_exit_reason")
        assert result.get("failure_reason") == "context_overflow", result.get("failure_reason")
        assert not result.get("compression_exhausted")
        stored = _stored(run.db, "s")
        assert [m["content"] for m in stored[:turns]] == [m["content"] for m in run.rows]


@_E2E
@given(pairs=st.integers(14, 17))
def test_timed_out_pre_request_pass_still_sends_a_request_that_fits_the_window(
        tmp_path_factory: Any, pairs: int) -> None:
    """Over the threshold but inside the window: the pre-request pass times out (silent summariser, 1 s hard
    ceiling) and the request goes out unchanged, so the turn completes; a timeout is not a refusal to send."""
    from agent.compaction.persistence.locks import context_compression_timed_out

    _write_config(_HARD_CEILING_CONFIG)
    provider = Provider(main=lambda i, _m: (200, _todo_call(i)) if i == 0 else (200, None), summary_delay=_HOLD_S)
    with _Run(tmp_path_factory.mktemp("fits"), provider, _history(2 * pairs, 6_500)) as run:
        result = run.agent.run_conversation("continue", conversation_history=run.rows)
        events = provider.events
        assert events[0] == events[-1] == "main:200" and set(events[1:-1]) <= {"summary"}, events
        assert context_compression_timed_out(run.agent)  # by the ceiling, whether or not the request got out before it
        first, second = provider.bodies
        assert len(second) == len(first) + 2  # the same transcript plus the tool round: nothing was cut
        assert result.get("completed") is True and result.get("final_response") == "done"
        assert not result.get("compression_exhausted")


# -- the per-turn compression budget, end to end --------------------------------------------------------------


@_E2E
@given(proven=st.booleans(), rounds=st.integers(4, 6))
def test_usage_under_the_threshold_after_a_compaction_rearms_the_budget(
        tmp_path_factory: Any, proven: bool, rounds: int) -> None:
    """``compression.max_attempts: 1`` over a turn of tool rounds whose reported usage is over the threshold.
    When the response right after each compaction reports usage under the threshold (the compaction worked),
    the budget re-arms and the turn compacts more than once; when usage stays over, it compacts once."""
    _write_config("compression:\n  max_attempts: 1\n")
    seen = {"summaries": 0}

    def main(i: int, _msgs: list) -> tuple[int, Any]:
        summaries = provider.events.count("summary")
        fresh, seen["summaries"] = summaries > seen["summaries"], summaries
        prompt = 20_000 if (fresh and proven) else 55_000
        message = _todo_call(i) if i < rounds else {"role": "assistant", "content": "done"}
        return 200, (message, {"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5})

    provider = Provider(main=main)
    with _Run(tmp_path_factory.mktemp("rearm"), provider, _history(30, 7_000), max_iterations=rounds + 4) as run:
        result = run.agent.run_conversation("continue", conversation_history=run.rows)
        assert run.agent.max_compression_attempts == 1
        summaries = provider.events.count("summary")
        event(f"proven={proven} summaries={summaries}")
        if proven:
            assert summaries >= 2, provider.events
        else:
            assert summaries == 1, provider.events
        assert result.get("completed") is True and result.get("final_response") == "done"


# -- feasibility of the summariser's window -------------------------------------------------------------------


@settings(max_examples=12, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(aux=st.integers(32_000, 260_000), window=st.sampled_from([128_000, 200_000, 400_000]))
@example(aux=63_999, window=200_000)
@example(aux=64_000, window=200_000)
def test_summariser_window_clamps_or_refuses_the_session(tmp_path_factory: Any, aux: int, window: int) -> None:
    """``auxiliary.compression.context_length`` below the 64K minimum refuses the session; below the trigger it
    lowers the trigger to the summariser's window (durably, with a warning); at or above it changes nothing.
    Probing waits for a request of at least the minimum; a summariser that fits again clears the warning."""
    from agent.auxiliary_task_config import session_auxiliary_scope
    from agent.compaction._feasibility import (
        check_compression_model_feasibility,
        ensure_compression_feasibility_checked,
    )
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH

    threshold = int(window * 0.75)
    provider = Provider(main=lambda i, _m: (200, None))
    with _Run(tmp_path_factory.mktemp("feasible"), provider, [], window=window, threshold=threshold) as run:
        agent, engine = run.agent, run.agent.context_compressor
        aux_cfg = {"compression": {"provider": "custom", "base_url": provider.base_url, "model": "summariser",
                                   "api_key": "k", "context_length": aux}}
        with session_auxiliary_scope(aux_cfg):
            agent._compression_feasibility_checked = False
            ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH - 1)
            assert engine.threshold_tokens == threshold and not agent._compression_feasibility_checked
            if aux < MINIMUM_CONTEXT_LENGTH:
                with pytest.raises(ValueError, match="summariser"):
                    check_compression_model_feasibility(agent)
                assert engine.threshold_tokens == threshold
                return
            ensure_compression_feasibility_checked(agent, MINIMUM_CONTEXT_LENGTH)
            assert agent._compression_feasibility_checked
        if aux < threshold:
            assert engine.threshold_tokens == aux
            assert "Auto-lowered" in (agent._compression_warning or ""), agent._compression_warning
            engine.update_model(model=agent.model, context_length=window, base_url=agent.base_url,
                                api_key=agent.api_key, provider=agent.provider, api_mode=agent.api_mode)
            assert engine.threshold_tokens <= aux  # the clamp survives a same-route window correction
            roomy = {"compression": {**aux_cfg["compression"], "context_length": window}}
            with session_auxiliary_scope(roomy):
                check_compression_model_feasibility(agent)
            assert agent._compression_warning is None
        else:
            assert engine.threshold_tokens == threshold
            assert agent._compression_warning is None


# -- the time-budget wrapper on real worker threads -----------------------------------------------------------

_MARK: contextvars.ContextVar[str] = contextvars.ContextVar("d2_mark", default="unset")
_IDLE_S, _HARD_S = 0.25, 0.3  # real budgets the wrapper has to act on


class _HeldClock:
    """A fence clock (``CompressionCommitFence(monotonic=...)``) that only :meth:`advance` moves, so time the
    machine spends not running a thread is never silence. ``read_by_host`` is set by each read on the thread that
    built it: the wrapper checking its budgets."""

    def __init__(self) -> None:
        self._now, self._host = time.monotonic(), threading.get_ident()
        self.read_by_host = threading.Event()

    def __call__(self) -> float:
        if threading.get_ident() == self._host:
            self.read_by_host.set()
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


def _wrapper_run(kind: str, *, raising_callback: bool = False) -> dict[str, Any]:
    """Run ``run_compress_context_with_progress_timeout`` with a real worker of *kind*; report what came back."""
    from agent.compaction.persistence.locks import (
        CompressionCommitFence,
        run_compress_context_with_progress_timeout,
    )

    messages = [{"role": "user", "content": "keep me"}]
    compressed = [{"role": "user", "content": "summary"}]
    seen: dict[str, Any] = {"overruns": 0, "ran_on": None}
    release, overran = threading.Event(), threading.Event()  # release: set at teardown
    clock = _HeldClock()
    fence = CompressionCommitFence(monotonic=clock if kind in ("streams_then_answers", "commit") else None)
    idle, total, hard = _IDLE_S, 2 * _HOLD_S, None
    if kind == "quick":
        idle = _HOLD_S
    elif kind == "streams_forever":  # only the hard ceiling can end it
        idle, hard = total, _HARD_S
    elif kind == "commit":
        # The ceiling is short, but its deadline is credited _HOLD_S (the machine slept through a local call), so the
        # wrapper cannot reach it before the worker is in its commit, however late the worker starts.
        total = idle
        with fence.clock.local_call():
            clock.advance(_HOLD_S)

    def worker(fence: Any) -> tuple[list, str]:
        seen["ran_on"] = threading.get_ident(), _MARK.get()
        until = time.monotonic() + _HOLD_S
        if kind == "quick":
            return compressed, "new prompt"
        if kind == "silent":
            release.wait(_HOLD_S)
            return compressed, "late prompt"
        if kind == "streams_then_answers":  # 3.6 idle windows, never a whole one without a token
            for _ in range(4):
                clock.advance(idle * 0.9)
                fence.touch_progress()
                clock.read_by_host.clear()
                while not (clock.read_by_host.wait(0.01) or release.is_set() or time.monotonic() >= until):
                    pass
            return compressed, "new prompt"
        if kind == "streams_forever":
            while not release.wait(0.05) and time.monotonic() < until:
                fence.touch_progress()
                fence.extend_deadline(1.0)
            return compressed, "late prompt"
        # "commit": once admitted, the credit is taken back (the ceiling is reached) and the commit outlives it.
        assert fence.begin_commit()
        fence.set_precommit_deadline_monotonic(time.monotonic() - _HOLD_S)
        overran.wait(_HOLD_S)
        release.wait(idle * 2.5)  # further waits past the ceiling, which must not be surfaced again
        fence.finish_commit()
        return compressed, "committed prompt"

    def overrun(_waited: float, _ceiling: float) -> None:
        seen["overruns"] += 1
        overran.set()
        if raising_callback:
            raise RuntimeError("overrun callback failed")

    token = _MARK.set("caller")
    try:
        out, prompt = run_compress_context_with_progress_timeout(
            worker=worker, messages=messages, system_prompt_fallback=lambda: "fallback prompt",
            idle_timeout_seconds=idle, total_ceiling_seconds=total, on_commit_overrun=overrun, stall_fallback=False,
            fence=fence, hard_deadline_monotonic=None if hard is None else time.monotonic() + hard,
        )
    finally:
        _MARK.reset(token)
        release.set()
    return {"out": out, "prompt": prompt, "input": messages, "compressed": compressed, **seen}


@pytest.mark.parametrize(("kind", "raising_callback"), [
    ("quick", False), ("silent", False), ("streams_then_answers", False), ("streams_forever", False),
    ("commit", False), ("commit", True)])
def test_progress_timeout_wrapper_budgets(kind: str, raising_callback: bool) -> None:
    """Idle silence abandons the worker (input returned untouched, lazy fallback prompt); streamed progress keeps
    the wait alive past the idle window; the hard ceiling caps progress that would extend the deadline forever;
    an admitted commit is waited for past the ceiling and its overrun surfaced exactly once. The worker runs off
    the caller's thread with the caller's context.

    No outcome depends on how fast the machine is: a worker that must be waited for cannot run out of budget by
    being scheduled late, and one that must be given up would answer after ``_HOLD_S`` if the wrapper waited."""
    got = _wrapper_run(kind, raising_callback=raising_callback)
    gives_up = kind in ("silent", "streams_forever")
    if got["ran_on"] is None:  # a worker that never got to start within its budget is given up as well
        assert gives_up
    else:
        thread, mark = got["ran_on"]
        assert thread != threading.get_ident() and mark == "caller"
    if gives_up:
        assert got["out"] is got["input"] and got["prompt"] == "fallback prompt"
    else:
        assert got["out"] is got["compressed"]
        assert got["prompt"] == ("committed prompt" if kind == "commit" else "new prompt")
    assert got["overruns"] == (1 if kind == "commit" else 0)


# -- pure policy ----------------------------------------------------------------------------------------------

_TIMEOUT_VALUES = st.one_of(st.none(), st.floats(0.01, 2_000, allow_nan=False), st.integers(1, 2_000),
                            st.sampled_from(["45", "abc", "", "1e3"]))


@pytest.mark.parametrize("host,local", [
    ("localhost:8888", True), ("http://LOCALHOST./v1", True), ("http://127.0.0.2/v1", True),
    ("http://[::1]:8000/v1", True), ("http://0.0.0.0/v1", True), (None, False), ("http://[", False),
    ("https://localhost.invalid/v1", False), ("https://localhost@remote.invalid/v1", False),
    ("http://192.168.1.2/v1", False), ("https://example.invalid/127.0.0.1", False),
])
def test_compression_budget_follows_destination(host, local):
    from agent.auxiliary_client import _effective_aux_timeout
    from agent.auxiliary_task_config import session_auxiliary_scope
    from hermes_cli.timeouts import FloorTimeout

    for seconds in (45, 120, 300, 600):
        with session_auxiliary_scope({"compression": {"timeout": seconds}}):
            budget = _effective_aux_timeout("compression", None, base_url=host)
            assert budget == (seconds if local else max(300, seconds))
            assert isinstance(budget, FloorTimeout) is (not local and seconds < 300)
            assert _effective_aux_timeout("compression", 15, base_url=host) == 15


def _oracle_task_timeout(raw: Any) -> float:
    if raw is None:
        return 30.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 30.0


@_PURE
@given(task=st.sampled_from(["compression", "title_generation", "vision", "web_extract"]),
       raw=_TIMEOUT_VALUES, explicit=st.one_of(st.none(), st.floats(0.5, 900)))
@example(task="compression", raw=120, explicit=None)
@example(task="title_generation", raw=120, explicit=None)
def test_aux_request_timeout_floor(task: str, raw: Any, explicit: float | None) -> None:
    """An explicit per-call timeout wins; else ``auxiliary.<task>.timeout`` (unparseable = 30 s). Only the
    compression task is floored, at 300 s, and only when config chose a smaller value."""
    from agent.auxiliary_client import _effective_aux_timeout
    from agent.auxiliary_task_config import session_auxiliary_scope

    with session_auxiliary_scope({task: {} if raw is None else {"timeout": raw}}):
        got = float(_effective_aux_timeout(task, explicit))
    configured = _oracle_task_timeout(raw)
    if explicit is not None:
        expected = explicit
    elif task == "compression":
        expected = max(configured, 300.0)
    else:
        expected = configured
    assert got == pytest.approx(expected), (task, raw, explicit, got)


@_PURE
@given(idle=st.one_of(st.none(), st.floats(-5, 1_500, allow_nan=False)),
       ceiling=st.one_of(st.none(), st.floats(-5, 3_000, allow_nan=False)),
       aux=st.one_of(st.none(), st.floats(1, 1_200, allow_nan=False)))
def test_idle_and_ceiling_clamps(idle: float | None, ceiling: float | None, aux: float | None) -> None:
    """A positive idle window is never shorter than the aux request budget (bounded by the ceiling), and the
    ceiling never shorter than either; a non-positive idle disables the wrapper and is returned as configured."""
    from agent.auxiliary_client import _effective_aux_timeout
    from agent.auxiliary_task_config import session_auxiliary_scope
    from agent.compaction.persistence.locks import resolve_context_compression_timeouts

    cfg: dict[str, Any] = {}
    if idle is not None:
        cfg["context_timeout_seconds"] = idle
    if ceiling is not None:
        cfg["context_total_ceiling_seconds"] = ceiling
    with session_auxiliary_scope({"compression": {} if aux is None else {"timeout": aux}}):
        budget = float(_effective_aux_timeout("compression", None))
        got_idle, got_ceiling = resolve_context_compression_timeouts(cfg)
    want_idle = 120.0 if idle is None else idle
    want_ceiling = ceiling if ceiling is not None and ceiling > 0 else 600.0
    if want_idle <= 0:
        assert (got_idle, got_ceiling) == (want_idle, want_ceiling)
        return
    assert got_ceiling == max(want_ceiling, want_idle, budget)
    assert got_idle == max(want_idle, min(budget, got_ceiling))
    assert got_idle <= got_ceiling


@_PURE
@given(raw=st.one_of(st.none(), st.booleans(), st.floats(allow_nan=True, allow_infinity=True),
                     st.integers(-10**6, 10**6), st.just(10**400), st.text(max_size=6),
                     st.sampled_from(["30", "nan", "inf", "-1", "0.5"])))
@example(raw=True)
@example(raw=10**400)
@example(raw="nan")
def test_hard_ceiling_parser(raw: Any) -> None:
    """``compression.context_hard_ceiling_seconds`` is a positive finite number of seconds or off (0.0):
    booleans, NaN, infinities, overflow, negatives and junk all turn it off."""
    from agent.compaction.persistence.locks import resolve_context_compression_hard_ceiling

    got = resolve_context_compression_hard_ceiling({"context_hard_ceiling_seconds": raw})
    if isinstance(raw, bool):
        expected = 0.0
    else:
        try:
            value = float(raw or 0)
        except (TypeError, ValueError, OverflowError):
            value = 0.0
        expected = value if math.isfinite(value) and value > 0 else 0.0
    assert got == expected and math.isfinite(got)


@_PURE
@given(attempts=st.integers(0, 12), pending=st.booleans(), prompt=st.integers(-10, 200_000),
       threshold=st.integers(0, 200_000))
@example(attempts=2, pending=True, prompt=10_000, threshold=10_000)
@example(attempts=2, pending=True, prompt=0, threshold=10_000)
@example(attempts=2, pending=True, prompt=9_999, threshold=10_000)
def test_budget_rearm_predicate(attempts: int, pending: bool, prompt: int, threshold: int) -> None:
    """Only a provider-proven success re-arms: attempts spent, a completed compaction pending, and a positive
    prompt count strictly under the threshold."""
    from agent.conversation_loop import _should_rearm_compression_budget

    got = _should_rearm_compression_budget(attempts, completed_compaction_pending=pending, prompt_tokens=prompt,
                                           threshold_tokens=threshold)
    assert got is (attempts > 0 and pending and 0 < prompt < threshold)


@settings(max_examples=15, deadline=None,
          suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture])
@given(ops=st.lists(st.tuples(st.integers(0, 2), st.sampled_from(["mark", "reset"])), min_size=1, max_size=10))
def test_timeout_outcome_is_thread_local(tmp_path_factory: Any, ops: list[tuple[int, str]]) -> None:
    """Overlapping compaction entry points on different threads never see each other's timeout: each thread
    reads back its own last write (a thread that wrote nothing reads no timeout)."""
    from agent.compaction.persistence.locks import (
        context_compression_timed_out,
        mark_context_compression_timed_out,
        reset_context_compression_timeout_outcome,
    )

    provider = Provider(main=lambda i, _m: (200, None))
    with _Run(tmp_path_factory.mktemp("local"), provider, []) as run:
        agent = run.agent
        jobs: list[Any] = []
        reads: dict[int, bool] = {}
        workers: list[threading.Thread] = []
        for t in range(3):
            q: queue.Queue = queue.Queue()
            jobs.append(q)

            def serve(q: queue.Queue = q, t: int = t) -> None:
                while (item := q.get()) is not None:
                    op, done = item
                    if op == "mark":
                        mark_context_compression_timed_out(agent)
                    elif op == "reset":
                        reset_context_compression_timeout_outcome(agent)
                    else:
                        reads[t] = context_compression_timed_out(agent)
                    done.set()

            workers.append(threading.Thread(target=serve, daemon=True))
            workers[-1].start()

        def run_on(t: int, op: str) -> None:
            done = threading.Event()
            jobs[t].put((op, done))
            assert done.wait(5)

        for t, op in ops:
            run_on(t, op)
        for t in range(3):
            run_on(t, "read")
            jobs[t].put(None)
        for w in workers:
            w.join(5)
        for t in range(3):
            mine = [op for tid, op in ops if tid == t]
            assert reads[t] is bool(mine and mine[-1] == "mark"), (ops, reads)
