"""Zero-mock Hypothesis properties: provider overflow, compaction timeouts and Stop as turn terminals."""

# == r2 group a: overflow and timeout terminals ==
#
# Replaces, with zero-mock properties (or a cited existing zero-mock property, proved by mutation):
#   * tests/agent/test_compression_timeout_terminal.py
#   * tests/agent/test_overflow_overhead_aware_tokens.py
#   * tests/agent/test_overflow_partial_terminal.py
#   * tests/agent/test_overflow_stop_and_safe_exhaustion.py
#   * tests/agent/test_pre_api_compression_timeout_fits_window.py
#
# Every example builds a real ``AIAgent`` routed to a loopback ``FakeLLMServer`` with a private real SQLite store
# (``open_persistence(profile_scope(home=...))`` inside the example's own ``TemporaryDirectory``), the real
# ``ContextCompressor`` and the real config read from the isolated ``$HERMES_HOME/config.yaml``
# (``hermes_home.point_to_llm``). Provider rejections are real HTTP errors on the wire, a Stop is the agent's own
# ``hard_interrupt()`` called from another thread, and a stall is a real silent summary request past
# ``compression.context_hard_ceiling_seconds``.
#
# Stand-ins, each at a boundary:
#   * the model server and the summariser behind it (network boundary): scripted ``Error`` / ``Text`` /
#     ``ToolCall`` / ``Hang`` responses, and ``Raw`` SSE bodies that stream some text and then an SSE ``error``
#     event (the shape a proxy sends when the upstream dies mid-stream);
#   * the Stop issuer (a frontend thread): the summary responder calls the agent's real ``hard_interrupt()``
#     (A7: the ordinary ``interrupt()``) while the turn is inside a compaction;
#   * a heavy tool schema appended to the real agent's ``tools`` list (a large MCP/plugin tool), so the request's
#     tool overhead dwarfs its messages;
#   * output sinks the CLI and gateway install: ``status_callback`` (constructor argument), ``stream_delta_callback``
#     (constructor argument) and ``_print_fn`` (the CLI's renderer slot), and a ``logging.Handler`` on the
#     compression logger to read the size each pass was handed.
#
# Every example sets ``compression.prepare_ahead: false`` so no background checkpoint request competes with the turn's
# own summary requests (each summary request is matched to one planned answer, in order).
#
# Three properties call a production turn helper directly on the real agent, because the moment they pin has no
# network edge a Stop could be timed against: the retry helpers with a Stop (A6) or a redirect (A4)
# already pending, and the 413 image shrink with a Stop pending when the shrink returns (A10).
#
# Properties:
#   A1. A provider rejection the turn cannot recover from ends it failed, and only an overflow of the session's own
#       history marks it ``compression_exhausted``: a 400 context overflow or a 413 whose bytes are mostly prior
#       turns, once the compression budget is spent. A 413 that the new turn dominates, an output-cap rejection
#       (parsed or not) and a pass the summariser aborted keep the session.
#   A2. A stream that delivered text and then died on a context-overflow error ends the turn with the partial-
#       overflow terminal (no continuation request, nothing seeded, a tool-result tail closed by that answer, no
#       exhaustion); the same death on a payload-too-large error keeps the ordinary continuation.
#   A3. A Stop during an overflow recovery pass (context-length 400 or the long-context tier 429) ends the turn
#       interrupted with the recovery's own Stop text after the one rejected request, never failed or exhausted.
#   A4. After an overflow pass the compacted request is resent at once: no sleep and no provider-wait
#       receipt. A pending redirect arms its own restart instead.
#   A5. A Stop during a turn-start pass (threshold preflight or idle compaction) ends the turn interrupted with no
#       request sent; after an idle pass the preflight does not run.
#   A6. A pending Stop wins a retry wait whatever its length, zero included, and never arms the compressed restart.
#   A7. An ordinary interrupt the stalled pass outlives until it times out, during the forced pre-API re-check
#       pass after a provider overflow, ends the turn interrupted, never as the typed compression timeout the same
#       stall alone produces (A11), and nothing more is sent.
#   A8. Every overflow recovery pass is sized with the request's tool schemas counted, not its messages alone.
#   A9. Buffered recovery diagnostics are dropped when the turn recovers; on a terminal failure they reach the
#       status callback as diagnostics, and are printed only while warnings are not muted.
#   A10. A Stop pending when a 413 image shrink returns ends the recovery interrupted instead of resending.
#   A11. A provider-proven overflow's forced pre-API pass that times out fails closed with the typed
#        ``context_compression_timeout`` even when the local estimate fits the window; nothing is resent.
#
# Cited existing zero-mock properties (mutation-proved, see the coverage report):
#   * tests/agent/compaction/test_overflow_413_feasibility_timeout_properties.py
#     ``test_overflow_recovery_that_times_out_ends_the_turn_without_resending`` (a recovery pass that times out
#     ends the turn with no re-entry and never as ``compression_exhausted``) and
#     ``test_timed_out_pre_request_pass_still_sends_a_request_that_fits_the_window`` (a proactive pre-request pass
#     that times out on a fitting request sends it unchanged);
#   * tests/agent/compaction/test_compaction_d6c_properties/test_turn_input_saved_properties.py
#     ``test_f_refused_turn_leaves_no_row_and_a_retry_saves_it_once`` (the turn-start pass that times out on a
#     request over the window refuses it as ``context_compression_timeout`` with nothing sent).
#
# Not covered (the legacy tests stay, see the coverage report):
#   * a Stop landing during the 413 vision-strip (``_try_strip_image_parts_from_tool_messages``): the strip has no
#     network edge, and a Stop pending before it is taken by the compaction pass that always runs first;
#   * the attempt / pressure / MoA refund after a proactive pre-API pass times out on a request that fits: in a real
#     turn the mid-turn elective pass is the post-tool pass and the timeout's cooldown blocks a second one, so the
#     refunded attempt is never spent again.

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, example, given, settings
from hypothesis import strategies as st

from persistence_assembly import open_persistence, profile_scope
from tests.fakes.fake_llm_provider import MODEL_ID, Error, FakeLLMServer, Hang, Raw, Text, ToolCall
from tests.fixtures.storage_seed import seed_session

_a_SID = "r2-a-session"
_a_SUMMARY_MARK = "summarization agent creating a context checkpoint"
_a_SUMMARY = "## Goal\nKeep going.\n## Progress\nEarlier turns were summarised. " + "detail " * 30
_a_PHASES = (Phase.explicit, Phase.reuse, Phase.generate)
_a_SLOW = settings(max_examples=2, deadline=None, phases=_a_PHASES,
                   suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
_a_PINNED = settings(_a_SLOW, max_examples=1)
# Enumerated cells: every reachable cell is pinned with ``@example``, so generation would only repeat one.
_a_CELLS = settings(_a_SLOW, phases=(Phase.explicit,))
_a_HARD_CEILING = {"context_timeout_seconds": 0, "context_hard_ceiling_seconds": 1}

_a_CONTEXT_400 = "This model's maximum context length is 64000 tokens. However, your messages resulted in 90000 tokens."
_a_PROMPT_TOO_LONG = "prompt is too long: 250000 tokens"
_a_LONG_CONTEXT_429 = ("Extra usage is required for long context requests. "
                       "Please enable extra usage in your account settings.")
_a_OUTPUT_CAP = "max_tokens: 65536 > context_window: 200000 - input_tokens: 199000 = available_tokens: 1000"
_a_OUTPUT_CAP_UNPARSED = "max_tokens exceeds the model's output limit"
_a_STREAM_OVERFLOW = "This model's maximum context length is 128000 tokens. However, you requested 140000 tokens."
_a_STREAM_413 = "Request payload too large (413): 5MB exceeds the 4MB limit"
_a_RECOVERY_STOP_TEXT = "Operation interrupted: reducing the request after the provider rejected its size."
_a_RESTART_STOP_TEXT = "Operation interrupted: waiting to retry after context compression."


@pytest.fixture(scope="module")
def a_server() -> Iterator[FakeLLMServer]:
    with FakeLLMServer() as server:
        yield server


@pytest.fixture
def a_llm(a_server: FakeLLMServer, hermes_home: Any, tmp_path: Path,
          monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[FakeLLMServer, Any]]:
    """The isolated home routes the main model and the auto auxiliary route to the loopback server."""
    from agent import auxiliary_client

    a_server.reset()
    hermes_home.point_to_llm(a_server)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    auxiliary_client.shutdown_cached_clients()
    yield a_server, hermes_home
    auxiliary_client.shutdown_cached_clients()


@dataclass
class _a_Chat:
    """One real agent on the loopback server, with what its sinks saw."""

    agent: Any
    server: FakeLLMServer
    statuses: list[tuple[str, str]] = field(default_factory=list)
    printed: list[str] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)  # the summary plan step each summary request consumed

    def turn(self, message: str, history: list[dict[str, Any]]) -> dict[str, Any]:
        return self.agent.run_conversation(message, conversation_history=history)

    def mains(self) -> list[dict[str, Any]]:
        return self.server.main_requests()

    def said(self, needle: str) -> list[str]:
        return [str(m) for _k, m in self.statuses if needle in str(m)]


@contextmanager
def _a_chat(server: FakeLLMServer, home: Any, *, compression: dict[str, Any] | None = None,
            display: dict[str, Any] | None = None, plan: tuple[str, ...] = ("ok",),
            script: Any = None, prompt_tokens: Callable[[dict[str, Any]], int] | None = None,
            stream: bool = False) -> Iterator[_a_Chat]:
    """Fresh config, server script and store for one example. ``plan`` answers summary requests in order (the last
    step repeats): ``ok`` summarises, ``hang`` stays silent, ``stop`` presses Stop first (``soft``: an ordinary
    interrupt), ``fail`` is a 400."""
    from run_agent import AIAgent

    home.write_config({}, merge=False)
    # Summaries inline, in one order: no background prepare-ahead checkpoint request competes with the turn's own.
    extra: dict[str, Any] = {"compression": {"prepare_ahead": False, **(compression or {})}}
    if display:
        extra["display"] = display
    home.point_to_llm(server, extra_config=extra)
    server.reset(script=script, prompt_tokens_fn=prompt_tokens)
    steps = list(plan)
    holder: list[_a_Chat] = []

    def summariser(record: dict[str, Any]) -> Any:
        if _a_SUMMARY_MARK not in json.dumps(record["body"].get("messages")).lower():
            return Text("A title")  # a background title request: answer at once
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        holder[0].summaries.append(step)
        if "soft" in step:  # an ordinary interrupt (a new message), which compaction lets finish
            holder[0].agent.interrupt()
        elif "stop" in step:
            holder[0].agent.hard_interrupt()
        if "hang" in step:
            return Hang(4)
        if "fail" in step:
            return Error(400, "summary model refused the request")
        return Text(_a_SUMMARY)

    server.set_aux_responder(summariser)
    with tempfile.TemporaryDirectory(prefix="r2-a-store-", ignore_cleanup_errors=True) as tmp:
        store = open_persistence(profile_scope(home=Path(tmp)))
        try:
            seed_session(store, _a_SID, "cli")
            statuses: list[tuple[str, str]] = []
            deltas: list[str] = []
            agent = AIAgent(
                base_url=server.base_url, api_key="sk-fake-test", provider="custom", model=MODEL_ID,
                quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
                session_id=_a_SID, persistence=store, status_callback=lambda *a: statuses.append(a),
                stream_delta_callback=deltas.append if stream else None,
            )
            chat = _a_Chat(agent=agent, server=server, statuses=statuses)
            agent._print_fn = lambda *a, **_k: chat.printed.append(" ".join(map(str, a)))
            holder.append(chat)
            try:
                yield chat
            finally:
                agent.close()
        finally:
            store.close()


def _a_history(turns: int, chars: int) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": f"record {i} " + "x" * chars}
            for i in range(turns)]


def _a_sse_death(text: str, error: str) -> Raw:
    """Stream ``text`` then an SSE ``error`` event, with no finish chunk."""
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": MODEL_ID,
             "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]}
    body = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps({'error': {'message': error}})}\n\n"
    return Raw(body=body, content_type="text/event-stream")


def _a_first_main_then(first: Any, then: Any) -> Callable[[dict[str, Any]], Any]:
    seen: list[int] = []

    def script(_record: dict[str, Any]) -> Any:
        seen.append(1)
        return first if len(seen) == 1 else then
    return script


# -- A1. which unrecoverable rejections exhaust the session -----------------------------------------------------

_a_REJECTIONS: dict[str, tuple[Error, str, bool, dict[str, Any]]] = {
    # kind: (rejection, message geometry, exhausted?, compression config)
    "history_400": (Error(400, _a_CONTEXT_400), "history", True, {"max_attempts": 1}),
    "history_413": (Error(413, "Request entity too large"), "history", True, {"max_attempts": 1}),
    "no_progress_400": (Error(400, _a_STREAM_OVERFLOW), "small", True, {"max_attempts": 1}),
    "no_progress_413": (Error(413, "Request entity too large"), "small", True, {"max_attempts": 1}),
    "new_turn_413": (Error(413, "Request entity too large"), "new_turn", False, {"max_attempts": 1}),
    "output_cap": (Error(400, _a_OUTPUT_CAP), "small", False, {"max_attempts": 1}),
    "output_cap_unparsed": (Error(400, _a_OUTPUT_CAP_UNPARSED), "small", False, {"max_attempts": 1}),
    "aborted_413": (Error(413, "Request entity too large"), "history", False, {"abort_on_summary_failure": True}),
    "aborted_400": (Error(400, _a_CONTEXT_400), "history", False, {"abort_on_summary_failure": True}),
}


@_a_CELLS
@example(kind="history_400", chars=4_000)
@example(kind="history_413", chars=4_000)
@example(kind="no_progress_400", chars=400)
@example(kind="no_progress_413", chars=400)
@example(kind="new_turn_413", chars=400)
@example(kind="output_cap", chars=400)
@example(kind="output_cap_unparsed", chars=400)
@example(kind="aborted_413", chars=4_000)
@example(kind="aborted_400", chars=4_000)
@given(kind=st.sampled_from(sorted(_a_REJECTIONS)), chars=st.integers(min_value=300, max_value=5_000))
def test_a1_only_a_history_overflow_marks_the_session_exhausted(a_llm, kind, chars):
    server, home = a_llm
    rejection, shape, exhausts, compression = _a_REJECTIONS[kind]
    history = {"history": _a_history(24, max(chars, 3_000)), "new_turn": _a_history(24, min(chars, 400)),
               "small": _a_history(6, min(chars, 400))}[shape]
    message = "z" * 40_000 if shape == "new_turn" else "continue"
    plan = ("fail",) if kind.startswith("aborted") else ("ok",)
    with _a_chat(server, home, compression=compression, plan=plan, script=lambda _r: rejection) as chat:
        result = chat.turn(message, history)
        assert result.get("failed") is True and result.get("completed") is False, result.get("final_response")
        assert bool(result.get("compression_exhausted")) is exhausts, (kind, result.get("final_response"))
        if kind == "output_cap_unparsed":  # a request-parameter rejection: failed fast, never compressed
            assert result.get("failure_reason") == "format_error" and chat.summaries == []
        assert not result.get("interrupted")
        # Bounded: the rejected request, at most one resend per spent attempt.
        assert 1 <= len(chat.mains()) <= 2, len(chat.mains())
        assert [m["content"] for m in result["messages"] if m.get("role") == "user"][-1] == message


# -- A2. a stream that dies on an overflow after partial delivery -----------------------------------------------


@_a_CELLS
@example(kind="overflow", prior_tool=False, words=3)
@example(kind="overflow", prior_tool=True, words=3)
@example(kind="payload", prior_tool=False, words=3)
@given(kind=st.sampled_from(["overflow", "payload"]), prior_tool=st.booleans(), words=st.integers(1, 8))
def test_a2_partial_stream_overflow_ends_the_turn_and_a_413_partial_continues(a_llm, kind, prior_tool, words):
    from agent.turn_truncation import _CONTEXT_OVERFLOW_PARTIAL_FINAL

    server, home = a_llm
    partial = "Here is my long partial answer " + " ".join(f"part{i}" for i in range(words))
    death = _a_sse_death(partial, _a_STREAM_OVERFLOW if kind == "overflow" else _a_STREAM_413)
    script = [*([ToolCall("todo", {})] if prior_tool else []), death, Text(" and the rest")]
    with _a_chat(server, home, script=script, stream=True) as chat:
        result = chat.turn("continue", _a_history(4, 100))
        mains = chat.mains()
        messages = result["messages"]
        if kind == "payload":
            # The ordinary continuation: the next request carries the partial as the assistant's text so far.
            assert len(mains) == 2 + prior_tool, len(mains)
            assert partial in [m.get("content") for m in mains[-1]["messages"] if m.get("role") == "assistant"]
            assert result.get("completed") is True and result.get("final_response") == f"{partial} and the rest"
            return
        assert len(mains) == 1 + prior_tool, len(mains)  # no continuation request
        assert result.get("failed") is True and result.get("final_response") == _CONTEXT_OVERFLOW_PARTIAL_FINAL
        assert "compression_exhausted" not in result  # nothing was compressed, nothing proved
        assert all(partial not in str(m.get("content")) for m in messages)  # the partial was not seeded
        if prior_tool:  # the tool-result tail is closed by that answer, so the next user turn alternates
            assert messages[-1] == {**messages[-1], "role": "assistant", "content": _CONTEXT_OVERFLOW_PARTIAL_FINAL}
            assert messages[-2]["role"] == "tool"
        else:  # no fragment and no nudge: the transcript still ends on the user's turn
            assert messages[-1] == {**messages[-1], "role": "user", "content": "continue"}


# -- A3. Stop during an overflow recovery pass -------------------------------------------------------------------


@_a_CELLS
@example(kind="context_400").via("the context-length recovery")
@example(kind="long_context_429").via("the long-context tier recovery")
@given(kind=st.sampled_from(["context_400", "long_context_429"]))
def test_a3_stop_during_overflow_recovery_ends_the_turn_interrupted(a_llm, kind):
    server, home = a_llm
    rejection = Error(400, _a_PROMPT_TOO_LONG) if kind == "context_400" else Error(429, _a_LONG_CONTEXT_429)
    with _a_chat(server, home, plan=("stop",), script=lambda _r: rejection) as chat:
        result = chat.turn("continue", _a_history(24, 4_000))
        assert chat.summaries == ["stop"]
        assert result.get("interrupted") is True and not result.get("failed"), result.get("final_response")
        assert result.get("final_response") == _a_RECOVERY_STOP_TEXT
        assert "compression_exhausted" not in result
        assert len(chat.mains()) == 1  # nothing was resent after the Stop
        assert not chat.said("retrying")  # no buffered retry diagnostics were replayed


# -- A4. the compressed retry goes out at once -------------------------------------------------------------------


@_a_CELLS
@example(kind="context_400")
@example(kind="payload_413")
@example(kind="long_context_429")
@given(kind=st.sampled_from(["context_400", "payload_413", "long_context_429"]))
def test_a4_the_compressed_retry_goes_out_without_a_wait_or_a_wait_receipt(a_llm, fake_clock, kind):
    from agent import turn_interrupt_exit

    server, home = a_llm
    fake_clock.install(turn_interrupt_exit)  # records every sleep the retry helpers take
    rejection = {"context_400": Error(400, _a_PROMPT_TOO_LONG), "payload_413": Error(413, "Request entity too large"),
                 "long_context_429": Error(429, _a_LONG_CONTEXT_429)}[kind]
    with _a_chat(server, home, script=[rejection, Text("Recovered")]) as chat:
        result = chat.turn("continue", _a_history(24, 4_000))
        assert result.get("completed") is True and result.get("final_response") == "Recovered", result
        assert chat.summaries and len(chat.mains()) == 2  # compacted, then resent once
        assert fake_clock.sleep_calls == []
        assert "retry_receipts" not in result and not chat.said("provider retry wait")


def test_a4_a_pending_redirect_arms_its_own_restart_instead_of_the_compressed_one(a_llm):
    from agent.turn_interrupt_exit import restart_after_compression
    from agent.turn_retry_state import TurnRetryState

    server, home = a_llm
    with _a_chat(server, home) as chat:
        chat.agent._model_request_active.set()  # a redirect is accepted only while a model request is live
        assert chat.agent.redirect("use the other file") is True
        retry = TurnRetryState()
        rows = [{"role": "user", "content": "q"}]
        assert restart_after_compression(chat.agent, retry, messages=rows, conversation_history=[],
                                         api_call_count=1) is None
        assert retry.restart_with_redirected_messages is True
        assert retry.restart_with_compressed_messages is False


# -- A5. Stop during a turn-start pass ---------------------------------------------------------------------------


@_a_CELLS
@example(trigger="threshold").via("the threshold preflight after a turn that reported 200k prompt tokens")
@example(trigger="idle").via("an idle pass on a turn whose preflight would also fire")
@given(trigger=st.sampled_from(["threshold", "idle"]))
def test_a5_stop_during_a_turn_start_pass_sends_nothing(a_llm, trigger):
    server, home = a_llm
    compression = {"idle_compact_after_seconds": 60} if trigger == "idle" else None
    script = [Text("primed", prompt_tokens=200_000), Text("never")]
    with _a_chat(server, home, compression=compression, plan=("stop",), script=script) as chat:
        # A first turn reports 200k prompt tokens, so the next turn's preflight is anchored on real usage.
        history = chat.turn("prime", _a_history(24, 4_000))["messages"]
        if trigger == "idle":  # the transcript's own timestamps say the session sat idle for two hours
            history = [{**row, "timestamp": time.time() - 7_200} for row in history]
        chat.statuses.clear()
        before = len(chat.mains())
        result = chat.turn("continue", history)
        assert chat.summaries == ["stop"]
        assert result.get("interrupted") is True and not result.get("failed"), result
        assert "compression_exhausted" not in result
        assert len(chat.mains()) == before  # no request this turn
        preflight = chat.said("Preflight compression")
        assert bool(preflight) is (trigger == "threshold"), chat.statuses  # an idle pass skips the preflight
        if trigger == "idle":
            assert chat.said("idle")


# -- A6. a pending Stop wins the retry pause ---------------------------------------------------------------------


@settings(max_examples=6, deadline=None, phases=_a_PHASES,
          suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow])
@example(wait=0.0, stop=True)
@example(wait=0.0, stop=False)
@given(wait=st.sampled_from([0.0, 0.05, 0.3]), stop=st.booleans())
def test_a6_a_pending_stop_wins_the_retry_pause_whatever_its_length(a_llm, wait, stop):
    from agent.turn_interrupt_exit import interruptible_backoff_sleep, restart_after_compression
    from agent.turn_retry_state import TurnRetryState

    server, home = a_llm
    with _a_chat(server, home) as chat:
        rows = [{"role": "user", "content": "q"}]
        if stop:
            chat.agent.hard_interrupt()
        retry = TurnRetryState()
        verdict = interruptible_backoff_sleep(
            chat.agent, wait, retry, messages=rows, conversation_history=[], api_call_count=1,
            abort_message="stopped", interrupt_text="stopped during the wait", activity_label="waiting",
        )
        if not stop:
            assert verdict is None and not retry.restart_with_compressed_messages
            return
        assert verdict is not None and verdict["interrupted"] is True
        assert verdict["final_response"] == "stopped during the wait"
        chat.agent.hard_interrupt()
        restarted = restart_after_compression(chat.agent, retry, messages=rows, conversation_history=[],
                                              api_call_count=1)
        assert restarted is not None and restarted["interrupted"] is True
        assert restarted["final_response"] == _a_RESTART_STOP_TEXT
        assert retry.restart_with_compressed_messages is False


# -- A7. Stop wins over a stalled forced pre-API pass ------------------------------------------------------------


@_a_PINNED
@given(chars=st.integers(min_value=390_000, max_value=420_000))
def test_a7_stop_during_a_stalled_pre_api_pass_ends_interrupted(a_llm, chars):
    """The provider rejected the request as too long, recovery compacted, and the forced pre-API re-check pass
    stalls past the hard ceiling while an ordinary interrupt arrives (one compaction lets finish, so the pass
    also times out): the turn ends interrupted, never as the typed compression timeout the same stall alone
    produces (A11), and nothing is resent. A hard Stop during a pass is A3 and A5."""
    stop = "soft"
    server, home = a_llm
    script = _a_first_main_then(Error(400, "prompt is too long: 150000 tokens"), Text("done"))
    with _a_chat(server, home, compression=_a_HARD_CEILING, plan=("ok", f"{stop} hang"), script=script) as chat:
        result = chat.turn("Q " + "z" * chars, _a_history(30, 3_000))
        assert chat.summaries == ["ok", f"{stop} hang"]
        assert chat.said("Pre-API compression")
        assert result.get("interrupted") is True and not result.get("failed"), result.get("final_response")
        assert "compression_exhausted" not in result
        assert result.get("turn_exit_reason") != "context_compression_timeout"
        assert len(chat.mains()) == 1


# -- A8. overflow recovery passes count the tool schemas ---------------------------------------------------------


class _a_SizeLog(logging.Handler):
    """Reads the size each compression pass was started with from the compression logger."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.sizes: list[int] = []

    def emit(self, record: logging.LogRecord) -> None:
        if (match := re.search(r"compression started: .* tokens=~([\d,]+)", record.getMessage())):
            self.sizes.append(int(match.group(1).replace(",", "")))


_a_HEAVY_TOOL = {"type": "function", "function": {
    "name": "heavy_tool", "description": "Heavy schema padding. " * 2_000,
    "parameters": {"type": "object", "properties": {}}}}
_a_OVERFLOWS = {
    "413": Error(413, "Request entity too large"),
    "context_overflow": Error(400, "This endpoint's maximum context length is 128000 tokens. However, you requested "
                                   "about 200000 tokens. Please reduce the length of the messages."),
    "prompt_too_long": Error(400, "prompt is too long: 233153 tokens > 200000 maximum"),
    "long_context_429": Error(429, _a_LONG_CONTEXT_429),
}


@_a_CELLS
@example(kind="413")
@example(kind="context_overflow")
@example(kind="prompt_too_long")
@example(kind="long_context_429")
@given(kind=st.sampled_from(sorted(_a_OVERFLOWS)))
def test_a8_every_overflow_recovery_pass_counts_the_tool_schemas(a_llm, kind):
    from agent.model_metadata import estimate_messages_tokens_rough

    server, home = a_llm
    history = _a_history(2, 20)
    assert estimate_messages_tokens_rough([*history, {"role": "user", "content": "hello"}]) < 500
    log = logging.getLogger("agent.compaction.conversation_compression")
    sizes = _a_SizeLog()
    old_level = log.level
    log.addHandler(sizes)
    log.setLevel(logging.INFO)
    try:
        with _a_chat(server, home, script=[_a_OVERFLOWS[kind], Text("Recovered")]) as chat:
            chat.agent.tools = [*chat.agent.tools, _a_HEAVY_TOOL]
            chat.turn("hello", history)
    finally:
        log.removeHandler(sizes)
        log.setLevel(old_level)
    assert sizes.sizes, "recovery never started a compression pass"
    assert all(size >= 5_000 for size in sizes.sizes), sizes.sizes  # ~10k tokens of schema, ~60 of messages


# -- A9. buffered recovery diagnostics ---------------------------------------------------------------------------


@_a_CELLS
@example(muted=False, recovers=False)
@example(muted=True, recovers=False)
@example(muted=False, recovers=True)
@given(muted=st.booleans(), recovers=st.booleans())
def test_a9_recovery_diagnostics_flush_only_on_failure_and_respect_muting(a_llm, muted, recovers):
    from gateway.warning_notifications import DiagnosticText

    server, home = a_llm
    tier = Error(429, _a_LONG_CONTEXT_429)
    # A recovered turn is followed by one that fails at once (an output-cap rejection with no stated budget):
    # its failure flush must not replay the earlier turn's dropped diagnostics.
    script = [tier, Text("Recovered"), Error(400, _a_OUTPUT_CAP_UNPARSED)] if recovers else (lambda _r: tier)
    with _a_chat(server, home, compression={"max_attempts": 1},
                 display={"suppress_warning_notifications": muted}, script=script) as chat:
        result = chat.turn("continue", _a_history(24, 4_000))
        reduced = [m for _k, m in chat.statuses if "Context reduced to 200,000" in str(m)]
        printed = [p for p in chat.printed if "Context reduced to 200,000" in p]
        if recovers:
            assert result.get("final_response") == "Recovered"
            assert not reduced and not printed  # dropped on recovery
            failed = chat.turn("again", result["messages"])
            assert failed.get("failed") is True
            assert not [m for _k, m in chat.statuses if "Context reduced to 200,000" in str(m)]  # never replayed
            return
        assert result.get("failed") is True
        assert len(reduced) == 1 and isinstance(reduced[0], DiagnosticText), chat.statuses
        assert bool(printed) is not muted, (muted, chat.printed)


# -- A10. Stop pending when a 413 image shrink returns -----------------------------------------------------------


def _a_png_data_url(nbytes: int) -> str:
    from PIL import Image

    side = int((nbytes / 3) ** 0.5) + 1
    image = Image.frombytes("RGB", (side, side), os.urandom(side * side * 3))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@_a_PINNED
@given(nbytes=st.sampled_from([1_200_000, 1_600_000]))
def test_a10_a_stop_pending_after_a_413_image_shrink_ends_the_recovery(a_llm, nbytes):
    from agent.turn_overflow import _Recovery, _recover_payload_too_large
    from agent.turn_retry_state import TurnRetryState

    server, home = a_llm
    url = _a_png_data_url(nbytes)
    rows = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": url}}]}]
    wire = json.loads(json.dumps(rows))
    with _a_chat(server, home) as chat:
        st_ = _Recovery(agent=chat.agent, api_messages=wire, system_message="sys", active_system_prompt="sys",
                        effective_task_id="t", api_call_count=1, max_compression_attempts=3, messages=rows,
                        conversation_history=[], approx_tokens=1_000, compression_attempts=0)
        chat.agent.hard_interrupt()
        size = len(json.dumps(wire))
        verdict = _recover_payload_too_large(st_, TurnRetryState(), f"Request payload too large: {size} bytes exceeds the {size // 2} byte limit")
        assert len(json.dumps(wire)) < size  # the shrink really ran on the wire copy
        assert verdict.action == "return" and verdict.result is not None, verdict.action
        assert verdict.result["interrupted"] is True and "compression_exhausted" not in verdict.result
        assert chat.summaries == [] and server.main_requests() == []


# -- A11. a forced provider-overflow pre-API pass that times out -------------------------------------------------


@_a_PINNED
@given(chars=st.integers(min_value=390_000, max_value=420_000))
def test_a11_a_timed_out_forced_overflow_pass_fails_closed_inside_the_window(a_llm, chars):
    from agent.compaction.conversation_compression import request_exceeds_model_window

    server, home = a_llm
    script = _a_first_main_then(Error(400, "prompt is too long: 150000 tokens"), Text("done"))
    with _a_chat(server, home, compression=_a_HARD_CEILING, plan=("ok", "hang"), script=script) as chat:
        result = chat.turn("Q " + "z" * chars, _a_history(30, 3_000))
        assert chat.summaries == ["ok", "hang"]
        pre_api = chat.said("Pre-API compression")
        assert pre_api, chat.statuses
        tokens = int(re.search(r"~([\d,]+) tokens", pre_api[0]).group(1).replace(",", ""))
        assert request_exceeds_model_window(chat.agent, tokens) is False  # the local estimate fits the window
        assert result.get("failed") is True and result.get("turn_exit_reason") == "context_compression_timeout"
        assert len(chat.mains()) == 1  # the provider's rejection is not refuted by the estimate: nothing resent

