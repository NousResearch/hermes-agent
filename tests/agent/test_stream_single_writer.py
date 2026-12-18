"""Regression tests for the streaming single-writer invariant (#65991).

A retry that supersedes a still-live SSE stream must fence the old stream out
of the delta sink; otherwise both streams write into the same turn and the
persisted transcript is two coherent responses interleaved token-by-token.

These tests exercise the real ``AIAgent`` guard helpers and the streaming
consume-loop, asserting that exactly one writer ever reaches the turn.
"""
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def _make_agent():
    from run_agent import AIAgent

    agent = AIAgent(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        model="test/model",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.api_mode = "chat_completions"
    agent._interrupt_requested = False
    return agent


def run_in_thread(fn):
    """Run ``fn`` on its own thread; return its result, re-raise its exception, fail if it hangs."""
    out = {}

    def target():
        try:
            out["value"] = fn()
        except BaseException as exc:
            out["error"] = exc
    t = threading.Thread(target=target)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive(), "worker thread hung"
    if "error" in out:
        raise out["error"]
    return out.get("value")


def _chunk(content=None, finish_reason=None, model=None):
    delta = SimpleNamespace(content=content, tool_calls=None, reasoning_content=None, reasoning=None)
    choice = SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model=model, usage=None)


class TestSingleWriterSink:
    def test_superseded_writer_deltas_are_dropped(self):
        """A stale writer (older token, other thread) is fenced; only the
        newest writer reaches the callbacks and the accumulated turn text."""
        agent = _make_agent()
        delivered = []
        agent.stream_delta_callback = lambda t: delivered.append(t)
        agent._stream_callback = None

        a_claimed = threading.Event()
        b_claimed = threading.Event()

        def writer_a():
            agent._claim_stream_writer()  # token 1
            a_claimed.set()
            b_claimed.wait(timeout=2)  # let B supersede us first
            # We are now stale — every sink call must be a no-op.
            agent._fire_stream_delta("A-should-drop")
            agent._fire_reasoning_delta("A-reason-drop")
            agent._record_streamed_assistant_text("A-record-drop")

        def writer_b():
            a_claimed.wait(timeout=2)
            agent._claim_stream_writer()  # token 2 — supersedes A
            b_claimed.set()

        tb = threading.Thread(target=writer_b)
        ta = threading.Thread(target=writer_a)
        tb.start()
        ta.start()
        ta.join(timeout=3)
        tb.join(timeout=3)

        assert delivered == [], "a superseded stream must not deliver any deltas"
        assert "A-record-drop" not in (agent._current_streamed_assistant_text or "")
        assert agent._stream_writer_dropped >= 1

    def test_current_writer_is_never_fenced(self):
        """The active writer always delivers — the guard can only drop a
        stream that a *newer* claim has superseded."""
        agent = _make_agent()
        delivered = []
        agent.stream_delta_callback = lambda t: delivered.append(t)
        agent._stream_callback = None

        agent._claim_stream_writer()
        agent._fire_stream_delta("hello ")
        agent._fire_stream_delta("world")

        assert "".join(delivered) == "hello world"
        assert agent._stream_writer_dropped == 0

    def test_non_claiming_thread_is_not_a_writer(self):
        """A thread that never claimed (a non-streaming delta caller) is never
        treated as a stale writer, even after other attempts have claimed."""
        agent = _make_agent()
        delivered = []
        agent.stream_delta_callback = lambda t: delivered.append(t)
        agent._stream_callback = None

        # Some other thread runs a couple of stream attempts and bumps the token.
        def other():
            agent._claim_stream_writer()
            agent._claim_stream_writer()

        t = threading.Thread(target=other)
        t.start()
        t.join(timeout=3)

        # This (main) thread never claimed → not superseded → delivers.
        assert agent._stream_writer_superseded() is False
        agent._fire_stream_delta("plain")
        assert delivered == ["plain"]

    def test_stream_opening_after_interrupt_does_not_take_the_sink(self):
        """/stop cancels a request whose stream opens late: that open must not supersede the live writer."""
        from agent.chat_completion_helpers import _StreamingCall
        from agent.stream_single_writer import REFUSED_WRITER_TOKEN

        agent = _make_agent()
        live = []
        stale = _StreamingCall(agent, {}, None)
        stale._start_stream_attempt()
        stale._request_cancelled["value"] = True  # interrupted before its stream opened

        run_in_thread(lambda: live.append(agent._claim_stream_writer()))  # the next request's writer
        run_in_thread(lambda: stale._chat_stream_created(SimpleNamespace(response=None)))

        assert stale._writer_token == REFUSED_WRITER_TOKEN  # an explicit refusal, never the unfenced 0/None
        assert agent._stream_writer_token == live[0] and agent._stream_writer_is_current(live[0])

    def test_completed_replay_stopped_mid_reasoning_never_reaches_next_turn(self):
        """A completed-response replay (5xx recovery or completed-object adoption) claims under its own
        attempt: the next turn binding while its reasoning callback is paused fences its text."""
        from agent.chat_completion_helpers import _StreamingCall
        from agent.turn_context import _bind_turn_identity

        agent = _make_agent()
        agent.stream_delta_callback = None
        paused, bound = threading.Event(), threading.Event()
        shown, returned = [], []

        def reason(_text, *a, **kw):
            paused.set()
            assert bound.wait(timeout=5)
        agent.reasoning_callback = reason
        call = _StreamingCall(agent, {}, None)
        attempt = call._start_stream_attempt()
        message = SimpleNamespace(content="OLD", reasoning_content="PAUSE")
        final = SimpleNamespace(choices=[SimpleNamespace(message=message)])

        t = threading.Thread(target=lambda: returned.append(call._replay_final_response(final, attempt)))
        t.start()
        assert paused.wait(timeout=5)
        # The next turn binds while this attempt is still admitted (no request-local cancel seen yet):
        # only the writer claim fences it.
        _bind_turn_identity(agent, "next-task", shown.append, None, None, None)
        bound.set()
        t.join(timeout=5)

        assert not t.is_alive() and returned == [final]  # the receipt survives; only display is fenced
        assert shown == []

    def test_completed_replay_reaches_display_once_when_admitted(self):
        """Control: a live replay displays, reuses an earlier claim by its own attempt (no second bump);
        a replay stopped mid-callback or refused at claim displays nothing but still returns its response."""
        from agent.chat_completion_helpers import _StreamingCall

        agent = _make_agent()
        shown = []
        agent.stream_delta_callback = shown.append
        agent._stream_callback = None
        final = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="NEW", reasoning_content=None))])
        call = _StreamingCall(agent, {}, None)
        attempt = call._start_stream_attempt()
        call._writer_token = agent._claim_stream_writer()
        claimed = agent._stream_writer_token

        assert call._replay_final_response(final, attempt) is final
        assert shown == ["NEW"] and agent._stream_writer_token == claimed

        stopped = _StreamingCall(agent, {}, None)  # admitted, then /stop lands in its reasoning callback
        stopped_attempt = stopped._start_stream_attempt()
        agent.reasoning_callback = lambda *_a, **_kw: stopped._request_cancelled.update(value=True)
        thinking = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="LATE", reasoning_content="r"))])
        assert run_in_thread(lambda: stopped._replay_final_response(thinking, stopped_attempt)) is thinking
        assert shown == ["NEW"]
        claimed = agent._stream_writer_token

        refused = _StreamingCall(agent, {}, None)
        refused_attempt = refused._start_stream_attempt()
        refused._request_cancelled["value"] = True
        assert run_in_thread(lambda: refused._replay_final_response(final, refused_attempt)) is final
        assert shown == ["NEW"] and agent._stream_writer_token == claimed

    def test_replay_rechecks_after_first_delta_and_adopts_a_reused_claim_only_while_current(self):
        """A stop inside ``on_first_delta`` fences reasoning AND text; a claim reused on a fresh worker (no TLS)
        is adopted without a bump while live, refused after a stop, and never displaces a newer writer."""
        from agent.chat_completion_helpers import _StreamingCall
        from agent.stream_single_writer import REFUSED_WRITER_TOKEN

        agent = _make_agent()
        shown = []
        agent.stream_delta_callback, agent._stream_callback = shown.append, None
        agent.reasoning_callback = lambda text, *a, **kw: shown.append(("r", text))
        final = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="OLD", reasoning_content="PAUSE"))])

        def stop(call):
            call._request_cancelled["value"] = True

        first = _StreamingCall(agent, {}, lambda: stop(first))
        assert run_in_thread(lambda: first._replay_final_response(final, first._start_stream_attempt())) is final
        assert shown == [] and first._stream_attempt_is_active(1)  # accounting stays live on a request-only stop

        def preclaimed():
            call = _StreamingCall(agent, {}, None)
            attempt = call._start_stream_attempt()
            call._writer_token = run_in_thread(agent._claim_stream_writer)  # claimed on the opening thread
            return call, attempt

        live, live_attempt = preclaimed()
        token = live._writer_token
        held = []
        agent.reasoning_callback = lambda text, *a, **kw: held.append(getattr(agent._stream_writer_tls, "token", None))
        assert run_in_thread(lambda: live._replay_final_response(final, live_attempt)) is final
        assert held == [token] and shown == ["OLD"] and agent._stream_writer_token == token  # adopted, no bump

        shown.clear()
        agent.reasoning_callback = lambda text, *a, **kw: shown.append(("r", text))
        stopped, stopped_attempt = preclaimed()
        stop(stopped)
        assert run_in_thread(lambda: stopped._replay_final_response(final, stopped_attempt)) is final
        assert shown == [] and stopped._writer_token == REFUSED_WRITER_TOKEN

        overtaken, overtaken_attempt = preclaimed()
        newer = run_in_thread(agent._claim_stream_writer)  # a newer writer bound; this attempt was never cancelled
        assert run_in_thread(lambda: overtaken._replay_final_response(final, overtaken_attempt)) is final
        assert shown == [] and agent._stream_writer_token == newer and overtaken._writer_token == REFUSED_WRITER_TOKEN

    def test_inline_request_hands_the_sink_back_to_the_turn_thread(self):
        """An inline request claims on the turn thread; leaving its scope (even by raising) restores the
        thread's prior state, so the turn thread is again a non-claimer that is never fenced."""
        from agent.stream_delivery import stream_hook_identity

        agent = _make_agent()
        shown = []
        agent.stream_delta_callback = shown.append
        agent._stream_callback = None
        agent._retire_stream_writer()  # turn bind: this thread is a non-claimer
        with pytest.raises(RuntimeError):
            with stream_hook_identity(agent, {"turn_id": "t1"}):
                agent._claim_stream_writer()
                assert agent._stream_writer_tls.hook_identity == {"turn_id": "t1"}
                raise RuntimeError("request failed")
        run_in_thread(agent._claim_stream_writer)  # a later attempt elsewhere bumps the token

        assert not {"token", "transforms", "hook_identity"} & set(vars(agent._stream_writer_tls))
        agent._fire_stream_delta("after")
        assert shown == ["after"]

    def test_stopped_worker_flush_after_new_turn_binds_shows_nothing(self):
        """A stopped worker holding a partial tag flushes after the next turn bound its callback but
        before its request claimed: the held prefix must not reach the new turn's display."""
        from agent.turn_context import _bind_turn_identity

        agent = _make_agent()
        agent.stream_delta_callback = None
        shown = []
        held, bound = threading.Event(), threading.Event()

        def stopped_worker():
            agent._claim_stream_writer()
            agent._fire_stream_delta("<thi")  # partial tag: held by the think scrubber
            held.set()
            assert bound.wait(timeout=5)
            agent._reset_stream_delivery_tracking()  # its late error-path reset

        errors = []

        def guarded():
            try:
                stopped_worker()
            except BaseException as exc:  # surfaced below, never lost on the worker thread
                errors.append(exc)

        t = threading.Thread(target=guarded)
        t.start()
        assert held.wait(timeout=5)
        _bind_turn_identity(agent, "next-task", shown.append, None, None, None)
        bound.set()
        t.join(timeout=5)

        assert not t.is_alive() and errors == []
        assert shown == []


class TestSingleWriterLoop:
    @patch("run_agent.AIAgent._create_request_openai_client")
    @patch("run_agent.AIAgent._close_request_openai_client")
    def test_consume_loop_stops_when_superseded_mid_stream(self, _close, mock_create):
        """The real streaming loop bails out the moment a newer attempt claims
        the sink, so a superseded stream cannot interleave into the turn."""
        agent = _make_agent()
        delivered = []
        agent.stream_delta_callback = lambda t: delivered.append(t)
        agent._stream_callback = None

        def stream_gen():
            yield _chunk(content="first")
            # A concurrent retry supersedes this stream between chunks.
            agent._claim_stream_writer()
            yield _chunk(content="-stale-tail", finish_reason="stop", model="m")

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = stream_gen()
        mock_create.return_value = mock_client

        agent._interruptible_streaming_api_call({})

        assert "".join(delivered) == "first"
        assert "-stale-tail" not in "".join(delivered)

    def test_chat_parser_failure_closes_managed_stream(self):
        agent = _make_agent()
        managed_stream = MagicMock()
        managed_stream.__iter__.return_value = iter([object()])
        managed_stream.final_response = None

        with patch(
            "agent.relay_llm.stream",
            return_value=managed_stream,
        ):
            with pytest.raises(AttributeError):
                agent._interruptible_streaming_api_call({})

        managed_stream.close.assert_called_once()


class TestCodexSingleWriter:
    """The codex_responses path claims the sink and stops when superseded,
    matching the chat_completions/anthropic/bedrock parity added in salvage."""

    def _codex_event(self, event_type, **fields):
        return SimpleNamespace(type=event_type, **fields)

    def test_codex_stream_claims_writer_and_stops_when_superseded(self):
        from agent.codex_runtime import run_codex_stream

        agent = _make_agent()
        agent.api_mode = "codex_responses"
        delivered = []
        agent.stream_delta_callback = lambda t: delivered.append(t)
        agent._stream_callback = None

        def event_gen():
            yield self._codex_event(
                "response.output_text.delta", delta="first", item_id="i1",
            )
            # A concurrent retry supersedes this stream between events.
            agent._claim_stream_writer()
            yield self._codex_event(
                "response.output_text.delta", delta="-stale-tail", item_id="i1",
            )
            yield self._codex_event(
                "response.completed",
                response=SimpleNamespace(
                    id="r1", status="completed", output=[], usage=None,
                ),
            )

        mock_client = MagicMock()
        mock_client.responses.create.return_value = event_gen()

        run_codex_stream(agent, {"model": "gpt-5.3-codex"}, client=mock_client)

        assert "".join(delivered) == "first"
        assert "-stale-tail" not in "".join(delivered)


    def test_codex_interrupt_closes_stream_without_draining_provider(self):
        from agent.codex_runtime import run_codex_stream

        agent = _make_agent()
        agent.api_mode = "codex_responses"
        produced = []
        stream_closed = threading.Event()

        def interrupt_after_first_delta(_text):
            agent._interrupt_requested = True

        agent.stream_delta_callback = interrupt_after_first_delta
        agent._stream_callback = None

        def event_gen():
            try:
                produced.append("first")
                yield self._codex_event(
                    "response.output_text.delta",
                    delta="first",
                    item_id="i1",
                )
                produced.append("lookahead")
                yield self._codex_event(
                    "response.output_text.delta",
                    delta="-unused",
                    item_id="i1",
                )
                produced.append("terminal")
                yield self._codex_event(
                    "response.completed",
                    response=SimpleNamespace(
                        id="r1",
                        status="completed",
                        output=[],
                        usage=None,
                    ),
                )
            finally:
                stream_closed.set()

        mock_client = MagicMock()
        mock_client.responses.create.return_value = event_gen()

        run_codex_stream(agent, {"model": "gpt-5.3-codex"}, client=mock_client)

        assert produced == ["first", "lookahead"]
        assert stream_closed.is_set()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
