"""Progress-aware deadlines for the Codex auxiliary Responses stream.

Regression tests for the masoria report (Aug 2026): each compression
attempt sat the FULL 300s absolute timeout on a dead Codex stream before
falling back, and repeated attempts stacked into a 20+ minute
"Summarizing thread" stall.

New contract for ``_CodexCompletionsAdapter.create``:

1. No first token within the 60s no-progress window -> fail fast
   (``no-progress timeout`` in the message) so the fallback chain runs
   after ~60s, not 300s.
2. A live stream re-arms the window on every substantive event: a slow
   summary that keeps producing tokens is never killed by the old
   absolute ``total_timeout``.
3. A mid-stream stall (tokens seen, then silence) dies one no-progress
   window after the last token (``stalled`` in the message).
4. The compression critical-path retry gate distinguishes the two: a
   cheap first-token failure still gets the same-provider retry; a
   full-budget stall skips straight to fallback (#54465 semantics).
"""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.auxiliary_client import _CodexCompletionsAdapter, call_llm


def _content_event(text="tok"):
    return SimpleNamespace(type="response.output_text.delta", delta=text)


def _keepalive_event():
    return SimpleNamespace(type="response.in_progress")


def _make_adapter(event_iter):
    real_client = SimpleNamespace(
        base_url="https://chatgpt.com/backend-api/codex",
        responses=SimpleNamespace(create=lambda **_kwargs: event_iter),
        close=lambda: None,
    )
    return _CodexCompletionsAdapter(real_client, "gpt-5.6-sol")


def _consume(stream, *, model, on_event):
    del model
    for event in stream:
        on_event(event)
    return SimpleNamespace(
        output=[SimpleNamespace(
            type="message",
            content=[SimpleNamespace(type="output_text", text="summary")],
        )],
        usage=None,
    )


class TestNoProgressFailFast:
    def test_dead_stream_fails_at_no_progress_window_not_total_timeout(self):
        """Keepalive-only stream dies at the (patched) no-progress window,
        long before the 300s-style total timeout."""

        def _zombie():
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                time.sleep(0.02)
                yield _keepalive_event()

        adapter = _make_adapter(_zombie())
        start = time.monotonic()
        with (
            patch("agent.auxiliary_client._AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 0.3),
            patch("agent.codex_runtime._consume_codex_event_stream", _consume),
            pytest.raises(TimeoutError, match="no-progress timeout"),
        ):
            adapter.create(
                messages=[{"role": "user", "content": "summarize"}],
                timeout=300,
            )
        elapsed = time.monotonic() - start
        assert elapsed < 5.0, f"fail-fast took {elapsed:.1f}s"

    def test_live_stream_outlives_the_old_absolute_total_timeout(self):
        """Tokens arriving inside the window keep the stream alive past
        ``timeout`` — the old code killed this call at total_timeout."""

        def _slow_but_alive():
            # 8 tokens, 0.1s apart: total ~0.8s, well past timeout=0.4.
            for _ in range(8):
                time.sleep(0.1)
                yield _content_event()

        adapter = _make_adapter(_slow_but_alive())
        with (
            patch("agent.auxiliary_client._AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 0.4),
            patch("agent.codex_runtime._consume_codex_event_stream", _consume),
        ):
            response = adapter.create(
                messages=[{"role": "user", "content": "summarize"}],
                timeout=0.4,
            )
        assert response.choices[0].message.content == "summary"

    def test_mid_stream_stall_raises_stalled_timeout(self):
        def _stalls_after_two_tokens():
            yield _content_event()
            yield _content_event()
            deadline = time.monotonic() + 30.0
            while time.monotonic() < deadline:
                time.sleep(0.02)
                yield _keepalive_event()

        adapter = _make_adapter(_stalls_after_two_tokens())
        start = time.monotonic()
        with (
            patch("agent.auxiliary_client._AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 0.3),
            patch("agent.codex_runtime._consume_codex_event_stream", _consume),
            pytest.raises(TimeoutError, match="stalled: no new output"),
        ):
            adapter.create(
                messages=[{"role": "user", "content": "summarize"}],
                timeout=300,
            )
        assert time.monotonic() - start < 5.0

    def test_hard_ceiling_bounds_a_token_drip(self):
        """A degenerate one-token-per-window drip still terminates at the
        _aux_stream_total_ceiling backstop."""

        def _dripper():
            while True:
                time.sleep(0.05)
                yield _content_event()

        adapter = _make_adapter(_dripper())
        with (
            patch("agent.auxiliary_client._AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 5.0),
            patch("agent.auxiliary_client._aux_stream_total_ceiling",
                  return_value=0.3),
            patch("agent.codex_runtime._consume_codex_event_stream", _consume),
            pytest.raises(TimeoutError, match="hard ceiling"),
        ):
            adapter.create(
                messages=[{"role": "user", "content": "summarize"}],
                timeout=300,
            )

    def test_watchdog_timer_fires_while_blocked_before_first_event(self):
        """responses.create() itself can block with zero bytes; the re-armable
        watchdog must mark the timeout (without releasing FDs from its own
        stranger thread — #29507) and the owning thread must surface the
        no-progress TimeoutError without retiring the shared client."""
        release = threading.Event()

        def _blocked_create(**_kwargs):
            release.wait(timeout=30.0)
            return iter([])

        closed_by = []
        real_client = SimpleNamespace(
            base_url="https://chatgpt.com/backend-api/codex",
            responses=SimpleNamespace(create=_blocked_create),
            close=lambda: closed_by.append(threading.get_ident()),
        )
        adapter = _CodexCompletionsAdapter(real_client, "gpt-5.6-sol")
        owner_result: dict = {}
        try:
            with (
                patch("agent.auxiliary_client._AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 0.3),
            ):
                def _run():
                    try:
                        adapter.create(
                            messages=[{"role": "user", "content": "x"}],
                            timeout=300,
                        )
                    except Exception as exc:
                        owner_result["exc"] = exc

                t = threading.Thread(target=_run, daemon=True)
                t.start()
                # Watchdog fires within the patched window; it must NOT
                # close() from its own thread (FD ownership, #29507).
                time.sleep(1.0)
                assert not closed_by, f"stranger-thread close: {closed_by}"
                release.set()
                t.join(timeout=5.0)
            assert isinstance(owner_result.get("exc"), TimeoutError)
            assert "no-progress timeout" in str(owner_result["exc"])
            assert not closed_by, closed_by
        finally:
            release.set()


@pytest.fixture
def codex_sse(monkeypatch):
    """One shared SDK client and a loopback server that can hold either side of a response."""
    from agent.auxiliary_client import _create_openai_client

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    sibling_started, release = threading.Event(), threading.Event()
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            model = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
            seen.append(model)
            if model == "no-headers":
                release.wait(10)
                self.close_connection = True
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def emit(kind, **fields):
                data = ("data: " + json.dumps(dict(type="response." + kind, **fields)) + "\n\n").encode()
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")

            if model == "no-body":
                emit("created", response={"id": "r", "status": "in_progress"})
                release.wait(10)
                self.close_connection = True
                return
            if model in ("streaming", "waiting"):
                if model == "streaming":
                    emit("output_text.delta", delta="start", item_id="m", output_index=0, content_index=0)
                sibling_started.set()
                release.wait(10)
            text = model + " END"
            item = {"type": "message", "id": "m", "role": "assistant",
                    "content": [{"type": "output_text", "text": text, "annotations": []}]}
            emit("output_item.done", output_index=0, item=item)
            emit("completed", response={"id": "r", "status": "completed", "output": [item],
                                        "usage": {"input_tokens": 8, "output_tokens": 2, "total_tokens": 10}})
            self.wfile.write(b"0\r\n\r\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/v1"
        try:
            with _create_openai_client(api_key="local", base_url=url) as client:
                yield client, sibling_started, release, seen
        finally:
            release.set()
            server.shutdown()
            thread.join(5)


@pytest.mark.parametrize("stalled,sibling", [("no-headers", "waiting"), ("no-body", "streaming")])
def test_codex_timeout_spares_another_request_on_the_same_client(codex_sse, stalled, sibling):
    """A stalled request must neither sever a sibling nor poison the next attempt."""
    client, sibling_started, release, seen = codex_sse
    adapter = _CodexCompletionsAdapter(client, "test")

    def call(model):
        return adapter.create(model=model, messages=[], timeout=20,
                              no_progress_timeout=0.5 if model == stalled else 15)

    with ThreadPoolExecutor(2) as executor:
        active = executor.submit(call, sibling)
        try:
            assert sibling_started.wait(5)
            with pytest.raises(TimeoutError, match="no-progress timeout"):
                executor.submit(call, stalled).result(timeout=5)
        finally:
            release.set()
        result = active.result(timeout=5)
    assert result.choices[0].message.content == sibling + " END"
    assert result.choices[0].finish_reason == "stop"
    assert result.usage.total_tokens == 10  # only response.completed carries usage
    assert call("next").choices[0].message.content == "next END"
    assert seen == [sibling, stalled, "next"]


def test_late_codex_watchdog_spares_reused_connection(codex_sse):
    """HTTPX can return a socket to the pool before the SDK owner releases its stream."""
    from agent.auxiliary_client import _CodexStreamGuard

    client, _, release, seen = codex_sse
    http = client._client
    url = str(client.base_url) + "responses"
    guard = _CodexStreamGuard(client, total_timeout=0)
    with http.stream("POST", url, json={"model": "first"}, timeout=10) as first:
        guard.adopt_stream(SimpleNamespace(response=first))
        first.read()  # drain and release the connection while the guard still holds the response
        with http.stream("POST", url, json={"model": "waiting"}, timeout=10) as second:
            assert second.extensions["network_stream"] is first.extensions["network_stream"]
            with ThreadPoolExecutor(1) as executor:
                executor.submit(guard._watchdog_fire).result(timeout=5)
            assert guard.timed_out.is_set()
            release.set()
            assert b"waiting END" in second.read()
    assert seen == ["first", "waiting"]


class TestCompressionRetryGate:
    """First-token failures retry same-provider; stalls skip to fallback."""

    def _run_call_llm(self, primary_error, second_response=None):
        primary_client = MagicMock()
        primary_client.base_url = "https://chatgpt.com/backend-api/codex"
        if second_response is not None:
            primary_client.chat.completions.create.side_effect = [
                primary_error, second_response,
            ]
        else:
            primary_client.chat.completions.create.side_effect = primary_error

        fallback_client = MagicMock()
        fallback_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(
                index=0,
                message=SimpleNamespace(role="assistant", content="fallback"),
                finish_reason="stop",
            )],
            model="fb", usage=None,
        )

        with (
            patch("agent.auxiliary_client._get_cached_client",
                  return_value=(primary_client, "gpt-5.6-sol")),
            patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("auto", "gpt-5.6-sol", None, None, None)),
            patch("agent.auxiliary_client._try_configured_fallback_chain",
                  return_value=(None, None, "")),
            patch("agent.auxiliary_client._try_main_fallback_chain",
                  return_value=(None, None, "")),
            patch("agent.auxiliary_client._try_payment_fallback",
                  return_value=(fallback_client, "fb", "openrouter")) as mock_fb,
            patch("agent.auxiliary_client._TRANSIENT_RETRY_BACKOFF_BASE", 0.0),
        ):
            result = call_llm(
                task="compression",
                messages=[{"role": "user", "content": "summarize"}],
            )
        return result, primary_client, mock_fb

    def test_no_progress_timeout_retries_same_provider(self):
        err = TimeoutError(
            "Codex auxiliary Responses stream produced no output within "
            "60.0s (no-progress timeout, 60.2s elapsed)"
        )
        good = SimpleNamespace(
            choices=[SimpleNamespace(
                index=0,
                message=SimpleNamespace(role="assistant", content="retried"),
                finish_reason="stop",
            )],
            model="gpt-5.6-sol", usage=None,
        )
        result, primary, mock_fb = self._run_call_llm(err, second_response=good)
        assert result.choices[0].message.content == "retried"
        assert primary.chat.completions.create.call_count == 2
        assert not mock_fb.called

    def test_stalled_timeout_skips_same_provider_retry(self):
        err = TimeoutError(
            "Codex auxiliary Responses stream stalled: no new output for "
            "60.0s (247.3s elapsed)"
        )
        result, primary, mock_fb = self._run_call_llm(err)
        assert result.choices[0].message.content == "fallback"
        assert primary.chat.completions.create.call_count == 1
        assert mock_fb.called

    def test_hard_ceiling_timeout_skips_same_provider_retry(self):
        err = TimeoutError(
            "Codex auxiliary Responses stream exceeded 600.0s hard ceiling"
        )
        result, primary, mock_fb = self._run_call_llm(err)
        assert result.choices[0].message.content == "fallback"
        assert primary.chat.completions.create.call_count == 1
        assert mock_fb.called



def test_deadline_hit_is_not_judged_by_the_error_the_stream_then_raised():
    """The stream raises a 401 after the no-progress deadline fired: the timeout is the verdict."""
    import httpx
    import openai

    from agent.auxiliary_error_policy import Failure, auth_refresh, classify_attempt, fallback_label

    def _consume_then_401(_stream, *, on_event, **_kw):
        assert on_event.__self__.timed_out.wait(timeout=5)  # the stream guard's deadline fired
        raise openai.APIError("Error code: 401 - invalid api key", httpx.Request("POST", "https://x.invalid"),
                              body={"code": 401, "message": "invalid"})

    with (
        patch("agent.auxiliary_client._AUX_STREAM_NO_PROGRESS_TIMEOUT_SECONDS", 0.1),
        patch("agent.codex_runtime._consume_codex_event_stream", _consume_then_401),
        pytest.raises(TimeoutError) as caught,
    ):
        _make_adapter(iter(())).create(messages=[{"role": "user", "content": "summarize"}], timeout=300)
    assert caught.value.__context__ is None  # the classifier walks __context__
    verdict = classify_attempt(caught.value, "openai-codex")
    assert (fallback_label(Failure(caught.value, verdict)), auth_refresh(verdict)) == ("request timed out", False)
