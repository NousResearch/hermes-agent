"""#173219: a MoA advisor's timeout is a wall-clock cap, not only a silence guard.

Runs real ``call_llm`` requests against a loopback OpenAI-compatible SSE server: a slow advisor that
keeps streaming, or streams then goes silent, must stop at its deadline after one request.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from agent import auxiliary_client as aux
from agent import moa_loop
from agent.auxiliary_error_policy import Failure

_SLOT = {"provider": "fixture-local", "model": "advisor"}
_MESSAGES = [{"role": "user", "content": "hi"}]


class _Agent:
    _interrupt_requested = False

    def __init__(self) -> None:
        self.touches: list[str] = []

    def _touch_activity(self, desc: str, **_kw: Any) -> None:
        self.touches.append(desc)


def _sse(text: str, finish_reason: str | None = None) -> bytes:
    choice = {"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish_reason}
    payload = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "advisor", "choices": [choice]}
    return f"data: {json.dumps(payload)}\n\n".encode()


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Loopback server; ``state["mode"]`` picks the advisor's behaviour. Yields (state, requests, configure)."""
    stop = threading.Event()
    state: dict[str, Any] = {"mode": "drip", "fail_502": 0}
    requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a: Any) -> None:
            pass

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            requests.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"))
            if state["fail_502"]:
                state["fail_502"] -= 1
                return self._json(502, {"error": {"message": "upstream blip"}})
            if not requests[-1].get("stream"):
                message = {"role": "assistant", "content": "advisor ok"}
                return self._json(200, {"id": "c", "object": "chat.completion", "created": 0, "model": "advisor",
                                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                if state["mode"] == "ok":
                    self.wfile.write(_sse("advisor ok") + _sse("", "stop") + b"data: [DONE]\n\n")
                elif state["mode"] == "drip_then_silence":
                    self.wfile.write(_sse("first "))
                    self.wfile.flush()
                    stop.wait(10.0)
                else:  # "drip": a substantive token every 0.1s for 10s, never silent long enough to stall
                    for i in range(100):
                        self.wfile.write(_sse(f"tok{i} "))
                        self.wfile.flush()
                        if stop.wait(0.1):
                            return
                self.wfile.flush()
            except OSError:
                pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def configure(aux_timeout: float | None = None) -> None:
        home = tmp_path / ".hermes"
        home.mkdir(exist_ok=True)
        config: dict[str, Any] = {"providers": {"fixture-local": {
            "api": f"http://127.0.0.1:{httpd.server_address[1]}/v1", "api_key_env": "FIXTURE_LOCAL_KEY"}}}
        if aux_timeout is not None:
            config["auxiliary"] = {"moa_reference": {"timeout": aux_timeout}}
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setenv("FIXTURE_LOCAL_KEY", "loopback")
        monkeypatch.setattr(moa_loop, "_reference_context_length", lambda *_a, **_k: None)
        aux._evict_cached_clients("fixture-local")
        aux.resolve_provider_client(provider="fixture-local", model="advisor")  # warm before timing

    configure()
    state["mode"] = "ok"  # one real round trip warms lazy imports out of the timed assertions
    assert moa_loop._run_reference(_SLOT, _MESSAGES)[1] == "advisor ok"
    state["mode"] = "drip"
    requests.clear()
    try:
        yield state, requests, configure
    finally:
        stop.set()
        httpd.shutdown()
        httpd.server_close()
        aux._evict_cached_clients("fixture-local")


def _timed_reference(**kwargs: Any) -> tuple[str, float]:
    started = time.monotonic()
    _label, text, _acct = moa_loop._run_reference(_SLOT, _MESSAGES, **kwargs)
    return text, time.monotonic() - started


@pytest.mark.parametrize("agent", [_Agent(), None], ids=["agent", "no-agent"])
def test_continuously_streaming_advisor_stops_at_reference_timeout(server, agent):
    """Tokens every 0.1s never trip the silence window; the wall-clock deadline still stops the
    advisor, with one request (no same-provider retry), with or without an agent hook."""
    _state, requests, _configure = server
    text, elapsed = _timed_reference(reference_timeout=0.6, agent=agent)
    assert text.startswith("[failed:") and "timed out" in text, text
    assert elapsed < 2.0, f"advisor streamed past its 0.6s deadline ({elapsed:.2f}s)"
    assert len(requests) == 1
    if agent is not None:
        assert any("stream progress" in t for t in agent.touches)


def test_stream_that_goes_silent_is_severed_at_the_host_deadline(server):
    """One token then silence: the no-progress window (10s here) would wait; the watchdog timer
    severs the blocked read at the stricter outer deadline, which the advisor never extends."""
    state, requests, _configure = server
    state["mode"] = "drip_then_silence"
    with aux.aux_stream_deadline(time.monotonic() + 0.6):
        text, elapsed = _timed_reference(reference_timeout=10.0, agent=_Agent())
    assert text.startswith("[failed:") and "host deadline" in text, text
    assert elapsed < 2.0, f"silent stream outlived the outer deadline ({elapsed:.2f}s)"
    assert len(requests) == 1


def test_unset_reference_timeout_inherits_the_auxiliary_config_timeout(server):
    _state, requests, configure = server
    configure(aux_timeout=0.6)
    text, elapsed = _timed_reference(reference_timeout=None, agent=_Agent())
    assert text.startswith("[failed:"), text
    assert elapsed < 2.0, f"auxiliary.moa_reference.timeout was not a wall-clock cap ({elapsed:.2f}s)"
    assert len(requests) == 1


def test_transient_5xx_still_retries_the_same_provider(server, monkeypatch):
    """Only timeouts skip the same-provider retry: a fast 502 blip still recovers in budget."""
    state, requests, _configure = server
    state.update(mode="ok", fail_502=1)
    monkeypatch.setattr(aux, "_TRANSIENT_RETRY_BACKOFF_BASE", 0.0)
    text, _elapsed = _timed_reference(reference_timeout=5.0, agent=_Agent())
    assert text == "advisor ok"
    assert len(requests) == 2


def test_reference_deadline_never_extends_a_stricter_outer_deadline(monkeypatch):
    monkeypatch.setattr(aux, "_get_task_timeout", lambda task: 900.0 if task == "moa_reference" else 30.0)
    now = time.monotonic()
    assert moa_loop._reference_deadline(5.0) == pytest.approx(now + 5.0, abs=0.5)
    assert moa_loop._reference_deadline(None) == pytest.approx(now + 900.0, abs=0.5)
    with aux.aux_stream_deadline(now + 1.0):
        assert moa_loop._reference_deadline(5.0) == now + 1.0
    with aux.aux_stream_deadline(now + 60.0):
        assert moa_loop._reference_deadline(5.0) == pytest.approx(now + 5.0, abs=0.5)
    monkeypatch.setattr(aux, "_get_task_timeout", lambda _task: 0.0)
    assert moa_loop._reference_deadline(None) is None


def test_parallel_fanout_carries_the_outer_deadline_into_workers(monkeypatch):
    """``threading.local`` deadlines do not cross into ThreadPoolExecutor workers on their own."""
    seen: list[tuple[str, Any]] = []

    def fake_reference(slot, _messages, **_kw):
        seen.append((threading.current_thread().name, aux._current_aux_stream_deadline()))
        return moa_loop._slot_label(slot), "ok", None

    monkeypatch.setattr(moa_loop, "_run_reference", fake_reference)
    deadline = time.monotonic() + 30.0
    with aux.aux_stream_deadline(deadline):
        results = moa_loop._run_references_parallel([dict(_SLOT), dict(_SLOT, model="b")], _MESSAGES)
    assert [text for _label, text, _acct in results] == ["ok", "ok"]
    assert [d for _name, d in seen] == [deadline, deadline]
    assert all(name != threading.current_thread().name for name, _d in seen)


@pytest.mark.parametrize(("task", "message", "skips"), [
    ("moa_reference", "Auxiliary chat stream stalled: no new output for 60.0s (timed out)", True),
    ("moa_reference", "Auxiliary chat stream timed out at the host deadline (180.0s elapsed)", True),
    ("moa_reference", "Auxiliary chat stream produced no output within 5.0s (no-progress timeout)", False),
    ("moa_aggregator", "Auxiliary chat stream stalled: no new output for 60.0s (timed out)", False),
])
def test_moa_reference_timeouts_skip_the_same_provider_retry(task, message, skips):
    verdict = SimpleNamespace(error_context={"transport": "timeout"})
    assert aux._should_skip_same_provider_retry(task, Failure(TimeoutError(message), verdict)) is skips
