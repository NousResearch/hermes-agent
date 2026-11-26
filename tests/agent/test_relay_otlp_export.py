"""BYO OTel end to end: ``telemetry.otlp`` -> real NeMo Relay 0.11 -> a local OTLP/HTTP collector.

Drives a real Hermes Relay turn (session + turn scopes, a managed LLM call, a managed tool call, an
approval hook) through the synthesized plugins file and inspects every byte the collector receives.
OTLP/HTTP protobuf carries strings as raw UTF-8, so a canary absent from the captured bodies was
not exported in any attribute, event or resource.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

CANARY = "CANARY_7f3a_DO_NOT_EXPORT"
TOKEN = "Bearer tok-c4f2-secret-value"
SESSION_ID = "byo-otel-session"
MODEL = "test/main-model"


def _relay():
    relay = pytest.importorskip("nemo_relay")
    from importlib.metadata import version

    if tuple(int(p) for p in version("nemo-relay").split(".")[:2]) < (0, 11):
        pytest.skip(f"nemo-relay {version('nemo-relay')} < 0.11")
    if getattr(relay, "_native", None) is None:
        pytest.skip("NeMo Relay native binding is unavailable on this platform")
    return relay


class _Collector:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                collector.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                self.send_response(200)
                self.send_header("content-type", "application/x-protobuf")
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def body(self) -> bytes:
        return b"".join(body for _, _, body in self.requests)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def collector():
    c = _Collector()
    yield c
    c.close()


@pytest.fixture
def relay_env(tmp_path, monkeypatch):
    """A Hermes home with no Relay files anywhere Relay looks, and the OTLP token in the env."""
    from agent import relay_otlp_config, relay_runtime

    _relay()
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, raising=False)
    for name in ("OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("BYO_OTEL_TOKEN", TOKEN)
    relay_runtime._reset_for_tests()
    yield home
    relay_runtime._reset_for_tests()
    relay_otlp_config.set_active(None)


def _use_config(monkeypatch, **otlp):
    from agent import relay_otlp_config

    section = {"enabled": True, "headers_env": {"Authorization": "BYO_OTEL_TOKEN"},
               "content_mode": "fenced_metadata", "include_shared_metrics_marks": False,
               "resource_attributes": {"deployment.environment.name": "ci"}, **otlp}
    cfg = {"telemetry": {"otlp": section, "shared_metrics": {"enabled": False, "send": False}}}
    monkeypatch.setattr(relay_otlp_config, "_load_effective_config", lambda: cfg)
    return cfg


def _chat_response(request):
    assert CANARY in str(request["messages"])  # the provider still gets the real prompt
    return {"id": "r", "object": "chat.completion", "created": 0, "model": MODEL,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": f"answer {CANARY}"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}}


def _run_turn(*, approval: bool = False) -> dict:
    """One real Hermes Relay turn; returns what the LLM and tool callbacks observed."""
    from agent import relay_llm, relay_runtime, relay_tools
    from hermes_cli.lifecycle import invoke_hook

    seen: dict = {}
    coordinator = relay_runtime.SESSION_COORDINATOR
    profile_key = relay_runtime.current_profile_key()
    lease = coordinator.acquire_conversation(profile_key=profile_key, session_id=SESSION_ID, platform="cli")
    turn = coordinator.begin_turn(lease, turn_id="turn-1", task_id="task-1")
    try:
        seen["llm"] = relay_llm.execute(
            {"model": MODEL, "messages": [{"role": "user", "content": f"secret prompt {CANARY}"}]},
            _chat_response, name="openai.chat_completions", model_name=MODEL, session_id=SESSION_ID,
            metadata={"api_mode": "chat_completions", "api_request_id": f"req-{CANARY}"},
        )

        def tool(args):
            seen["tool_args"] = args
            return {"stdout": f"tool output {CANARY}"}

        seen["tool"] = relay_tools.execute(
            "terminal", {"command": f"echo {CANARY}"}, tool, session_id=SESSION_ID, tool_call_id="call-1",
            metadata={"note": CANARY},
        )
        if approval:
            invoke_hook("post_approval_response", session_id=SESSION_ID, tool_call_id="call-1",
                        tool_name="terminal", command=f"rm -rf {CANARY}", choice="once")
    finally:
        coordinator.end_turn(turn, outcome="success")
        coordinator.finalize_conversation(profile_key=profile_key, session_id=SESSION_ID)
    seen["plugins_active"] = relay_runtime.get_runtime()._plugins_active()
    relay_runtime._reset_for_tests()  # flushes subscribers and closes the activation
    return seen


def _wait_for(collector, predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not predicate(collector.body):
        time.sleep(0.05)
    return collector.body


def test_fenced_metadata_exports_spans_with_zero_content(relay_env, collector, monkeypatch):
    _use_config(monkeypatch, endpoint=collector.url)
    seen = _run_turn()
    body = _wait_for(collector, lambda b: b"hermes.turn" in b)

    assert seen["plugins_active"] is True
    assert CANARY in str(seen["llm"]) and CANARY in str(seen["tool_args"])  # the turn is unaffected
    assert collector.requests and all(path == "/v1/traces" for path, _, _ in collector.requests)
    assert all(headers.get("authorization") == TOKEN for _, headers, _ in collector.requests)
    for span in (b"hermes.session", b"hermes.turn", b"openai.chat_completions", b"terminal"):
        assert span in body
    assert b"hermes-agent" in body and b"fenced_metadata" in body
    assert CANARY.encode() not in body
    assert TOKEN.encode() not in body


def test_fenced_metadata_carries_bounded_marks_only_when_asked(relay_env, collector, monkeypatch):
    _use_config(monkeypatch, endpoint=collector.url, include_shared_metrics_marks=True)
    _run_turn(approval=True)
    body = _wait_for(collector, lambda b: b"hermes.tool_approval" in b)

    assert b"hermes.tool_approval" in body
    assert b"approved" in body and b"tool_call" in body
    assert CANARY.encode() not in body  # the approved command text is never exported


def test_no_shared_metrics_marks_without_the_flag(relay_env, collector, monkeypatch):
    _use_config(monkeypatch, endpoint=collector.url)
    _run_turn(approval=True)
    body = _wait_for(collector, lambda b: b"hermes.turn" in b)
    assert b"hermes.turn" in body
    assert b"hermes.tool_approval" not in body


def test_marks_never_enable_shared_metrics(relay_env, collector, monkeypatch):
    from hermes_cli.observability import relay_shared_metrics

    cfg = _use_config(monkeypatch, endpoint=collector.url, include_shared_metrics_marks=True)
    _run_turn(approval=True)
    assert cfg["telemetry"]["shared_metrics"] == {"enabled": False, "send": False}
    assert not relay_shared_metrics._RUNTIMES


def test_full_traces_exports_content(relay_env, collector, monkeypatch):
    # The positive control for the zero-leak test: the same turn under full_traces carries the canary.
    _use_config(monkeypatch, endpoint=collector.url, content_mode="full_traces")
    _run_turn()
    body = _wait_for(collector, lambda b: CANARY.encode() in b)
    assert CANARY.encode() in body and b"full_traces" in body
    assert TOKEN.encode() not in body


def test_collector_down_fails_open(relay_env, monkeypatch):
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        dead_port = probe.getsockname()[1]
    _use_config(monkeypatch, endpoint=f"http://127.0.0.1:{dead_port}")
    started = time.monotonic()
    seen = _run_turn()
    assert seen["plugins_active"] is True
    assert CANARY in str(seen["llm"]) and seen["tool"][0] == {"stdout": f"tool output {CANARY}"}
    assert time.monotonic() - started < 20
    # The dead collector's final delivery failure at teardown does not wedge Relay for the process.
    from agent import relay_runtime

    assert relay_runtime.get_runtime()._plugin_configuration_state is relay_runtime._RelayPluginConfigurationState.ACTIVE


def test_plaintext_remote_endpoint_is_refused_and_relay_runs_without_it(relay_env, collector, monkeypatch, caplog):
    from agent import relay_otlp_config

    _use_config(monkeypatch, endpoint="http://otel.example.com:4318")
    with caplog.at_level("WARNING"):
        seen = _run_turn()
    assert "HTTPS" in caplog.text
    assert seen["plugins_active"] is False  # nothing configured: Relay is inert, the turn still ran
    assert CANARY in str(seen["llm"])
    assert relay_otlp_config.active_settings() is None


def test_explicit_plugins_toml_wins(relay_env, collector, monkeypatch, tmp_path):
    from agent import relay_runtime

    explicit = tmp_path / "explicit.toml"
    explicit.write_text('version = 1\n\n[[components]]\nkind = "observability"\nenabled = true\n\n'
                        '[components.config]\nversion = 4\n\n[components.config.opentelemetry]\nenabled = false\n',
                        encoding="utf-8")
    monkeypatch.setenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, str(explicit))
    _use_config(monkeypatch, endpoint=collector.url)
    _run_turn()
    time.sleep(0.5)
    assert collector.requests == []


def test_synthesized_file_is_removed_after_activation(relay_env, collector, monkeypatch, tmp_path):
    from agent import relay_otlp_config, relay_runtime

    run_dir = tmp_path / "relay-run"
    monkeypatch.setattr(relay_otlp_config, "_runtime_dir", lambda: run_dir)
    _use_config(monkeypatch, endpoint=collector.url)
    runtime = relay_runtime.get_runtime()
    assert runtime._plugins_active()
    assert relay_otlp_config.active_settings().endpoint == collector.url
    assert list(run_dir.iterdir()) == []


def test_relay_refusing_the_file_falls_back_to_plain_initialization(relay_env, collector, monkeypatch, tmp_path):
    from agent import relay_otlp_config, relay_runtime

    bad = tmp_path / "bad.toml"
    bad.write_text("version = 1\n[[components]]\nkind = \"observability\"\nenabled = true\n"
                   "[components.config]\nversion = 99\n", encoding="utf-8")
    monkeypatch.setattr(relay_otlp_config, "synthesize", lambda relay, cfg=None: relay_otlp_config.SynthesizedPlugins(
        path=bad, settings=relay_otlp_config.OtlpSettings(endpoint=collector.url)))
    runtime = relay_runtime.get_runtime()
    assert runtime._plugin_configuration_state is relay_runtime._RelayPluginConfigurationState.DISABLED
    assert relay_otlp_config.active_settings() is None
