"""BYO OTel end to end: ``telemetry.otlp`` -> real NeMo Relay 0.11 -> a local OTLP/HTTP collector.

Drives a real Hermes Relay turn (session + turn scopes, a managed LLM call, a managed tool call, an
approval hook) through the synthesized plugins file and inspects every byte the collector receives.
OTLP/HTTP protobuf carries strings as raw UTF-8, so a canary absent from the captured bodies was
not exported in any attribute, event or resource.
"""

from __future__ import annotations

import os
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
    def __init__(self, require_authorization: str | None = None) -> None:
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        self.statuses: list[int] = []
        collector = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                authorized = require_authorization is None or self.headers.get("authorization") == require_authorization
                if authorized:
                    collector.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, body))
                collector.statuses.append(200 if authorized else 401)
                self.send_response(200 if authorized else 401)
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
    monkeypatch.delenv(relay_otlp_config.STANDARD_HEADERS_ENV, raising=False)
    relay_otlp_config.forget_standard_headers()
    relay_runtime._reset_for_tests()
    yield home
    relay_runtime._reset_for_tests()
    relay_otlp_config.set_active(None)
    relay_otlp_config.forget_standard_headers()


def _use_config(monkeypatch, **otlp):
    from agent import relay_otlp_config

    section = {"enabled": True, "headers_env": {"Authorization": "BYO_OTEL_TOKEN"},
               "content_mode": "fenced_metadata", "include_shared_metrics_marks": False,
               "resource_attributes": {"deployment.environment.name": "ci"}, **otlp}
    cfg = {"telemetry": {"otlp": section, "shared_metrics": {"enabled": False, "send": False}}}
    monkeypatch.setattr(relay_otlp_config, "_load_effective_config", lambda: cfg)
    return cfg


def _chat_response(request, *, model=MODEL, usage_extra=None):
    assert CANARY in str(request["messages"])  # the provider still gets the real prompt
    return {"id": "r", "object": "chat.completion", "created": 0, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": f"answer {CANARY}"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16, **(usage_extra or {})}}


def _run_turn(*, approval: bool = False, model: str = MODEL, llm_metadata=None, usage_extra=None) -> dict:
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
            {"model": model, "messages": [{"role": "user", "content": f"secret prompt {CANARY}"}]},
            lambda request: _chat_response(request, model=model, usage_extra=usage_extra),
            name="openai.chat_completions", model_name=model, session_id=SESSION_ID,
            metadata={"api_mode": "chat_completions", "api_request_id": f"req-{CANARY}", **(llm_metadata or {})},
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
                        tool_name="terminal", command=f"rm -rf {CANARY}",
                        pattern_key="recursive delete", description="recursive delete",
                        surface="gateway", choice="once")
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
    assert b"hermes-gateway" in body and b"relay_lifecycle" in body and b"fenced_metadata" in body
    assert MODEL.encode() in body and b"nemo_relay.model_name" in body
    assert b"prompt_tokens" in body and b"completion_tokens" in body
    assert CANARY.encode() not in body
    assert TOKEN.encode() not in body


def test_fenced_metadata_emits_approval_and_delegation_spans_by_default(relay_env, collector, monkeypatch):
    from hermes_cli.lifecycle import invoke_hook

    _use_config(monkeypatch, endpoint=collector.url)
    _run_turn(approval=True)
    body = _wait_for(collector, lambda b: b"hermes.tool_approval" in b)

    assert b"hermes.tool_approval" in body
    assert b"hermes.approval.outcome" in body and b"approved" in body
    assert b"hermes.approval.choice" in body and b"once" in body
    assert b"hermes.approval.decided_by" in body and b"human" in body
    assert b"hermes.approval.type" in body and b"dangerous_command" in body
    assert b"recursive delete" in body
    assert b"tool_call" in body
    assert CANARY.encode() not in body  # approved command text & canary are never exported


def test_fenced_metadata_rejects_unlisted_pattern_key_and_emits_subagent_span(relay_env, collector, monkeypatch):
    from agent import relay_runtime
    from hermes_cli.lifecycle import invoke_hook

    _use_config(monkeypatch, endpoint=collector.url)
    coordinator = relay_runtime.SESSION_COORDINATOR
    profile_key = relay_runtime.current_profile_key()
    lease = coordinator.acquire_conversation(profile_key=profile_key, session_id=SESSION_ID, platform="cli")
    turn = coordinator.begin_turn(lease, turn_id="turn-2", task_id="task-2")
    try:
        invoke_hook(
            "post_approval_response",
            session_id=SESSION_ID,
            tool_call_id="call-smart",
            tool_name="terminal",
            command=f"rm -rf /tmp/{CANARY}",
            pattern_key=f"malicious {CANARY}",
            description=f"free text {CANARY}",
            choice="smart_approve",
            decided_by="aux_llm",
            surface="smart",
        )
        invoke_hook(
            "subagent_stop",
            parent_session_id=SESSION_ID,
            child_session_id=f"child-{CANARY}",
            child_role="scout",
            child_status="completed",
            child_summary=f"secret summary {CANARY}",
            tool_call_history=[{"tool": "read_file"}, {"tool": "terminal"}],
            duration_ms=1420,
        )
    finally:
        coordinator.end_turn(turn, outcome="success")
        coordinator.finalize_conversation(profile_key=profile_key, session_id=SESSION_ID)
    relay_runtime._reset_for_tests()

    body = _wait_for(collector, lambda b: b"hermes.subagent" in b)
    assert b"hermes.tool_approval" in body
    assert b"smart_approve" in body and b"aux_llm" in body
    assert b"hermes.subagent" in body
    assert b"hermes.delegation.role" in body and b"scout" in body
    assert b"hermes.delegation.status" in body and b"completed" in body
    assert b"sha256:" in body
    assert CANARY.encode() not in body  # neither forged pattern_key, description, child_session_id, nor summary leaks!


def test_fenced_metadata_carries_bounded_marks_only_when_asked(relay_env, collector, monkeypatch):
    _use_config(monkeypatch, endpoint=collector.url, include_shared_metrics_marks=True)
    _run_turn(approval=True)
    body = _wait_for(collector, lambda b: b"hermes.tool_approval" in b)

    assert b"hermes.tool_approval" in body
    assert b"approved" in body and b"tool_call" in body
    assert CANARY.encode() not in body  # the approved command text is never exported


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


def test_explicit_plugins_toml_wins(relay_env, collector, monkeypatch, tmp_path, caplog):
    from agent import relay_otlp_config, relay_runtime

    explicit = tmp_path / "explicit.toml"
    explicit.write_text('version = 1\n\n[[components]]\nkind = "observability"\nenabled = true\n\n'
                        '[components.config]\nversion = 4\n\n[components.config.opentelemetry]\nenabled = false\n',
                        encoding="utf-8")
    monkeypatch.setenv(relay_runtime.RELAY_PLUGINS_CONFIG_ENV, str(explicit))
    _use_config(monkeypatch, endpoint=collector.url)
    caplog.set_level("WARNING", logger="agent.relay_runtime")
    _run_turn()  # its teardown flushes Relay's subscribers: an export would have been delivered by now
    assert collector.requests == []
    # Never silent: the operator is told the explicit file wins, and the BYO export is not active.
    assert any(relay_runtime.RELAY_PLUGINS_CONFIG_ENV in r.getMessage() and "telemetry.otlp is ignored" in r.getMessage()
               for r in caplog.records)
    assert relay_otlp_config.active_settings() is None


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


# --- the standard OTEL_EXPORTER_OTLP_HEADERS variable (Portal's Secrets Plane) ----------------------

STANDARD_TOKEN = "tok-9e1b/portal+secret"
STANDARD_VALUE = "Authorization=Bearer%20tok-9e1b%2Fportal%2Bsecret"


@pytest.fixture
def bearer_collector():
    c = _Collector(require_authorization=f"Bearer {STANDARD_TOKEN}")
    yield c
    c.close()


def _child_sees(names):
    """What a terminal child, a background child and an inherit_credentials child would see."""
    import json
    import subprocess
    import sys

    from tools.environments import local

    code = f"import json,os; print(json.dumps({{k: os.environ.get(k) for k in {list(names)!r}}}))"
    seen = []
    for env in (local._sanitize_subprocess_env(dict(os.environ)), local._make_run_env(dict(os.environ)),
                local.hermes_subprocess_env(inherit_credentials=True)):
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, timeout=30)
        seen.append(json.loads(out.stdout))
    return seen


def test_relay_refuses_activation_while_the_standard_variable_is_set(relay_env, bearer_collector, monkeypatch):
    # The Relay 0.11 contract that makes adoption necessary, probed on the real binding.
    import asyncio

    from agent import relay_otlp_config

    relay = _relay()
    relay_otlp_config.ensure_fence_registered(relay)
    settings = relay_otlp_config.OtlpSettings(endpoint=bearer_collector.url, headers_env={"Authorization": "BYO_OTEL_TOKEN"})
    path = relay_otlp_config.write_plugins_toml(relay_otlp_config.build_plugins_document(settings),
                                                directory=relay_env / "probe")
    monkeypatch.setenv(relay_otlp_config.STANDARD_HEADERS_ENV, STANDARD_VALUE)
    pending = relay.plugin.initialize({}, additional_plugins_toml=path)
    with pytest.raises(ValueError, match="OTEL_EXPORTER_OTLP_HEADERS is not supported"):
        asyncio.run(pending) if asyncio.iscoroutine(pending) else pending


def test_standard_variable_authenticates_relay_traces_and_never_reaches_a_child(
        relay_env, bearer_collector, monkeypatch, tmp_path):
    from agent import relay_otlp_config

    monkeypatch.setenv(relay_otlp_config.STANDARD_HEADERS_ENV, STANDARD_VALUE)
    written: list[str] = []
    real_write = relay_otlp_config.write_plugins_toml

    def capture(document, **kw):
        path = real_write(document, **kw)
        written.append(path.read_text(encoding="utf-8"))
        return path

    monkeypatch.setattr(relay_otlp_config, "write_plugins_toml", capture)
    _use_config(monkeypatch, endpoint=bearer_collector.url, headers_env={})
    from agent import relay_runtime

    assert relay_runtime.get_runtime()._plugins_active() is True
    assert relay_otlp_config.active_settings().headers_env == {"Authorization": "HERMES_OTLP_HEADER_0"}
    # While the plane is live: neither the standard variable nor Relay's copy reaches any child.
    for seen in _child_sees([relay_otlp_config.STANDARD_HEADERS_ENV, "HERMES_OTLP_HEADER_0"]):
        assert seen == {relay_otlp_config.STANDARD_HEADERS_ENV: None, "HERMES_OTLP_HEADER_0": None}
    seen = _run_turn()
    body = _wait_for(bearer_collector, lambda b: b"hermes.turn" in b)

    assert seen["plugins_active"] is True
    assert bearer_collector.statuses and set(bearer_collector.statuses) == {200}  # every export authenticated
    assert b"hermes.turn" in body and CANARY.encode() not in body
    assert STANDARD_TOKEN.encode() not in body
    assert written and all(STANDARD_TOKEN not in text and "Bearer" not in text for text in written)
    assert '"HERMES_OTLP_HEADER_0"' in written[0]
    assert relay_otlp_config.STANDARD_HEADERS_ENV not in os.environ


def test_without_the_credential_the_collector_refuses_every_export(relay_env, bearer_collector, monkeypatch):
    # Negative control for the test above: same collector, no header anywhere -> 401 only.
    _use_config(monkeypatch, endpoint=bearer_collector.url, headers_env={})
    _run_turn()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not bearer_collector.statuses:
        time.sleep(0.05)
    assert bearer_collector.statuses and set(bearer_collector.statuses) == {401}
    assert bearer_collector.requests == []


def test_configured_headers_env_wins_over_the_standard_variable(relay_env, collector, monkeypatch):
    from agent import relay_otlp_config

    monkeypatch.setenv(relay_otlp_config.STANDARD_HEADERS_ENV, STANDARD_VALUE)
    _use_config(monkeypatch, endpoint=collector.url)  # headers_env: Authorization <- BYO_OTEL_TOKEN
    seen = _run_turn()
    _wait_for(collector, lambda b: b"hermes.turn" in b)
    assert seen["plugins_active"] is True  # activated although the standard variable was set
    assert collector.requests and all(h.get("authorization") == TOKEN for _, h, _ in collector.requests)
    assert relay_otlp_config.STANDARD_HEADERS_ENV not in os.environ


@pytest.mark.parametrize("stuffed", ["model", "api_mode", "usage_detail_subkey"])
def test_fence_drops_a_canary_stuffed_in_an_allowlisted_field(relay_env, collector, monkeypatch, stuffed):
    _use_config(monkeypatch, endpoint=collector.url)
    kwargs = {"model": {"model": f"test/main-model {CANARY}"},
              "api_mode": {"llm_metadata": {"api_mode": CANARY}},
              "usage_detail_subkey": {"usage_extra": {"prompt_tokens_details": {CANARY: 3, "cached_tokens": 2}}}}[stuffed]
    _run_turn(**kwargs)
    body = _wait_for(collector, lambda b: b"hermes.turn" in b)
    assert b"hermes.turn" in body
    assert CANARY.encode() not in body


def test_relay_teardown_withdraws_the_published_header_env_and_a_restart_republishes_it(
        relay_env, bearer_collector, monkeypatch):
    from agent import relay_otlp_config, relay_runtime

    monkeypatch.setenv(relay_otlp_config.STANDARD_HEADERS_ENV, STANDARD_VALUE)
    _use_config(monkeypatch, endpoint=bearer_collector.url, headers_env={})
    assert relay_runtime.get_runtime()._plugins_active() is True
    assert os.environ.get("HERMES_OTLP_HEADER_0") == f"Bearer {STANDARD_TOKEN}"  # live: Relay reads it
    _run_turn()  # ends with Relay teardown
    assert not [k for k in os.environ if k.startswith(relay_otlp_config.RELAY_HEADER_ENV_PREFIX)]
    assert relay_otlp_config.STANDARD_HEADERS_ENV not in os.environ
    # Adopted in memory only: the next Relay activation in this process still authenticates.
    statuses_before = len(bearer_collector.statuses)
    seen = _run_turn()
    assert seen["plugins_active"] is True
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and len(bearer_collector.statuses) == statuses_before:
        time.sleep(0.05)
    assert set(bearer_collector.statuses[statuses_before:]) == {200}
    assert not [k for k in os.environ if k.startswith(relay_otlp_config.RELAY_HEADER_ENV_PREFIX)]


def test_fenced_metadata_pseudonymizes_raw_session_id_on_the_wire(relay_env, collector, monkeypatch):
    """A session_id carrying a sensitive identifier (e.g. chat/phone id) must never appear raw
    in OTLP bytes exported in fenced_metadata mode (both full and openinference span formats)."""
    from agent import relay_runtime

    _use_config(monkeypatch, endpoint=f"{collector.url}/api/public/otel")
    sensitive_sid = f"sess-{CANARY}"
    coordinator = relay_runtime.SESSION_COORDINATOR
    pk = relay_runtime.current_profile_key()
    lease = coordinator.acquire_conversation(profile_key=pk, session_id=sensitive_sid, platform="cli")
    turn = coordinator.begin_turn(lease, turn_id="t-sec", task_id="tk-sec")
    try:
        pass
    finally:
        coordinator.end_turn(turn, outcome="success")
        coordinator.finalize_conversation(profile_key=pk, session_id=sensitive_sid)
    relay_runtime._reset_for_tests()
    body = _wait_for(collector, lambda b: b"hermes.turn" in b)
    assert b"hermes.turn" in body
    assert CANARY.encode() not in body
    assert b"sha256:" in body
