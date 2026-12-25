"""The standard ``OTEL_EXPORTER_OTLP_HEADERS`` variable as the BYO OTel collector credential.

Portal's Secrets Plane stores the collector auth header under ``OTEL_EXPORTER_OTLP_HEADERS``
(``Name=url-encoded-value``). With ``headers_env`` empty, Relay trace synthesis and the Gateway
Health exporter use it. Relay 0.11 refuses to register an endpoint while the variable is in the
process environment, so Hermes adopts it (parse, remove from ``os.environ``, keep in memory) and
hands Relay per-header env NAMES. The decoded value never reaches a file, a log or a status line.
Real-Relay wire proof: ``tests/agent/test_relay_otlp_export.py``.
"""

from __future__ import annotations

import os
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from agent import relay_otlp_config as otlp

SECRET = "sk-canary-77d1/+="
ENCODED = "Bearer%20sk-canary-77d1%2F%2B%3D"
DECODED = f"Bearer {SECRET}"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(otlp.STANDARD_HEADERS_ENV, raising=False)
    otlp.forget_standard_headers()
    yield
    otlp.forget_standard_headers()


def _cfg(**over):
    section = {"enabled": True, "endpoint": "https://otel.example.com", "headers_env": {},
               "content_mode": "fenced_metadata", "include_shared_metrics_marks": False, "resource_attributes": {}}
    section.update(over)
    return {"telemetry": {"otlp": section, "shared_metrics": {"enabled": False, "send": False}}}


# --- parsing ---------------------------------------------------------------------------------------

def test_parses_the_otel_format_and_percent_decodes_values():
    assert otlp.parse_otlp_headers(f"Authorization={ENCODED}, DD-API-KEY=abc ,") == {
        "Authorization": DECODED, "DD-API-KEY": "abc"}


@pytest.mark.parametrize("text", [
    f"Bearer {SECRET}",                 # no Name=
    f"Authorization=Bearer%zz{SECRET}",  # malformed escape
    "Authorization=",                    # empty value
    f"Authorization=a%0A{SECRET}",       # decoded control character (header injection)
    f"Authorization={SECRET},authorization={SECRET}",  # duplicate, case-insensitively
    f"Bad Name={SECRET}",                # invalid header name
    f"Authorization=%ff{SECRET}",        # not UTF-8
])
def test_malformed_values_are_refused_without_quoting_them(text):
    with pytest.raises(otlp.OtlpConfigError) as err:
        otlp.parse_otlp_headers(text)
    assert SECRET not in str(err.value) and "Bearer" not in str(err.value)


def test_adoption_removes_the_variable_and_keeps_the_decoded_headers(monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    assert otlp.adopt_standard_headers() == {"Authorization": DECODED}
    assert otlp.STANDARD_HEADERS_ENV not in os.environ
    assert otlp.adopt_standard_headers() == {"Authorization": DECODED}  # idempotent
    assert otlp.standard_headers_present() is True
    # A republished value (a rotated secret) replaces the adopted one.
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, "DD-API-KEY=rotated")
    assert otlp.adopt_standard_headers() == {"DD-API-KEY": "rotated"}


def test_malformed_adoption_reports_a_problem_without_the_value(monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization=Bearer%zz{SECRET}")
    assert otlp.adopt_standard_headers() == {}
    assert otlp.STANDARD_HEADERS_ENV not in os.environ
    assert "malformed percent escape" in otlp.standard_headers_problem()
    assert SECRET not in otlp.standard_headers_problem()


# --- Relay synthesis (fake Relay; the real one is in test_relay_otlp_export.py) ----------------------

class _FakePlugin:
    def validate(self, config, additional_plugins_toml=None):
        return {"config_paths": [], "config": {"diagnostics": []}}

    def validate_exact(self, doc):
        return {"config": {"diagnostics": []}}

    def list_kinds(self):
        return [otlp.FENCE_PLUGIN_KIND]


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    path = tmp_path / "relay-run"
    path.mkdir()
    monkeypatch.setattr(otlp, "_runtime_dir", lambda: path)
    return path


def test_empty_headers_env_uses_the_standard_variable_by_name_only(run_dir, monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    result = otlp.synthesize(SimpleNamespace(plugin=_FakePlugin()), _cfg())
    try:
        text = result.path.read_text(encoding="utf-8")
        endpoint = tomllib.loads(text)["components"][0]["config"]["opentelemetry"]["endpoints"][0]
        assert endpoint["header_env"] == {"Authorization": "HERMES_OTLP_HEADER_0"}
        assert os.environ["HERMES_OTLP_HEADER_0"] == DECODED  # Relay sends header_env values verbatim
        assert SECRET not in text and "Bearer" not in text
        assert otlp.STANDARD_HEADERS_ENV not in os.environ  # Relay refuses to activate while it is set
        assert result.settings.headers_env == {"Authorization": "HERMES_OTLP_HEADER_0"}
    finally:
        result.discard()


def test_configured_headers_env_wins_and_the_variable_still_leaves_the_env(run_dir, monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    monkeypatch.setenv("BYO_OTEL_TOKEN", "Bearer configured")
    result = otlp.synthesize(SimpleNamespace(plugin=_FakePlugin()), _cfg(headers_env={"Authorization": "BYO_OTEL_TOKEN"}))
    try:
        assert result.settings.headers_env == {"Authorization": "BYO_OTEL_TOKEN"}
        assert otlp.STANDARD_HEADERS_ENV not in os.environ
        assert not any(name.startswith(otlp.RELAY_HEADER_ENV_PREFIX) for name in os.environ)
    finally:
        result.discard()


def test_malformed_standard_variable_refuses_the_export_with_one_warning(run_dir, monkeypatch, caplog):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization=Bearer%zz{SECRET}")
    with caplog.at_level("WARNING"):
        assert otlp.synthesize(SimpleNamespace(plugin=_FakePlugin()), _cfg()) is None
    assert "BYO OTel export disabled" in caplog.text and SECRET not in caplog.text
    assert list(run_dir.iterdir()) == []


def test_disabled_export_leaves_the_variable_alone(run_dir, monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    assert otlp.synthesize(SimpleNamespace(plugin=_FakePlugin()), _cfg(enabled=False)) is None
    assert os.environ[otlp.STANDARD_HEADERS_ENV] == f"Authorization={ENCODED}"


def test_forget_drops_the_relay_header_env(run_dir, monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    otlp.synthesize(SimpleNamespace(plugin=_FakePlugin()), _cfg()).discard()
    otlp.forget_standard_headers()
    assert "HERMES_OTLP_HEADER_0" not in os.environ and otlp.adopt_standard_headers() == {}


# --- Gateway Health ----------------------------------------------------------------------------------

def _health_cfg(endpoint="https://health.example.net/v1/traces", headers_env=None):
    return {"monitoring": {"gateway_health_export": {"enabled": True},
                           "export": {"otlp": {"enabled": True, "endpoint": endpoint, "headers_env": headers_env or {}}}}}


def test_gateway_health_exporter_kwargs_use_the_standard_headers(monkeypatch):
    from agent.monitoring.gateway_health_export import _exporter_kwargs

    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    for signal in ("metrics", "logs"):
        assert _exporter_kwargs(_health_cfg(), signal)["headers"] == {"Authorization": DECODED}
    assert otlp.STANDARD_HEADERS_ENV not in os.environ


def test_gateway_health_configured_headers_env_wins(monkeypatch):
    from agent.monitoring.gateway_health_export import _exporter_kwargs

    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    monkeypatch.setenv("OTEL_GW_KEY", "configured")
    assert _exporter_kwargs(_health_cfg(headers_env={"x-api-key": "OTEL_GW_KEY"}), "metrics")["headers"] == {"x-api-key": "configured"}


def test_gateway_health_without_any_header_sends_none(monkeypatch):
    from agent.monitoring.gateway_health_export import _exporter_kwargs

    assert _exporter_kwargs(_health_cfg(), "metrics")["headers"] is None


class _BearerCollector:
    """OTLP/HTTP sink that answers 401 unless ``Authorization: Bearer <SECRET>``."""

    def __init__(self) -> None:
        self.statuses: list[tuple[str, int]] = []
        sink = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("content-length") or 0))
                status = 200 if self.headers.get("authorization") == DECODED else 401
                sink.statuses.append((self.path, status))
                self.send_response(status)
                self.send_header("content-type", "application/x-protobuf")
                self.end_headers()

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def test_gateway_health_span_exporter_authenticates_with_the_standard_header(monkeypatch):
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from agent.monitoring.otlp_exporter import build_exporter

    collector = _BearerCollector()
    try:
        monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
        provider = TracerProvider(resource=Resource.create({"service.name": "hermes-gateway"}))
        provider.add_span_processor(SimpleSpanProcessor(build_exporter(_health_cfg(f"{collector.url}/v1/traces"))))
        with provider.get_tracer("t").start_as_current_span("gateway_health"):
            pass
        provider.shutdown()
        assert collector.statuses == [("/v1/traces", 200)]
        assert otlp.STANDARD_HEADERS_ENV not in os.environ
    finally:
        collector.close()


# --- status --------------------------------------------------------------------------------------------

def test_status_reports_presence_and_use_never_the_value(monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    cfg = {**_cfg(), **_health_cfg(headers_env={"x-api-key": "GW_KEY"})}
    status = otlp.egress_status(cfg)
    assert status["relay_traces"]["standard_headers"] == {
        "env": otlp.STANDARD_HEADERS_ENV, "present": True, "used": True, "problem": None}
    assert status["gateway_health"]["standard_headers"]["used"] is False
    lines = "\n".join(text for _, text in otlp.egress_status_lines(status))
    assert "OTEL_EXPORTER_OTLP_HEADERS: set, used (headers_env is empty)" in lines
    assert "OTEL_EXPORTER_OTLP_HEADERS: set, not used (headers_env is set)" in lines
    assert SECRET not in repr(status) + lines and "Bearer" not in repr(status) + lines


def test_status_after_adoption_still_reports_presence(monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization={ENCODED}")
    otlp.adopt_standard_headers()
    assert otlp.egress_status(_cfg())["relay_traces"]["standard_headers"]["present"] is True


def test_status_flags_a_malformed_value_as_a_warning(monkeypatch):
    monkeypatch.setenv(otlp.STANDARD_HEADERS_ENV, f"Authorization=Bearer%zz{SECRET}")
    rows = otlp.egress_status_lines(otlp.egress_status(_cfg()))
    warn = [text for level, text in rows if level == "warn" and otlp.STANDARD_HEADERS_ENV in text]
    assert warn and SECRET not in "\n".join(text for _, text in rows)


def test_status_unset(monkeypatch):
    rows = otlp.egress_status_lines(otlp.egress_status(_cfg()))
    assert ("info", "OTEL_EXPORTER_OTLP_HEADERS: unset") in rows
