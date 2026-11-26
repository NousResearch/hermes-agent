"""BYO OTel: ``telemetry.otlp`` -> a Relay 0.11 plugins document (agent/relay_otlp_config.py).

Pure-logic contracts (settings parsing, HTTPS enforcement, the document shape, the 0600 file) run
everywhere; the ``real_relay`` tests validate the synthesized document with the installed
``nemo_relay`` 0.11 validator instead of a guessed shape.
"""

from __future__ import annotations

import os
import stat
import tomllib
from types import SimpleNamespace

import pytest

from agent import relay_otlp_config as otlp


def _cfg(**over):
    section = {"enabled": True, "endpoint": "https://otel.example.com", "headers_env": {},
               "content_mode": "fenced_metadata", "include_shared_metrics_marks": False,
               "resource_attributes": {}}
    section.update(over)
    return {"telemetry": {"otlp": section, "shared_metrics": {"enabled": False, "send": False}}}


def _real_relay():
    relay = pytest.importorskip("nemo_relay")
    from importlib.metadata import version

    major, minor = (int(p) for p in version("nemo-relay").split(".")[:2])
    if (major, minor) < (0, 11):
        pytest.skip(f"nemo-relay {version('nemo-relay')} < 0.11")
    return relay


# --- settings -----------------------------------------------------------------------------------

@pytest.mark.parametrize("cfg", [None, {}, {"telemetry": None}, {"telemetry": {"otlp": None}},
                                 _cfg(enabled=False), _cfg(enabled="true"), _cfg(enabled=1)])
def test_disabled_or_absent_resolves_to_none(cfg):
    # Only a real boolean true enables egress: "true"/1 from a hand-edited YAML stay off.
    assert otlp.resolve_settings(cfg) is None


def test_enabled_resolves_settings():
    s = otlp.resolve_settings(_cfg(headers_env={"Authorization": "OTEL_TOKEN"},
                                   resource_attributes={"deployment.environment.name": "prod", "n": 3}))
    assert s.endpoint == "https://otel.example.com"
    assert s.headers_env == {"Authorization": "OTEL_TOKEN"}
    assert s.content_mode == "fenced_metadata"
    assert s.include_shared_metrics_marks is False
    assert s.resource_attributes == {"deployment.environment.name": "prod", "n": "3"}


@pytest.mark.parametrize("endpoint", ["", "   ", None])
def test_enabled_without_endpoint_is_an_error(endpoint):
    with pytest.raises(otlp.OtlpConfigError, match="endpoint"):
        otlp.resolve_settings(_cfg(endpoint=endpoint))


@pytest.mark.parametrize("mode", ["", "full", "FULL_TRACES", None, 3])
def test_unknown_content_mode_is_an_error(mode):
    with pytest.raises(otlp.OtlpConfigError, match="content_mode"):
        otlp.resolve_settings(_cfg(content_mode=mode))


@pytest.mark.parametrize("headers_env", [
    {"Authorization": "has space"}, {"Authorization": "1STARTS_WITH_DIGIT"}, {"bad header": "OK_NAME"},
    {"Authorization": ""}, {"Authorization": 5}, ["Authorization"], "OTEL_TOKEN",
])
def test_malformed_headers_env_is_an_error(headers_env):
    with pytest.raises(otlp.OtlpConfigError, match="headers_env"):
        otlp.resolve_settings(_cfg(headers_env=headers_env))


def test_fenced_mode_refuses_to_run_beside_shared_metrics_collection():
    # The fence's sanitizers are process-wide; they would starve the shared-metrics subscriber.
    cfg = _cfg()
    cfg["telemetry"]["shared_metrics"]["enabled"] = True
    with pytest.raises(otlp.OtlpConfigError, match="shared_metrics"):
        otlp.resolve_settings(cfg)
    assert cfg["telemetry"]["shared_metrics"] == {"enabled": True, "send": False}  # read, never written


def test_full_traces_runs_beside_shared_metrics_collection():
    cfg = _cfg(content_mode="full_traces")
    cfg["telemetry"]["shared_metrics"]["enabled"] = True
    assert otlp.resolve_settings(cfg).content_mode == "full_traces"


# --- endpoint transport policy -------------------------------------------------------------------

@pytest.mark.parametrize("endpoint", [
    "https://otel.example.com", "https://otel.example.com:4318/v1/traces",
    "http://localhost:4318", "http://127.0.0.1:4318/v1/traces", "http://127.8.9.1:4318", "http://[::1]:4318",
])
def test_https_or_loopback_http_is_accepted(endpoint):
    assert otlp.check_endpoint(endpoint) == endpoint


@pytest.mark.parametrize("endpoint", [
    "http://otel.example.com", "http://10.0.0.5:4318", "http://localhost.evil.com", "http://0.0.0.0:4318",
    "grpc://otel.example.com", "ftp://otel.example.com", "otel.example.com:4318", "https://", "file:///tmp/x",
])
def test_plaintext_remote_or_unknown_scheme_is_refused(endpoint):
    with pytest.raises(otlp.OtlpConfigError, match="endpoint"):
        otlp.check_endpoint(endpoint)


def test_credentials_in_the_url_are_refused():
    # The synthesized file must never hold a secret; userinfo in the URL is one.
    with pytest.raises(otlp.OtlpConfigError, match="credentials"):
        otlp.check_endpoint("https://user:s3cret@otel.example.com")


@pytest.mark.parametrize(("endpoint", "shown"), [
    ("https://otel.example.com:4318/v1/traces?tenant=abc#x", "https://otel.example.com"),
    ("http://127.0.0.1:4318", "http://127.0.0.1"),
    ("https://user:pw@otel.example.com/x", "https://otel.example.com"),
    ("http://[::1]:4318/v1/traces", "http://[::1]"),
    ("", ""),
    ("not a url", "(unparseable)"),
])
def test_sanitized_endpoint_is_scheme_and_host_only(endpoint, shown):
    assert otlp.sanitized_endpoint(endpoint) == shown


# --- the plugins document ------------------------------------------------------------------------

def _endpoint(doc):
    obs = next(c for c in doc["components"] if c["kind"] == "observability")
    return obs["config"], obs["config"]["opentelemetry"]["endpoints"][0]


def test_fenced_document_shape():
    s = otlp.resolve_settings(_cfg(headers_env={"Authorization": "OTEL_TOKEN"},
                                   resource_attributes={"deployment.environment.name": "prod"}))
    doc = otlp.build_plugins_document(s)
    assert doc["version"] == 1
    config, ep = _endpoint(doc)
    assert config["version"] == 4
    assert config["enable_full_payloads"] is False
    assert config["opentelemetry"]["enabled"] is True
    assert ep["endpoint"] == "https://otel.example.com"
    assert ep["transport"] == "http_binary"
    assert ep["mark_projection"] == "event"
    assert "llm.chunk" in ep["mark_exclude_names"]
    # Env var NAMES only; never a header value.
    assert ep["header_env"] == {"Authorization": "OTEL_TOKEN"}
    assert ep.get("headers", {}) == {}
    assert ep["service_name"] == otlp.SERVICE_NAME
    assert ep["resource_attributes"]["deployment.environment.name"] == "prod"
    assert ep["resource_attributes"]["hermes.telemetry.content_mode"] == "fenced_metadata"
    fence = next(c for c in doc["components"] if c["kind"] == otlp.FENCE_PLUGIN_KIND)
    assert fence["enabled"] is True and fence["config"] == {"allowed_marks": []}


def test_fenced_document_with_shared_metrics_marks_allowlists_only_bounded_marks():
    doc = otlp.build_plugins_document(otlp.resolve_settings(_cfg(include_shared_metrics_marks=True)))
    fence = next(c for c in doc["components"] if c["kind"] == otlp.FENCE_PLUGIN_KIND)
    assert fence["config"]["allowed_marks"] == sorted(otlp.SHARED_METRICS_MARKS)
    assert set(otlp.SHARED_METRICS_MARKS) == {"hermes.tool_approval", "hermes.skill.lifecycle", "hermes.skill.load"}


def test_full_traces_document_has_full_payloads_and_no_fence():
    doc = otlp.build_plugins_document(otlp.resolve_settings(_cfg(content_mode="full_traces")))
    config, ep = _endpoint(doc)
    assert config["enable_full_payloads"] is True
    assert ep["resource_attributes"]["hermes.telemetry.content_mode"] == "full_traces"
    assert [c["kind"] for c in doc["components"]] == ["observability"]


def test_user_resource_attributes_cannot_spoof_the_content_mode():
    s = otlp.resolve_settings(_cfg(resource_attributes={"hermes.telemetry.content_mode": "full_traces"}))
    _, ep = _endpoint(otlp.build_plugins_document(s))
    assert ep["resource_attributes"]["hermes.telemetry.content_mode"] == "fenced_metadata"


def test_toml_round_trips_through_tomllib():
    s = otlp.resolve_settings(_cfg(headers_env={"Authorization": "OTEL_TOKEN", "X-Tenant": "TENANT_ENV"},
                                   resource_attributes={"a.b": 'quote " and \\ backslash', "uni": "é✓"},
                                   include_shared_metrics_marks=True))
    doc = otlp.build_plugins_document(s)
    assert tomllib.loads(otlp.dumps_toml(doc)) == doc


def test_written_file_is_private_and_holds_names_not_values(monkeypatch, tmp_path):
    monkeypatch.setenv("OTEL_TOKEN", "Bearer super-secret-value")
    s = otlp.resolve_settings(_cfg(headers_env={"Authorization": "OTEL_TOKEN"}))
    path = otlp.write_plugins_toml(otlp.build_plugins_document(s), directory=tmp_path)
    try:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        text = path.read_text(encoding="utf-8")
        assert "OTEL_TOKEN" in text and "super-secret-value" not in text
    finally:
        path.unlink()


# --- synthesis preconditions (fake Relay) --------------------------------------------------------

class _FakePlugin:
    def __init__(self, *, config_paths=(), diagnostics=()):
        self.config_paths, self.diagnostics = list(config_paths), list(diagnostics)
        self.registered: dict = {}

    def validate(self, config, additional_plugins_toml=None):
        return {"config_paths": self.config_paths, "config": {"diagnostics": []}}

    def validate_exact(self, doc):
        return {"config": {"diagnostics": self.diagnostics}}

    def list_kinds(self):
        return list(self.registered)

    def register(self, kind, impl):
        self.registered[kind] = impl


def _fake_relay(**kw):
    return SimpleNamespace(plugin=_FakePlugin(**kw))


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    run_dir = tmp_path / "relay-run"
    run_dir.mkdir()
    monkeypatch.setattr(otlp, "_runtime_dir", lambda: run_dir)
    return run_dir


def test_synthesize_disabled_returns_none(scratch):
    assert otlp.synthesize(_fake_relay(), _cfg(enabled=False)) is None
    assert list(scratch.iterdir()) == []


def test_synthesize_writes_a_validated_file(scratch, monkeypatch):
    monkeypatch.setenv("OTEL_TOKEN", "x")
    relay = _fake_relay()
    result = otlp.synthesize(relay, _cfg(headers_env={"Authorization": "OTEL_TOKEN"}))
    assert result is not None and result.path.parent == scratch
    assert tomllib.loads(result.path.read_text())["components"][0]["kind"] == "observability"
    assert otlp.FENCE_PLUGIN_KIND in relay.plugin.registered
    result.discard()
    assert not result.path.exists()


def test_synthesize_defers_to_a_discovered_relay_file(scratch, caplog):
    relay = _fake_relay(config_paths=["/etc/nemo-relay/plugins.toml"])
    with caplog.at_level("WARNING"):
        assert otlp.synthesize(relay, _cfg()) is None
    assert "/etc/nemo-relay/plugins.toml" in caplog.text and "telemetry.otlp" in caplog.text
    assert list(scratch.iterdir()) == []


def test_synthesize_refuses_plaintext_remote_endpoint(scratch, caplog):
    with caplog.at_level("WARNING"):
        assert otlp.synthesize(_fake_relay(), _cfg(endpoint="http://otel.example.com")) is None
    assert "HTTPS" in caplog.text
    assert list(scratch.iterdir()) == []


def test_synthesize_refuses_when_a_header_env_var_is_unset(scratch, monkeypatch, caplog):
    monkeypatch.delenv("OTEL_TOKEN_UNSET", raising=False)
    with caplog.at_level("WARNING"):
        assert otlp.synthesize(_fake_relay(), _cfg(headers_env={"Authorization": "OTEL_TOKEN_UNSET"})) is None
    assert "OTEL_TOKEN_UNSET" in caplog.text


def test_synthesize_refuses_what_relay_rejects(scratch, caplog):
    relay = _fake_relay(diagnostics=[{"level": "error", "code": "x", "message": "relay said no"}])
    with caplog.at_level("WARNING"):
        assert otlp.synthesize(relay, _cfg()) is None
    assert "relay said no" in caplog.text
    assert list(scratch.iterdir()) == []


def test_synthesize_never_raises(scratch):
    class Boom:
        def __getattr__(self, name):
            raise RuntimeError("relay exploded")

    assert otlp.synthesize(SimpleNamespace(plugin=Boom()), _cfg()) is None


def test_synthesize_never_touches_shared_metrics_send(scratch):
    cfg = _cfg(include_shared_metrics_marks=True)
    otlp.synthesize(_fake_relay(), cfg)
    assert cfg["telemetry"]["shared_metrics"] == {"enabled": False, "send": False}


# --- the real Relay 0.11 validator ---------------------------------------------------------------

@pytest.mark.parametrize("mode", ["fenced_metadata", "full_traces"])
@pytest.mark.parametrize("marks", [False, True])
def test_real_relay_accepts_the_synthesized_document(mode, marks):
    relay = _real_relay()
    otlp.ensure_fence_registered(relay)
    s = otlp.resolve_settings(_cfg(content_mode=mode, include_shared_metrics_marks=marks,
                                   headers_env={"Authorization": "OTEL_TOKEN"},
                                   resource_attributes={"deployment.environment.name": "ci"}))
    doc = otlp.build_plugins_document(s)
    report = relay.plugin.validate_exact(tomllib.loads(otlp.dumps_toml(doc)))
    assert report["config"]["diagnostics"] == []


def test_real_relay_itself_refuses_plaintext_remote():
    # Defence in depth: Relay 0.11 enforces the same rule Hermes checks first.
    relay = _real_relay()
    s = otlp.resolve_settings(_cfg())
    doc = otlp.build_plugins_document(s)
    _, ep = _endpoint(doc)
    ep["endpoint"] = "http://otel.example.com/v1/traces"
    otlp.ensure_fence_registered(relay)
    errors = [d for d in relay.plugin.validate_exact(doc)["config"]["diagnostics"] if d["level"] == "error"]
    assert errors and "HTTPS" in errors[0]["message"]


def test_fence_registration_is_idempotent():
    relay = _real_relay()
    otlp.ensure_fence_registered(relay)
    otlp.ensure_fence_registered(relay)
    assert otlp.FENCE_PLUGIN_KIND in relay.plugin.list_kinds()
