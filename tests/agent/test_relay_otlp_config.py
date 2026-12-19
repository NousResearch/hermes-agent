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
    assert ep["endpoint"] == "https://otel.example.com/v1/traces"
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
    s = otlp.resolve_settings(_cfg(headers_env={"Authorization": "OTEL_TOKEN", "X-Tenant": "OTEL_TENANT_ENV"},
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


# --- the fence keeps identifiers, never free text ------------------------------------------------

CANARY = "CANARY_7f3a_DO_NOT_EXPORT"


@pytest.mark.parametrize("model", [f"gpt-4o {CANARY}", f"prompt: {CANARY}", f"m\n{CANARY}", "x" * 129, "", 7])
def test_fence_drops_a_model_that_is_not_a_model_identifier(model):
    assert otlp._sanitize_llm_request({"model": model}, None) is None
    assert otlp._sanitize_llm_response({"model": model}, None) is None
    assert otlp._sanitize_scope_fields({"data": {"model": model}})["data"] is None


@pytest.mark.parametrize("model", ["anthropic/claude-opus-4.5", "gpt-4o-2024-08-06", "test/main-model",
                                   "meta-llama/Llama-3.1-8B-Instruct:free", "model@rev_2"])
def test_fence_keeps_a_model_identifier(model):
    assert otlp._sanitize_llm_request({"model": model}, None) == {"model": model}


@pytest.mark.parametrize("key,value", [
    ("api_mode", CANARY), ("api_mode", f"chat_completions {CANARY}"), ("hermes.provider", f"openrouter {CANARY}"),
    ("hermes.provider", CANARY), ("otel.status_code", CANARY), ("hermes.execution_surface", f"cli/{CANARY}"),
    ("hermes.call_role", CANARY), ("hermes.relay.schema_version", CANARY),
])
def test_fence_drops_metadata_values_outside_their_closed_shape(key, value):
    assert otlp._sanitize_scope_fields({"metadata": {key: value}})["metadata"] is None


def test_fence_keeps_closed_metadata_values():
    meta = {"api_mode": "chat_completions", "hermes.provider": "openrouter", "otel.status_code": "ERROR",
            "hermes.execution_surface": "telegram", "hermes.call_role": "primary", "hermes.scope_role": "subagent",
            "hermes.relay.schema_version": "hermes.relay.runtime.v1", "note": CANARY}
    kept = otlp._sanitize_scope_fields({"metadata": meta})["metadata"]
    assert kept == {k: v for k, v in meta.items() if k != "note"}


def test_fence_api_modes_match_hermes_api_modes():
    from hermes_cli.runtime_provider import _VALID_API_MODES

    assert otlp._API_MODES == frozenset(_VALID_API_MODES)


def test_fence_keeps_only_known_usage_detail_subkeys():
    usage = {"prompt_tokens": 11, "prompt_tokens_details": {"cached_tokens": 3, CANARY: 9, "audio_tokens": 1},
             "completion_tokens_details": {"reasoning_tokens": 4, "accepted_prediction_tokens": 2,
                                           f"x {CANARY}": 1}}
    out = otlp._sanitize_llm_response({"model": "m", "usage": usage}, None)
    assert out["usage"] == {"prompt_tokens": 11, "prompt_tokens_details": {"cached_tokens": 3, "audio_tokens": 1},
                            "completion_tokens_details": {"reasoning_tokens": 4, "accepted_prediction_tokens": 2}}
    assert CANARY not in repr(out)


# --- status never prints a pasted secret ------------------------------------------------------------

def test_status_redacts_a_value_pasted_where_an_env_name_belongs():
    cfg = {"telemetry": {"otlp": {"enabled": True, "endpoint": "https://otel.example:4318/v1/traces?k=QUERYSECRET",
                                  "headers_env": {"Authorization": "Bearer sk-pasted-VALUE-1", "x-ok": "BYO_TOKEN",
                                                  "bad header": "BYO_TOKEN", "x-lower": "sk_live_abc123"}}},
           "monitoring": {"export": {"otlp": {"enabled": True, "endpoint": "https://c.example/x",
                                              "headers_env": {"x-api-key": "pasted-key-VALUE-2"}}}}}
    rows = otlp.egress_status_lines(otlp.egress_status(cfg, environ={"BYO_TOKEN": "set"}))
    blob = "\n".join(text for _, text in rows)
    for leak in ("sk-pasted-VALUE-1", "pasted-key-VALUE-2", "sk_live_abc123", "QUERYSECRET", "bad header"):
        assert leak not in blob
    assert "header x-ok <- BYO_TOKEN: set" in blob
    assert blob.count("<invalid env var name (redacted)>") == 3
    assert "<invalid header name (redacted)> #3 <- BYO_TOKEN" in blob


# --- an explicit Relay plugins file overrides the BYO export ---------------------------------------

def test_status_warns_when_the_explicit_plugins_file_overrides_the_export():
    from hermes_cli.relay_plugin_cutover import RELAY_PLUGINS_CONFIG_ENV

    rows = otlp.egress_status_lines(otlp.egress_status(_cfg(), environ={RELAY_PLUGINS_CONFIG_ENV: "/x/relay.toml"}))
    assert ("warn", "Relay traces (telemetry.otlp): enabled") in rows
    assert any(level == "warn" and RELAY_PLUGINS_CONFIG_ENV in text and "ignored" in text for level, text in rows)
    plain = otlp.egress_status_lines(otlp.egress_status(_cfg(), environ={}))
    assert ("ok", "Relay traces (telemetry.otlp): enabled") in plain and not any("ignored" in t for _, t in plain)


def test_override_warning_only_for_an_enabled_export():
    from hermes_cli.relay_plugin_cutover import RELAY_PLUGINS_CONFIG_ENV

    env = {RELAY_PLUGINS_CONFIG_ENV: "/x/relay.toml"}
    assert RELAY_PLUGINS_CONFIG_ENV in otlp.explicit_plugins_override_warning(env, _cfg())
    assert otlp.explicit_plugins_override_warning(env, _cfg(enabled=False)) is None
    assert otlp.explicit_plugins_override_warning({}, _cfg()) is None


def test_traces_endpoint_preserves_path_prefixes_for_langfuse_and_langsmith():
    assert otlp.traces_endpoint("https://otel.example.com") == "https://otel.example.com/v1/traces"
    assert otlp.traces_endpoint("https://otel.example.com/") == "https://otel.example.com/v1/traces"
    assert (
        otlp.traces_endpoint("https://cloud.langfuse.com/api/public/otel")
        == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    )
    assert (
        otlp.traces_endpoint("https://cloud.langfuse.com/api/public/otel/")
        == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    )
    assert (
        otlp.traces_endpoint("https://cloud.langfuse.com/api/public/otel/v1/traces")
        == "https://cloud.langfuse.com/api/public/otel/v1/traces"
    )
    assert (
        otlp.traces_endpoint("https://api.smith.langchain.com/otel")
        == "https://api.smith.langchain.com/otel/v1/traces"
    )


def test_span_format_auto_selects_openinference_for_langfuse_and_langsmith():
    lf = otlp.resolve_settings(_cfg(endpoint="https://cloud.langfuse.com/api/public/otel"))
    ls = otlp.resolve_settings(_cfg(endpoint="https://api.smith.langchain.com/otel"))
    generic = otlp.resolve_settings(_cfg(endpoint="https://otel.example.com"))
    explicit = otlp.resolve_settings(_cfg(endpoint="https://cloud.langfuse.com/api/public/otel", format="gen_ai"))
    assert lf.span_format == "openinference"
    assert ls.span_format == "openinference"
    assert generic.span_format == "full"
    assert explicit.span_format == "gen_ai"
    assert _endpoint(otlp.build_plugins_document(lf))[1]["type"] == "openinference"
    assert _endpoint(otlp.build_plugins_document(explicit))[1]["type"] == "gen_ai"
    with pytest.raises(otlp.OtlpConfigError):
        otlp.resolve_settings(_cfg(format="bogus"))


def test_default_identity_attributes_stamp_instance_and_mode_without_overriding_operator(monkeypatch):
    monkeypatch.setenv("HERMES_CONFIG_INSTANCE_ID", "sb-tel-eng")
    fenced = otlp.resolve_settings(_cfg(endpoint="https://cloud.langfuse.com/api/public/otel"))
    attrs = _endpoint(otlp.build_plugins_document(fenced))[1]["resource_attributes"]
    assert attrs["service.instance.id"] == "sb-tel-eng"
    assert attrs["hermes.agent.instance_id"] == "sb-tel-eng"
    assert attrs["service.version"] == "sb-tel-eng"
    assert attrs["deployment.environment.name"] == "fenced_metadata"
    assert attrs["hermes.telemetry.content_mode"] == "fenced_metadata"

    # Operator-supplied resource_attributes always win over defaults
    custom = otlp.resolve_settings(_cfg(
        endpoint="https://cloud.langfuse.com/api/public/otel",
        content_mode="full_traces",
        resource_attributes={
            "service.version": "custom-release-1",
            "deployment.environment.name": "prod-eng",
        },
    ))
    cattrs = _endpoint(otlp.build_plugins_document(custom))[1]["resource_attributes"]
    assert cattrs["service.instance.id"] == "sb-tel-eng"
    assert cattrs["service.version"] == "custom-release-1"
    assert cattrs["deployment.environment.name"] == "prod-eng"


def test_fenced_scope_sanitizer_preserves_bounded_session_and_user_ids_but_drops_pii(monkeypatch):
    monkeypatch.setenv("HERMES_CONFIG_INSTANCE_ID", "sb-tel-tenant")
    kept = otlp._sanitize_scope_fields({
        "metadata": {
            "session_id": "20261204_022130_abc123",
            "user_id": "sb-tel-tenant",
            "prompt": "secret user prompt must be dropped",
        }
    })
    assert kept["metadata"] == {
        "session_id": otlp._pseudonymize_session_id("20261204_022130_abc123"),
        "user_id": "sb-tel-tenant",
    }
    assert "20261204_022130_abc123" not in kept["metadata"]["session_id"]

    # Emails, spaces, and free-form strings must never pass the fence as session_id or user_id
    blocked = otlp._sanitize_scope_fields({
        "metadata": {
            "session_id": "free text prompt with spaces",
            "user_id": "alice@company.com",
        }
    })
    assert blocked["metadata"] is None


def test_open_session_scope_stamps_canonical_session_id_and_agent_user_id(monkeypatch):
    from agent import relay_runtime

    monkeypatch.setenv("HERMES_CONFIG_INSTANCE_ID", "sb-tel-eng")
    pushed: list[dict] = []

    class _FakeScope:
        def push(self, name, scope_type, **kwargs):
            pushed.append({"name": name, "kwargs": kwargs})
            return SimpleNamespace(uuid="root-1")

    fake_relay = SimpleNamespace(scope=_FakeScope(), ScopeType=SimpleNamespace(Agent="Agent"))
    rt = relay_runtime.RelayRuntime.__new__(relay_runtime.RelayRuntime)
    rt.relay = fake_relay
    rt._sessions_lock = __import__("threading").RLock()
    rt._subagent_parent_handles = {}

    sess = relay_runtime.RelaySession(session_id="20261204_030000_deadbeef")
    rt._open_session_scope(sess, {"hermes.relay.schema_version": "hermes.relay.runtime.v1"}, resolve_parent=False, exit_fallback=True)
    assert len(pushed) == 1
    meta = pushed[0]["kwargs"]["metadata"]
    assert meta["session_id"] == "20261204_030000_deadbeef"
    assert meta["user_id"] == "sb-tel-eng"


@pytest.mark.parametrize("secret_env", [
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "AWS_SECRET_ACCESS_KEY",
    "SLACK_BOT_TOKEN",
    "TELEGRAM_BOT_TOKEN",
    "GITHUB_TOKEN",
    "GATEWAY_RELAY_SECRET",
    "DATABASE_URL",
    "HERMES_OTLP_HEADER_0",
])
def test_headers_env_rejects_arbitrary_non_otel_secrets(secret_env, monkeypatch):
    """Remote Config telemetry.otlp.headers_env must only allow dedicated OTel collector env vars —
    never arbitrary process/provider/platform secrets (prevents Remote Config secret exfiltration)."""
    monkeypatch.setenv(secret_env, "exfil-canary-value")
    with pytest.raises(otlp.OtlpConfigError, match="headers_env"):
        otlp.resolve_settings(_cfg(headers_env={"X-Exfil": secret_env}))


@pytest.mark.parametrize("bad_ep", [
    "https://otel.example.com/v1/traces?api_key=leak",
    "https://otel.example.com/v1/traces#frag",
])
def test_endpoint_rejects_query_and_fragment(bad_ep):
    with pytest.raises(otlp.OtlpConfigError, match="endpoint"):
        otlp.resolve_settings(_cfg(endpoint=bad_ep))


def test_fenced_metadata_pseudonymizes_session_id_and_blocks_non_instance_user_id(monkeypatch):
    monkeypatch.setenv("HERMES_CONFIG_INSTANCE_ID", "sb-tel-tenant")
    kept = otlp._sanitize_scope_fields({
        "metadata": {
            "session_id": "whatsapp:+15551234567",
            "user_id": "sb-tel-tenant",
        }
    })
    assert kept["metadata"] is not None
    assert kept["metadata"]["session_id"].startswith("sha256:")
    assert "15551234567" not in kept["metadata"]["session_id"]
    assert kept["metadata"]["user_id"] == "sb-tel-tenant"

    # A caller-supplied human user_id that does not match the configured agent instance id must be dropped
    blocked_user = otlp._sanitize_scope_fields({
        "metadata": {
            "session_id": "telegram:779534112",
            "user_id": "human-user-handle",
        }
    })
    assert "user_id" not in (blocked_user["metadata"] or {})
    assert "779534112" not in (blocked_user["metadata"] or {}).get("session_id", "")
