"""``resolve_runtime_provider(config=...)``: one explicit configuration snapshot for every rung.

The snapshot is the caller's expanded configuration. Resolver-owned reads (requested provider,
disabled guard, alias expansion, shortcut rungs, named custom providers, the local bypass, the
Bedrock/Azure/OpenRouter/Vertex rungs, auth's provider selection and key pointers, the pool's
policy and the final api_mode overlay) use it instead of the live ``config.yaml``, an empty
mapping included. Native credential stores keep their own reads, and omitting the argument keeps
the live loaders.
"""

import importlib
import traceback
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent.client_lifecycle import ClientLifecycleMixin
from hermes_cli import runtime_provider as rp


def _owned_elsewhere(stack) -> bool:
    """A read made inside the models.dev catalog, which reads its own config outside the snapshot."""
    return any(frame.filename.replace("\\", "/").endswith("/agent/models_dev.py") for frame in stack)


@pytest.fixture
def ambient(monkeypatch):
    """Contradictory live config behind every ambient loader (each resolver-owned read recorded), a
    synthetic credential pool, and a routed profile's secret scope."""
    from agent import secret_scope
    from hermes_cli import config as config_mod

    # Imported lazily on the auto-selection path; it reads its allowlist from config at import time.
    importlib.import_module("approval.gate")
    reads = []
    live = {
        "model": {"provider": "custom", "base_url": "https://ambient.invalid/v1", "api_key": "ambient-config-key",
                  "api_mode": "anthropic_messages", "default": "ambient-model"},
        "providers": {"openrouter": {"enabled": False}},
        "local_runtime": {"enabled": False},
        "bedrock": {"region": "us-west-2"},
    }

    def recorder(name):
        def load(*args, **kwargs):
            if not _owned_elsewhere(traceback.extract_stack()):
                reads.append(name)
            return deepcopy(live)
        return load

    monkeypatch.setattr(config_mod, "load_config", recorder("load_config"))
    monkeypatch.setattr(config_mod, "load_config_readonly", recorder("load_config_readonly"))
    monkeypatch.setattr(config_mod, "read_raw_config", recorder("read_raw_config"))
    # The auth store is not config: keep that credential seam synthetic.
    monkeypatch.setattr(rp, "load_pool", lambda name: SimpleNamespace(has_credentials=lambda: False))
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)
    token = secret_scope.set_secret_scope({"FB_KEY": "scoped-entry-key"})
    try:
        yield SimpleNamespace(reads=reads, live=live)
    finally:
        secret_scope.reset_secret_scope(token)


@contextmanager
def _secrets(values):
    """The routed profile's secret scope holding exactly *values* (secret stores stay live)."""
    from agent import secret_scope
    token = secret_scope.set_secret_scope(values)
    try:
        yield
    finally:
        secret_scope.reset_secret_scope(token)


def _resolve_manual_entry(config, index=0):
    from hermes_cli.fallback_config import get_fallback_chain, resolve_entry_api_key
    entry = get_fallback_chain(config)[index]
    return rp.resolve_runtime_provider(
        requested=entry["provider"], target_model=entry["model"], explicit_base_url=entry.get("base_url"),
        explicit_api_key=resolve_entry_api_key(entry, strict=True), config=config,
    )


@pytest.mark.parametrize("enabled", [False, True])
def test_disabled_guard_reads_the_snapshot(enabled, ambient):
    config = {"providers": {"openrouter": {"enabled": enabled}}}
    if enabled:
        result = rp.resolve_runtime_provider(requested="openrouter", explicit_api_key="entry-key", config=config)
        assert result["provider"] == "openrouter"
    else:
        with pytest.raises(ValueError, match="disabled"):
            rp.resolve_runtime_provider(requested="openrouter", explicit_api_key="entry-key", config=config)
    assert ambient.reads == []


def test_omitted_snapshot_keeps_live_loading_and_left_core_recovery(monkeypatch, ambient):
    import hermes_cli.left_core_migration as left_core
    recovered = []
    monkeypatch.setattr(left_core, "recover_for_provider", recovered.append)

    with pytest.raises(ValueError, match="disabled"):
        rp.resolve_runtime_provider(requested="openrouter", explicit_api_key="entry-key")
    assert recovered == ["openrouter"]
    assert ambient.reads

    recovered.clear()
    ambient.reads.clear()
    # The left-core recovery reads the profile's auth store, YAML and .env itself; an explicit
    # snapshot skips it like a frozen worker does.
    assert rp.resolve_runtime_provider(requested="openrouter", explicit_api_key="entry-key", config={})["provider"] == "openrouter"
    assert recovered == []
    assert ambient.reads == []


def test_explicit_snapshot_cannot_authorize_env_adoption_on_corruption(tmp_path, monkeypatch):
    from hermes_cli.auth import AuthError, resolve_provider
    from hermes_cli.config import load_config
    from hermes_cli.config_read_errors import get_active_config_parse_failure

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "snapshot-openrouter-key")
    (home / "config.yaml").write_text("model:\n  provider: [unterminated\n", encoding="utf-8")
    load_config()
    assert get_active_config_parse_failure() is not None

    with pytest.raises(AuthError) as error:
        rp.resolve_runtime_provider(requested="auto", target_model="snapshot-model", config={})
    assert error.value.code == "corrupt_config"
    assert rp._FROZEN_RUNTIME_CONFIG.get() is None

    # An explicit provider choice still works; an empty config is not that choice.
    result = rp.resolve_runtime_provider(requested="openrouter", config={})
    assert result["provider"] == "openrouter"
    assert result["api_key"] == "snapshot-openrouter-key"
    with pytest.raises(AuthError, match="corrupt"):
        resolve_provider("auto")


@pytest.mark.parametrize("last_good", [False, True])
def test_frozen_session_from_corrupt_config_refuses_env_adoption(last_good, tmp_path, monkeypatch, capsys):
    from gateway.session_policy import build_policy
    from hermes_cli.auth import AuthError
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.config_read_errors import get_active_config_parse_failure

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "session-openrouter-key")
    path = home / "config.yaml"
    valid = "agent:\n  max_turns: 7\n"
    if last_good:
        path.write_text(valid, encoding="utf-8")
        assert load_user_config_effective()["agent"]["max_turns"] == 7
    path.write_text("model:\n  provider: [unterminated\n", encoding="utf-8")
    # The gateway's real loader serves defaults/last-good, which session creation serializes.
    recovered = load_user_config_effective()
    assert recovered == ({"agent": {"max_turns": 7}} if last_good else {})
    # Terminal policy has its own strict read guard; exercise the inference snapshot independently.
    policy = build_policy({"source": "gui", "cwd": str(tmp_path), "model": "session-model"}, recovered,
                          profile_terminal=False)
    assert get_active_config_parse_failure() is not None
    assert "formatting error" in capsys.readouterr().err

    with rp.frozen_runtime_config(policy.config()):
        with pytest.raises(AuthError) as error:
            rp.resolve_runtime_provider(target_model=policy.model)
        assert error.value.code == "corrupt_config"
    assert rp._FROZEN_RUNTIME_CONFIG.get() is None
    load_user_config_effective()
    assert capsys.readouterr().err == ""  # one warning per broken file, unchanged

    # Repairing the file clears the refusal; a valid auto snapshot keeps native env selection.
    path.write_text(valid, encoding="utf-8")
    assert get_active_config_parse_failure() is None
    with rp.frozen_runtime_config(policy.config()):
        result = rp.resolve_runtime_provider(target_model=policy.model)
    assert result["provider"] == "openrouter"
    assert result["api_key"] == "session-openrouter-key"
    assert rp._FROZEN_RUNTIME_CONFIG.get() is None


def test_valid_frozen_session_keeps_its_route_after_live_config_corruption(tmp_path, monkeypatch):
    from gateway.session_policy import build_policy
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.config_read_errors import get_active_config_parse_failure

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("LOCAL_LLM_KEY", "session-local-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "must-not-select-this-route")
    path = home / "config.yaml"
    path.write_text("model:\n  provider: custom\n  base_url: http://localhost:1234/v1\n"
                    "  key_env: LOCAL_LLM_KEY\n  default: local-model\n", encoding="utf-8")
    policy = build_policy({"source": "gui", "cwd": str(tmp_path)}, load_user_config_effective())
    path.write_text("model:\n  provider: [unterminated\n", encoding="utf-8")
    load_user_config_effective()
    assert get_active_config_parse_failure() is not None

    with rp.frozen_runtime_config(policy.config()):
        result = rp.resolve_runtime_provider()
    assert (result["provider"], result["base_url"], result["api_key"]) == (
        "custom", "http://localhost:1234/v1", "session-local-key")
    assert rp._FROZEN_RUNTIME_CONFIG.get() is None


def test_requested_provider_comes_from_the_snapshot_without_mutating_it(ambient):
    config = {"model": {"default": {"model": "some-model", "provider": "openrouter"}}}
    before = deepcopy(config)
    result = rp.resolve_runtime_provider(explicit_api_key="entry-key", config=config)
    assert result["provider"] == "openrouter"
    assert result["requested_provider"] == "openrouter"
    assert config == before
    assert ambient.reads == []


def test_alias_expansion_honours_a_snapshot_providers_entry(ambient):
    config = {"providers": {"openai": {"base_url": "https://proxy.invalid/v1", "api_key": "proxy-entry-key"}}}
    result = rp.resolve_runtime_provider(requested="openai", target_model="gpt-x", config=config)
    assert result["provider"] == "custom"
    assert result["base_url"] == "https://proxy.invalid/v1"
    assert result["api_key"] == "proxy-entry-key"
    assert ambient.reads == []


def test_manual_snapshot_same_url_keeps_named_identity_protocol_headers(ambient):
    config = {
        "providers": {
            "alpha": {"base_url": "https://proxy.invalid/v1", "api_key": "provider-alpha-key",
                      "api_mode": "chat_completions", "extra_headers": {"X-Route": "alpha"}, "default_model": "old-alpha"},
            "beta": {"base_url": "https://proxy.invalid/v1", "api_key": "provider-beta-key",
                     "api_mode": "anthropic_messages", "extra_headers": {"X-Route": "beta"}, "default_model": "old-beta"},
        },
        "fallback_providers": [
            {"provider": "custom:alpha", "model": "target-alpha", "key_env": "FB_KEY"},
            {"provider": "custom:beta", "model": "target-beta", "api_key": "inline-entry-key"},
        ],
    }
    before = deepcopy(config)
    alpha, beta = _resolve_manual_entry(config), _resolve_manual_entry(config, 1)
    for result, name, mode, key in [
        (alpha, "alpha", "chat_completions", "scoped-entry-key"),
        (beta, "beta", "anthropic_messages", "inline-entry-key"),
    ]:
        assert result["requested_provider"] == "custom:" + name
        assert result["api_mode"] == mode
        assert result["api_key"] == key
        assert result["model"] == "target-" + name
        assert result["extra_headers"] == {"X-Route": name}
    assert config == before
    assert ambient.reads == []


def test_snapshot_named_custom_selects_its_real_pool_when_live_config_changed(tmp_path, monkeypatch):
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("providers:\n  live-only:\n    api: https://live.invalid/v1\n")
    write_credential_pool("snapshot-endpoint", [{
        "id": "snapshot-manual", "source": "manual", "auth_type": "api_key",
        "access_token": "synthetic-snapshot-pool-key", "base_url": "https://snapshot.invalid/v1", "label": "manual",
    }])
    config = {"providers": {"snapshot-endpoint": {
        "api": "https://snapshot.invalid/v1", "transport": "anthropic_messages", "extra_headers": {"X-Route": "snapshot"},
    }}}

    result = rp.resolve_runtime_provider(requested="custom:snapshot-endpoint", target_model="selected-model", config=config)

    assert result["provider"] == "custom"
    assert result["requested_provider"] == "custom:snapshot-endpoint"
    assert result["api_key"] == "synthetic-snapshot-pool-key"
    assert result["source"] == "pool:snapshot-endpoint"
    assert result["base_url"] == "https://snapshot.invalid/v1"
    assert result["api_mode"] == "anthropic_messages"
    assert result["model"] == "selected-model"
    assert result["extra_headers"] == {"X-Route": "snapshot"}

    # A same-named entry at another origin must not acquire this pool row.
    config["providers"]["snapshot-endpoint"]["api"] = "https://different.invalid/v1"
    moved = rp.resolve_runtime_provider(requested="custom:snapshot-endpoint", target_model="selected-model", config=config)
    assert (moved["base_url"], moved["api_key"]) == ("https://different.invalid/v1", "no-key-required")


def test_snapshot_bare_custom_selects_pool_owned_by_snapshot_endpoint(tmp_path, monkeypatch):
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "model:\n  provider: custom\n  base_url: https://live.invalid/v1\n"
        "providers:\n  live-only:\n    api: https://live.invalid/v1\n"
    )
    write_credential_pool("snapshot-endpoint", [{
        "id": "snapshot-manual", "source": "manual", "auth_type": "api_key",
        "access_token": "synthetic-snapshot-pool-key", "base_url": "https://snapshot.invalid/v1", "label": "manual",
    }])
    config = {
        "model": {"provider": "custom", "base_url": "https://snapshot.invalid/v1", "api_mode": "chat_completions"},
        "providers": {"snapshot-endpoint": {"api": "https://snapshot.invalid/v1"}},
    }

    result = rp.resolve_runtime_provider(requested="custom", target_model="selected-model", config=config)

    assert result["provider"] == "custom"
    assert result["api_key"] == "synthetic-snapshot-pool-key"
    assert result["source"] == "pool:snapshot-endpoint"
    assert result["base_url"] == "https://snapshot.invalid/v1"


def test_manual_snapshot_azure_target_beats_default(ambient):
    config = {
        "model": {"provider": "azure-foundry", "base_url": "https://snapshot.services.ai.azure.com",
                  "api_mode": "chat_completions", "default": "gpt-4o"},
        "fallback_providers": [{"provider": "azure-foundry", "model": "gpt-5.3-codex", "key_env": "FB_KEY"}],
    }
    result = _resolve_manual_entry(config)
    assert result["api_mode"] == "codex_responses"
    assert result["base_url"] == config["model"]["base_url"]
    assert result["api_key"] == "scoped-entry-key"
    assert ambient.reads == []


def test_snapshot_openrouter_terminal_uses_mirror_and_protocol(ambient):
    config = {"model": {"provider": "openrouter", "base_url": "https://mirror.invalid/v1", "api_mode": "codex_responses"}}
    result = rp.resolve_runtime_provider(requested="openrouter", explicit_api_key="entry-key", config=config)
    assert result["base_url"] == "https://mirror.invalid/v1"
    assert result["api_mode"] == "codex_responses"
    assert result["api_key"] == "entry-key"
    assert ambient.reads == []


@pytest.mark.parametrize("pooled", [False, True])
def test_empty_snapshot_is_authoritative_through_pool_and_terminal(pooled, monkeypatch, ambient):
    if pooled:
        entry = SimpleNamespace(id="row", runtime_api_key="synthetic-pool-key", base_url="https://openrouter.ai/api/v1",
                                source="manual")
        monkeypatch.setattr(rp, "load_pool", lambda name: SimpleNamespace(
            provider="openrouter", has_credentials=lambda: True, select=lambda model=None, **kwargs: entry))
    result = rp.resolve_runtime_provider(requested="openrouter", config={})
    assert result["api_mode"] == "chat_completions"
    assert result["base_url"] == "https://openrouter.ai/api/v1"
    assert result["api_key"] == ("synthetic-pool-key" if pooled else "")
    assert ambient.reads == []


@pytest.mark.parametrize("config, expected_url", [
    ({}, "https://api.actual.inc/v1"),
    ({"model": {"provider": "actual", "base_url": "https://snapshot.invalid/v1"}}, "https://snapshot.invalid/v1"),
])
def test_snapshot_owns_actual_endpoint(config, expected_url, ambient):
    ambient.live["model"] = {"provider": "actual", "base_url": "https://live.invalid/v1"}
    with _secrets({"ACTUAL_API_KEY": "synthetic-actual-key"}):
        result = rp.resolve_runtime_provider(requested="actual", config=config)
        assert result["provider"] == "actual"
        assert result["base_url"] == expected_url
        assert ambient.reads == []

        control = rp.resolve_runtime_provider(requested="actual")
        assert control["base_url"] == "https://live.invalid/v1"
        assert "read_raw_config" in ambient.reads


@pytest.mark.parametrize("config, allowed", [({}, True), ({"nous": {"guest": True}}, True), ({"nous": {"guest": False}}, False)])
def test_snapshot_owns_nous_guest_selection(config, allowed, monkeypatch, ambient):
    from agent import bedrock_adapter
    from hermes_cli import anon_auth, auth

    ambient.live["model"] = {}
    ambient.live["nous"] = {"guest": not allowed}
    guest = {"auth_method": "anonymous", anon_auth.WELCOME_CLAIM_FLAG: True}
    monkeypatch.setattr(auth, "_load_auth_store", lambda *args, **kwargs: {"providers": {"nous": guest}})
    monkeypatch.setattr(bedrock_adapter, "has_aws_credentials", lambda **kwargs: False)
    # Keep credential minting offline; the real provider ladder and guest policy decide selection.
    monkeypatch.setattr(rp, "resolve_nous_runtime_credentials", lambda **kwargs: {
        "api_key": "synthetic-guest-key", "base_url": "https://welcome-api.nousresearch.com/v1"})

    def resolve(expect_guest, **kwargs):
        if expect_guest:
            assert rp.resolve_runtime_provider(**kwargs)["provider"] == "nous"
        else:
            with pytest.raises(auth.AuthError) as error:
                rp.resolve_runtime_provider(**kwargs)
            assert error.value.code == "no_provider_configured"

    with _secrets({}):
        resolve(allowed, config=config)
        assert ambient.reads == []
        resolve(not allowed)
        assert "load_config_readonly" in ambient.reads


@pytest.mark.parametrize("fallback", [False, True])
def test_existing_trial_session_honours_live_guest_opt_out(fallback, tmp_path, monkeypatch):
    from agent import bedrock_adapter
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime
    from hermes_cli import anon_auth, auth
    from hermes_cli.config_effective import load_user_config_effective

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    path = home / "config.yaml"
    path.write_text("model:\n  provider: auto\n  default: nous/welcome\nnous:\n  guest: true\n", encoding="utf-8")
    policy = build_policy({"source": "gui", "cwd": str(tmp_path), "follow_profile_config": True},
                          load_user_config_effective(), profile_terminal=False)
    authority = SimpleNamespace(profile_id=str(home), persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=home)))
    guest = {"auth_method": "anonymous", anon_auth.WELCOME_CLAIM_FLAG: True}
    monkeypatch.setattr(auth, "_load_auth_store", lambda *args, **kwargs: {"providers": {"nous": guest}})
    monkeypatch.setattr(bedrock_adapter, "has_aws_credentials", lambda **kwargs: False)
    credentials = []

    def resolve_credentials(**kwargs):
        credentials.append(kwargs)
        return {"api_key": "synthetic-guest-key", "base_url": "https://welcome-api.nousresearch.com/v1"}

    monkeypatch.setattr(rp, "resolve_nous_runtime_credentials", resolve_credentials)
    frozen, model = policy.effective(authority)
    assert policy.follows_profile
    assert (model, frozen["model"]["provider"]) == ("nous/welcome", "auto")
    assert route_runtime(policy, frozen, model, None, fallback=fallback)[0]["provider"] == "nous"
    assert len(credentials) == 1

    path.write_text("model:\n  provider: auto\n  default: nous/welcome\nnous:\n  guest: false\n", encoding="utf-8")
    opted_out, current_model = policy.effective(authority)
    assert (current_model, opted_out["model"]) == (model, frozen["model"])
    assert opted_out["nous"]["guest"] is True  # Nous policy is outside the followed model sections.
    with pytest.raises(auth.AuthError) as error:
        route_runtime(policy, opted_out, current_model, None, fallback=fallback)
    assert error.value.code == "no_provider_configured"
    assert len(credentials) == 1  # Refused before resolving or minting a guest inference credential.


@pytest.mark.parametrize("credential_path", ["explicit", "oauth", "pool"])
@pytest.mark.parametrize("config, live_wire, expected_mode", [
    ({}, "native", "chat_completions"),
    ({"nous": {"anthropic_wire": "chat"}}, "native", "chat_completions"),
    ({"nous": {"anthropic_wire": "native"}}, "chat", "anthropic_messages"),
])
def test_snapshot_owns_nous_anthropic_wire(config, live_wire, expected_mode, credential_path, monkeypatch, ambient):
    ambient.live["model"] = {}
    ambient.live["nous"] = {"anthropic_wire": live_wire}
    portal_url = "https://inference-api.nousresearch.com/v1"
    monkeypatch.setattr(rp.auth_mod, "get_provider_auth_state", lambda provider: {})
    monkeypatch.setattr(rp, "resolve_nous_runtime_credentials", lambda **kwargs: {
        "api_key": "synthetic-oauth-key", "base_url": portal_url, "source": "portal"})
    kwargs = {}
    expected_source, expected_key = "portal", "synthetic-oauth-key"
    if credential_path == "explicit":
        kwargs["explicit_api_key"] = "synthetic-explicit-key"
        expected_source, expected_key = "explicit", "synthetic-explicit-key"
    elif credential_path == "pool":
        entry = SimpleNamespace(runtime_api_key="synthetic-pool-key", base_url=portal_url, source="manual")
        monkeypatch.setattr(rp, "_agent_key_is_usable", lambda *args: True)
        monkeypatch.setattr(rp, "load_pool", lambda provider: SimpleNamespace(
            provider="nous", has_credentials=lambda: True, select=lambda **kwargs: entry))
        expected_source, expected_key = "manual", "synthetic-pool-key"
    before = deepcopy(config)

    result = rp.resolve_runtime_provider(
        requested="nous", target_model="anthropic/claude-opus-5", config=config, **kwargs)

    assert result["provider"] == "nous"
    assert result["api_mode"] == expected_mode
    assert result["source"] == expected_source
    assert result["api_key"] == expected_key
    assert result["base_url"] == portal_url
    assert config == before
    assert ambient.reads == []

    # Leaving the snapshot scope restores the live wire on the same credential path.
    control = rp.resolve_runtime_provider(requested="nous", target_model="anthropic/claude-opus-5", **kwargs)
    assert control["api_mode"] == ("anthropic_messages" if live_wire == "native" else "chat_completions")
    assert control["source"] == expected_source
    assert "load_config_readonly" in ambient.reads


def test_snapshot_bedrock_section_and_target(monkeypatch, ambient):
    from agent import bedrock_adapter
    monkeypatch.setattr(bedrock_adapter, "resolve_aws_auth_env_var", lambda *args, **kwargs: "aws-sdk-default-chain")
    config = {"model": {"default": "amazon.nova-pro-v1:0"}, "bedrock": {
        "region": "eu-north-1", "guardrail": {"guardrail_identifier": "synthetic-guardrail", "guardrail_version": "1"}}}
    result = rp.resolve_runtime_provider(requested="bedrock", target_model="global.anthropic.claude-sonnet-4-6", config=config)
    assert result["region"] == "eu-north-1"
    assert result["api_mode"] == "anthropic_messages"
    assert result["guardrail_config"] == {"guardrailIdentifier": "synthetic-guardrail", "guardrailVersion": "1"}
    assert ambient.reads == []


@pytest.mark.parametrize("model, mode, url, key", [
    ("openai.gpt-5.6-terra", "codex_responses", "https://bedrock-mantle.eu-north-1.api.aws/openai/v1", "served-key"),
    ("global.openai.gpt-5.6-terra", "bedrock_converse", "https://bedrock-runtime.eu-north-1.amazonaws.com", "aws-sdk"),
])
def test_snapshot_bedrock_preserves_profile_transport_and_bearer(model, mode, url, key, tmp_path, monkeypatch):
    from agent.runtime_scope import bind_profile_scope

    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "launch-key")
    (tmp_path / ".env").write_text("AWS_BEARER_TOKEN_BEDROCK=served-key\n", encoding="utf-8")
    (tmp_path / "config.yaml").write_text("bedrock:\n  region: us-west-2\n", encoding="utf-8")
    with bind_profile_scope(tmp_path):
        route = rp.resolve_runtime_provider(requested="bedrock", target_model=model,
                                            config={"bedrock": {"region": "eu-north-1"}})
    assert (route["api_mode"], route["base_url"], route["api_key"]) == (mode, url, key)


def test_snapshot_local_bypass_preserves_host_gated_noauth(monkeypatch, ambient):
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-key-must-not-leak")
    config = {"model": {"provider": "auto", "default": "local-model", "base_url": "http://127.0.0.1:1234/v1"}}
    result = rp.resolve_runtime_provider(requested="auto", config=config)
    assert result["base_url"] == config["model"]["base_url"]
    assert result["api_key"] == "no-key-required"
    assert ambient.reads == []


def test_snapshot_llamacpp_enabled_diagnostic(monkeypatch, ambient):
    from hermes_cli.local_runtime import endpoint
    monkeypatch.setattr(endpoint, "resolve_llamacpp_endpoint", lambda **kwargs: None)
    with pytest.raises(ValueError, match="isn't running"):
        rp.resolve_runtime_provider(requested="llamacpp", config={"local_runtime": {"enabled": True}})
    assert ambient.reads == []


def test_snapshot_opencode_custom_default_model(ambient):
    config = {"model": {"default": "grok-4.5"}, "providers": {
        "relay": {"base_url": "https://opencode.ai/zen/go/v1", "api_key": "relay-key"}}}
    result = rp.resolve_runtime_provider(requested="custom:relay", config=config)
    assert result["api_mode"] == "codex_responses"
    assert ambient.reads == []


def test_snapshot_openai_runtime_overlay_for_named_custom(ambient):
    config = {"model": {"openai_runtime": "codex_app_server"}, "providers": {
        "relay": {"base_url": "https://relay.invalid/v1", "api_key": "relay-key"}}}
    result = rp.resolve_runtime_provider(requested="custom:relay", target_model="gpt-x", config=config)
    assert result["api_mode"] == "codex_app_server"
    assert ambient.reads == []


def test_manual_snapshot_absent_key_preserves_native_noauth(monkeypatch, ambient):
    monkeypatch.setattr(rp, "resolve_api_key_provider_credentials", lambda provider: {
        "api_key": "lmstudio-noauth", "base_url": "http://localhost:1234/v1", "source": "default"})
    config = {"fallback_providers": [{"provider": "lmstudio", "model": "local-model"}]}
    result = _resolve_manual_entry(config)
    assert result["provider"] == "lmstudio"
    assert result["api_key"] == "lmstudio-noauth"
    assert ambient.reads == []


def test_snapshot_owns_auth_auto_selection(ambient):
    # Live YAML pins deepseek; the snapshot pins nothing, so auto selection must follow the
    # snapshot to the OpenRouter key in the profile's secret store.
    ambient.live["model"] = {"provider": "deepseek", "default": "live-model"}
    with _secrets({"OPENROUTER_API_KEY": "sk-or-scoped-key", "DEEPSEEK_API_KEY": "scoped-deepseek-key"}):
        result = rp.resolve_runtime_provider(config={"model": {"default": "snapshot-model"}})
    assert result["provider"] == "openrouter"
    assert result["api_key"] == "sk-or-scoped-key"
    assert ambient.reads == []


def test_snapshot_owns_the_model_key_env_pointer(ambient):
    ambient.live["model"] = {"provider": "deepseek", "key_env": "LIVE_POINTER"}
    config = {"model": {"provider": "deepseek", "key_env": "SNAPSHOT_POINTER"}}
    with _secrets({"SNAPSHOT_POINTER": "snapshot-pointer-key", "LIVE_POINTER": "live-pointer-key"}):
        result = rp.resolve_runtime_provider(requested="deepseek", config=config)
    assert result["provider"] == "deepseek"
    assert result["api_key"] == "snapshot-pointer-key"
    assert ambient.reads == []


@pytest.fixture
def vertex_credentials(monkeypatch):
    """Synthetic loaded credentials behind the adapter's cache seam (no google-auth, no network)."""
    from agent import vertex_adapter
    creds = SimpleNamespace(token="vertex-token", expired=False, expiry=None)
    monkeypatch.setattr(vertex_adapter, "_ensure_google_auth", lambda: True)
    monkeypatch.setattr(vertex_adapter, "_cached_credentials", lambda *args: (creds, "embedded-project"))
    return creds


def test_following_chat_uses_live_vertex_destination_after_profile_switch(tmp_path, monkeypatch, vertex_credentials):
    from gateway.session_policy import build_policy
    from gateway.session_worker_construct import route_runtime

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    policy = build_policy({"source": "gui", "cwd": str(tmp_path), "follow_profile_config": True},
                          {"model": {"provider": "openrouter", "default": "previous"}}, profile_terminal=False)
    authority = SimpleNamespace(profile_id=str(tmp_path),
                                persistence=SimpleNamespace(scope=SimpleNamespace(profile_dir=tmp_path)))
    (tmp_path / "config.yaml").write_text(
        "model:\n  provider: vertex\n  default: google/gemini-2.5-flash\n"
        "vertex:\n  project_id: current-project\n  region: europe-west4\n", encoding="utf-8")
    frozen, model = policy.effective(authority)
    assert model == "google/gemini-2.5-flash"
    with _secrets({}):
        runtime, _ = route_runtime(policy, frozen, model, None)
    assert runtime["base_url"] == ("https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/current-project"
                                   "/locations/europe-west4/endpoints/openapi")


def test_empty_vertex_snapshot_ignores_live_and_session_destinations(ambient, vertex_credentials):
    ambient.live["vertex"] = {"project_id": "live-project", "region": "us-central1"}
    with rp.frozen_runtime_config({"vertex": {"project_id": "old-project", "region": "europe-west4"}}):
        result = rp.resolve_runtime_provider(requested="vertex", config={})
    assert result["base_url"] == ("https://aiplatform.googleapis.com/v1beta1/projects/embedded-project"
                                  "/locations/global/endpoints/openapi")
    assert ambient.reads == []


@pytest.mark.parametrize("deferred", [False, True])
def test_snapshot_owns_vertex_project_and_region(deferred, ambient, vertex_credentials):
    ambient.live["vertex"] = {"project_id": "live-project", "region": "us-central1"}
    config = {"vertex": {"project_id": "snapshot-project", "region": "europe-west4"}}
    if deferred:
        with rp.deferred_token_mint():
            result = rp.resolve_runtime_provider(requested="vertex", config=config)
    else:
        result = rp.resolve_runtime_provider(requested="vertex", config=config)
    assert result["base_url"] == ("https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/snapshot-project"
                                  "/locations/europe-west4/endpoints/openapi")
    assert ambient.reads == []
    if deferred:
        # The credential is not snapshotted: a token rotated after resolution is the one minted.
        vertex_credentials.token = "rotated-vertex-token"
        assert result["api_key"]() == "rotated-vertex-token"
    else:
        assert result["api_key"] == "vertex-token"


class _BoundVertexSession(ClientLifecycleMixin):
    """A session bound to a resolved route; the shared-client rebuild is the recorded I/O seam."""

    def __init__(self, route):
        self.provider, self.api_mode = route["provider"], route["api_mode"]
        self.api_key, self.base_url = route["api_key"], route["base_url"]
        self._client_kwargs = {"api_key": self.api_key, "base_url": self.base_url}
        self.rebuilt = []

    def _replace_primary_openai_client(self, *, reason):
        self.rebuilt.append(dict(self._client_kwargs))
        return True


@pytest.mark.parametrize("region, mint_fails", [("europe-west4", False), ("global", False), ("europe-west4", True)])
def test_vertex_401_refresh_keeps_the_resolved_endpoint(region, mint_fails, monkeypatch, ambient, vertex_credentials):
    from agent import vertex_adapter
    ambient.live["vertex"] = {"project_id": "live-project", "region": "us-central1"}
    config = {"vertex": {"project_id": "snapshot-project", "region": region}}
    session = _BoundVertexSession(rp.resolve_runtime_provider(requested="vertex", config=config))
    frozen = session.base_url
    # The 401 arrives outside the resolver's scope, where live YAML names another project/region.
    if mint_fails:
        monkeypatch.setattr(vertex_adapter, "_cached_credentials", lambda *args: None)
        assert session._try_refresh_vertex_client_credentials() is False
        assert (session.api_key, session.base_url, session.rebuilt) == ("vertex-token", frozen, [])
    else:
        vertex_credentials.token = "rotated-vertex-token"
        assert session._try_refresh_vertex_client_credentials() is True
        assert (session.api_key, session.base_url) == ("rotated-vertex-token", frozen)
        assert session.rebuilt == [{"api_key": "rotated-vertex-token", "base_url": frozen}]


@pytest.mark.parametrize("snapshot_url", ["", "https://snapshot.invalid/backend-api/codex"])
def test_codex_singleton_uses_snapshot_endpoint(snapshot_url, ambient, monkeypatch):
    from hermes_cli import auth

    live_url = "https://live.invalid/backend-api/codex"
    ambient.live["model"] = {"provider": "openai-codex", "base_url": live_url}
    config = {"model": {"provider": "openai-codex", "base_url": snapshot_url}} if snapshot_url else {}
    monkeypatch.setattr(auth, "_read_codex_tokens", lambda **kw: {"tokens": {"access_token": "synthetic-singleton"}})
    monkeypatch.setattr(auth, "_codex_access_token_is_expiring", lambda *args: False)
    result = rp.resolve_runtime_provider(requested="openai-codex", config=config)
    assert result["source"] == "hermes-auth-store"
    assert result["base_url"] == (snapshot_url or rp.DEFAULT_CODEX_BASE_URL)
    assert ambient.reads == []
    assert rp.resolve_runtime_provider(requested="openai-codex")["base_url"] == live_url


@pytest.mark.parametrize("url", [
    "https://relay.invalid/v1beta1/projects/p/locations/global/endpoints/openapi",
    "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/us-east1/endpoints/openapi",
    "https://aiplatform.googleapis.com/v1beta1/publishers/google",
    "http://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/endpoints/openapi",
])
def test_vertex_refresh_requires_a_resolved_oauth_endpoint(url, monkeypatch):
    from agent import vertex_adapter

    calls = []
    monkeypatch.setattr(vertex_adapter, "get_vertex_credentials", lambda: (calls.append(True) or "fresh", "p"))
    session = _BoundVertexSession({"provider": "vertex", "api_mode": "chat_completions",
                                   "base_url": url, "api_key": "original"})
    assert session._try_refresh_vertex_client_credentials() is False
    assert (calls, session.rebuilt, session.api_key, session.base_url) == ([], [], "original", url)


def test_empty_snapshot_owns_the_real_pool_strategy(tmp_path, monkeypatch):
    import hermes_cli.left_core_migration as left_core
    from hermes_cli.auth import write_credential_pool

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(left_core, "recover_for_provider", lambda provider: None)
    (home / "config.yaml").write_text("credential_pool_strategies:\n  openrouter: round_robin\n")
    write_credential_pool("openrouter", [
        {"id": row, "source": "manual", "auth_type": "api_key", "access_token": f"sk-or-{row}",
         "base_url": "https://openrouter.ai/api/v1", "label": row, "priority": index}
        for index, row in enumerate(("first", "second"))])

    def picks(**kwargs):
        return [rp.resolve_runtime_provider(requested="openrouter", **kwargs)["api_key"] for _ in range(2)]

    assert picks(config={}) == ["sk-or-first", "sk-or-first"]  # the snapshot names no strategy: fill_first
    assert picks() == ["sk-or-first", "sk-or-second"]  # control: the live policy does rotate


def test_scoped_config_owns_explicit_provider_selection(ambient):
    from hermes_cli import auth
    ambient.live["model"] = {"provider": "deepseek"}
    assert auth.is_provider_explicitly_configured("deepseek")  # control: live YAML selects it
    ambient.reads.clear()
    with rp.frozen_runtime_config({"model": {"provider": "openrouter"}}):
        assert not auth.is_provider_explicitly_configured("deepseek")
        assert auth.is_provider_explicitly_configured("openrouter")
    assert ambient.reads == []


def test_azure_auth_status_cannot_borrow_launch_key_when_dotenv_read_fails(monkeypatch, ambient):
    from hermes_cli import auth, config

    def unreadable(name):
        raise OSError("profile secret file unavailable")

    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "other-profile-key")
    monkeypatch.setattr(config, "get_env_value_prefer_dotenv", unreadable)
    with rp.frozen_runtime_config({"model": {"provider": "azure-foundry", "auth_mode": "api_key"}}):
        assert auth.get_auth_status("azure-foundry")["logged_in"] is False
        with _secrets({"AZURE_FOUNDRY_API_KEY": "own-profile-key"}):
            assert auth.get_auth_status("azure-foundry")["logged_in"] is True


@pytest.mark.parametrize("snapshot_mode", ["entra_id", "api_key"])
def test_scoped_config_owns_azure_foundry_auth_mode_in_auto_selection(snapshot_mode, monkeypatch, ambient):
    # auth.json's active provider is Azure Foundry and no AZURE_FOUNDRY_API_KEY exists, so only Entra
    # ID makes it logged in; the live YAML names the opposite auth mode from the snapshot.
    from agent import azure_identity_adapter
    from hermes_cli import auth
    monkeypatch.setattr(auth, "_load_auth_store", lambda *args, **kwargs: {"active_provider": "azure-foundry"})
    monkeypatch.setattr(azure_identity_adapter, "has_azure_identity_installed", lambda: True)
    ambient.live["model"] = {"auth_mode": "api_key" if snapshot_mode == "entra_id" else "entra_id"}
    with rp.frozen_runtime_config({"model": {"auth_mode": snapshot_mode}}):
        assert auth.get_auth_status("azure-foundry")["auth_mode"] == snapshot_mode
        try:
            picked = auth.resolve_provider("auto")
        except auth.AuthError:
            picked = None
    assert (picked == "azure-foundry") is (snapshot_mode == "entra_id")
    assert ambient.reads == []
