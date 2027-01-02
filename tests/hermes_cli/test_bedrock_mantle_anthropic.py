"""Bedrock Mantle Claude routing, switch, and profile-scoped credential-boundary regressions."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli import runtime_provider as rp

MANTLE_BASE = "https://bedrock-mantle.ap-northeast-1.api.aws/anthropic"
MANTLE_MODELS_BASE = "https://bedrock-mantle.ap-northeast-1.api.aws/v1"


@pytest.fixture(autouse=True)
def isolated_credentials(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-test-key")
    monkeypatch.setenv("ANTHROPIC_TOKEN", "native-test-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "native-test-key")
    monkeypatch.delenv("BEDROCK_MANTLE_WORKSPACE_ID", raising=False)
    monkeypatch.setattr("hermes_cli.config.load_config", dict)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    monkeypatch.setattr("hermes_cli.config.get_custom_provider_extra_headers", lambda *a: {})
    monkeypatch.setattr(
        "agent.anthropic_credentials.read_claude_code_credentials",
        lambda: pytest.fail("native credentials accessed"),
    )
    monkeypatch.setattr(rp, "load_pool", lambda *a, **k: pytest.fail("native pool accessed"))
    monkeypatch.setattr(rp, "resolve_provider", lambda *a, **k: "anthropic")
    monkeypatch.setattr(
        rp,
        "_get_model_config",
        lambda: {
            "provider": "anthropic",
            "base_url": MANTLE_BASE,
            "api_mode": "anthropic_messages",
            "default": "anthropic.claude-opus-4-8",
        },
    )


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_runtime_mantle_credential_boundary(monkeypatch, explicit, missing):
    if missing:
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK")
    kwargs = {"explicit_base_url": MANTLE_BASE, "explicit_api_key": "native-test-token"} if explicit else {}
    if missing:
        with pytest.raises(rp.AuthError, match="AWS_BEARER_TOKEN_BEDROCK"):
            rp.resolve_runtime_provider(requested="anthropic", **kwargs)
    else:
        resolved = rp.resolve_runtime_provider(requested="anthropic", **kwargs)
        assert (resolved["provider"], resolved["api_mode"], resolved["base_url"], resolved["api_key"]) == (
            "anthropic",
            "anthropic_messages",
            MANTLE_BASE,
            "bedrock-test-key",
        )
        assert not resolved.get("credential_pool")
        assert resolved.get("explicit_credential") is False


def test_mantle_client_ignores_native_key():
    from agent.anthropic_adapter import build_anthropic_client

    with patch("agent.anthropic_adapter._anthropic_sdk") as sdk:
        build_anthropic_client("native-test-token", MANTLE_BASE)
        kwargs = sdk.Anthropic.call_args.kwargs
        assert kwargs["auth_token"] == "bedrock-test-key"
        assert "api_key" not in kwargs


def test_init_and_switch_force_mantle_resolver_over_supplied_and_retained_keys(monkeypatch):
    """Both _init_anthropic_client and _build_switched_client enforce the Mantle credential boundary."""
    from agent.agent_init import _init_anthropic_client
    from agent.agent_runtime_helpers import _build_switched_client

    with patch("agent.anthropic_adapter._anthropic_sdk") as sdk:
        # 1. Init path: supplied native Anthropic key must not stick on agent.api_key or reach SDK.
        agent = SimpleNamespace(
            provider="anthropic",
            requested_provider="anthropic",
            model="anthropic.claude-opus-5",
            quiet_mode=True,
            api_key="",
        )
        _init_anthropic_client(agent, "sk-ant-api03-supplied-native", MANTLE_BASE, None)
        assert agent.api_key == "bedrock-test-key"
        assert agent._anthropic_api_key == "bedrock-test-key"
        assert agent._is_anthropic_oauth is False
        assert sdk.Anthropic.call_args.kwargs["auth_token"] == "bedrock-test-key"

        # 2. Switch path (native Anthropic -> Mantle): neither supplied nor retained native key may win.
        switched = SimpleNamespace(
            provider="anthropic",
            model="anthropic.claude-sonnet-5",
            api_key="sk-ant-oat01-retained-native-oauth",
            _anthropic_api_key="sk-ant-oat01-retained-native-oauth",
            _anthropic_base_url="https://api.anthropic.com",
            base_url="https://api.anthropic.com",
        )
        _build_switched_client(
            switched, "anthropic", "sk-ant-api03-supplied-native", MANTLE_BASE, "anthropic_messages", "anthropic"
        )
        assert switched.api_key == "bedrock-test-key"
        assert switched._anthropic_api_key == "bedrock-test-key"
        assert switched._anthropic_base_url == MANTLE_BASE
        assert switched._is_anthropic_oauth is False
        assert sdk.Anthropic.call_args.kwargs["auth_token"] == "bedrock-test-key"

        # 3. Reverse switch path (Mantle -> native Anthropic): retained Bedrock bearer must never leak to Anthropic.
        monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
        _build_switched_client(
            switched, "anthropic", None, "https://api.anthropic.com", "anthropic_messages", "anthropic"
        )
        assert switched.api_key == "native-test-token"
        assert switched._anthropic_api_key == "native-test-token"
        assert switched._anthropic_base_url == "https://api.anthropic.com"


@pytest.mark.parametrize("missing", [False, True])
def test_mantle_token_resolution(monkeypatch, missing):
    from agent.anthropic_credentials import resolve_anthropic_token

    if missing:
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK")
    assert resolve_anthropic_token(MANTLE_BASE) == (None if missing else "bedrock-test-key")


def test_profile_scoped_mantle_credentials_do_not_leak_across_homes(tmp_path, monkeypatch):
    """Under multiplexing, Mantle Claude resolves each profile's own AWS_BEARER_TOKEN_BEDROCK."""
    from agent import secret_scope
    from agent.anthropic_credentials import resolve_anthropic_token
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home_a, home_b, home_c = tmp_path / "home-a", tmp_path / "home-b", tmp_path / "home-c"
    for home in (home_a, home_b, home_c):
        home.mkdir()
    (home_a / ".env").write_text("AWS_BEARER_TOKEN_BEDROCK=bearer-profile-a\n", encoding="utf-8")
    (home_b / ".env").write_text("", encoding="utf-8")
    (home_c / ".env").write_text("AWS_BEARER_TOKEN_BEDROCK=bearer-profile-c\n", encoding="utf-8")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bearer-launch-ambient")
    monkeypatch.setattr(secret_scope, "_MULTIPLEX_ACTIVE", True)

    def in_scope(home, fn):
        h_tok = set_hermes_home_override(str(home))
        s_tok = secret_scope.set_secret_scope(secret_scope.build_profile_secret_scope(home))
        try:
            return fn()
        finally:
            secret_scope.reset_secret_scope(s_tok)
            reset_hermes_home_override(h_tok)

    assert in_scope(home_a, lambda: resolve_anthropic_token(MANTLE_BASE)) == "bearer-profile-a"
    assert in_scope(home_b, lambda: resolve_anthropic_token(MANTLE_BASE)) is None
    with pytest.raises(rp.AuthError, match="AWS_BEARER_TOKEN_BEDROCK"):
        in_scope(home_b, lambda: rp.resolve_runtime_provider(requested="anthropic"))
    resolved_c = in_scope(home_c, lambda: rp.resolve_runtime_provider(requested="anthropic"))
    assert resolved_c["api_key"] == "bearer-profile-c"


@pytest.mark.parametrize(
    "url, expected",
    [
        (MANTLE_BASE, True),
        ("https://bedrock-mantle.us-west-2.api.aws", True),
        (MANTLE_BASE + "/v1", False),
        (MANTLE_MODELS_BASE, False),
        ("https://bedrock-mantle.us-east-1.api.aws.evil.example/anthropic", False),
        (MANTLE_BASE.replace("https:", "http:"), False),
    ],
)
def test_mantle_endpoint_boundary(url, expected):
    from agent.anthropic_endpoints import _is_bedrock_mantle_endpoint

    assert _is_bedrock_mantle_endpoint(url) is expected


def test_ordinary_model_switch_preserves_mantle_id_and_normalizes_direct_aliases():
    """Mantle dotted catalog IDs stay verbatim on /model switches while direct Claude aliases normalize."""
    from hermes_cli.model_normalize import normalize_model_for_provider
    from hermes_cli.model_switch import switch_model

    assert normalize_model_for_provider("anthropic.claude-opus-5", "anthropic") == "anthropic.claude-opus-5"
    assert normalize_model_for_provider("claude-sonnet-4.6", "anthropic") == "claude-sonnet-4-6"

    accepted = {"accepted": True, "persist": True, "recognized": True, "message": None}
    with patch("hermes_cli.model_switch.resolve_alias", return_value=None), \
         patch("hermes_cli.model_switch.list_provider_models", return_value=[]), \
         patch("hermes_cli.models_validate.validate_requested_model", return_value=accepted), \
         patch("hermes_cli.model_switch.get_model_info", return_value=None), \
         patch("hermes_cli.model_switch.get_model_capabilities", return_value=None), \
         patch("hermes_cli.models.cached_provider_model_ids", return_value=[]):
        mantle_switch = switch_model(
            raw_input="anthropic.claude-sonnet-5",
            current_provider="anthropic",
            current_model="anthropic.claude-opus-4-8",
            current_base_url=MANTLE_BASE,
        )
        assert mantle_switch.success is True
        assert mantle_switch.target_provider == "anthropic"
        assert mantle_switch.new_model == "anthropic.claude-sonnet-5"
        assert mantle_switch.base_url == MANTLE_BASE
        assert mantle_switch.api_key == "bedrock-test-key"

        alias_switch = switch_model(
            raw_input="claude-sonnet-4.6",
            current_provider="anthropic",
            current_model="anthropic.claude-opus-4-8",
            current_base_url="https://api.anthropic.com",
        )
        assert alias_switch.new_model == "claude-sonnet-4-6"


@pytest.mark.parametrize("selected", ["anthropic.claude-opus-4-8", "openai.gpt-5.6", "fallback-claude"])
def test_bedrock_api_key_setup_and_mantle_fallback_ids(monkeypatch, selected):
    from hermes_cli.model_setup_flows_bedrock import _model_flow_bedrock_api_key

    config, saved_env, offered = {}, {}, []
    live_models = None if selected == "fallback-claude" else [selected]

    def pick_model(models, *_a, **_k):
        offered.extend(models)
        return models[0] if selected == "fallback-claude" else selected

    monkeypatch.setattr("hermes_cli.auth._resolve_api_key_provider_secret", lambda *a: ("bedrock-test-key", "env"))
    monkeypatch.setattr("hermes_cli.config.save_env_value", lambda key, value: saved_env.update({key: value}))
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    monkeypatch.setattr("hermes_cli.config.save_config", lambda value: None)
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", lambda *a, **k: live_models)
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", pick_model)
    monkeypatch.setattr("hermes_cli.auth._save_model_choice", lambda *a: None)
    monkeypatch.setattr("hermes_cli.auth.deactivate_provider", lambda: None)

    _model_flow_bedrock_api_key(config, "ap-northeast-1")
    model = config["model"]
    if selected == "fallback-claude":
        assert offered[0].startswith("anthropic.claude-")
        assert not any(m.startswith(("us.", "global.")) for m in offered)
    if selected in ("anthropic.claude-opus-4-8", "fallback-claude"):
        assert model == {
            "provider": "anthropic",
            "base_url": MANTLE_BASE,
            "api_mode": "anthropic_messages",
            "key_env": "AWS_BEARER_TOKEN_BEDROCK",
        }
    else:
        assert model["provider"] == "custom:bedrock-mantle"
        assert config["providers"]["bedrock-mantle"]["key_env"] == "AWS_BEARER_TOKEN_BEDROCK"
    assert "ANTHROPIC_API_KEY" not in saved_env
    assert "OPENAI_API_KEY" not in saved_env
    assert "OPENAI_BASE_URL" not in saved_env
