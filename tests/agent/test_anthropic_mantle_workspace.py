"""Workspace routing is profile-config-driven and scoped separately to Catalog vs Messages endpoints."""
from unittest.mock import patch

import hermes_yaml as yaml
import pytest

from agent.anthropic_adapter import build_anthropic_client
from agent.bedrock_adapter import bedrock_mantle_catalog_headers

MANTLE_MESSAGES_BASE = "https://bedrock-mantle.us-east-1.api.aws/anthropic"
MANTLE_MODELS_BASE = "https://bedrock-mantle.us-east-1.api.aws/v1"


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "bedrock-test-key")
    monkeypatch.delenv("BEDROCK_MANTLE_WORKSPACE_ID", raising=False)
    monkeypatch.setattr("hermes_cli.config.get_custom_provider_extra_headers", lambda *a: {})


def test_workspace_setting_reads_temp_config_yaml_and_ignores_process_env(tmp_path, monkeypatch):
    """DEFAULT_CONFIG invariant: bedrock.mantle_workspace_id loads from profile config.yaml, never env."""
    from hermes_cli.config import load_config_readonly
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    (tmp_path / ".env").write_text("", encoding="utf-8")
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"bedrock": {"region": "us-east-1", "mantle_workspace_id": " proj_yaml123 "}}),
        encoding="utf-8",
    )
    # Ambient env must never override profile YAML (multiplex invariant).
    monkeypatch.setenv("BEDROCK_MANTLE_WORKSPACE_ID", "proj_env_ignored")

    tok = set_hermes_home_override(str(tmp_path))
    try:
        loaded = load_config_readonly()
        assert loaded["bedrock"]["mantle_workspace_id"] == " proj_yaml123 "

        with patch("agent.anthropic_adapter._anthropic_sdk") as sdk:
            build_anthropic_client("bedrock-test-key", MANTLE_MESSAGES_BASE)
            headers = sdk.Anthropic.call_args.kwargs["default_headers"]
            assert headers["anthropic-workspace-id"] == "proj_yaml123"
            assert "OpenAI-Project" not in headers
            assert "anthropic-workspace" not in headers
            assert "anthropic-beta" in headers

        catalog_headers = bedrock_mantle_catalog_headers(MANTLE_MODELS_BASE)
        assert catalog_headers == {"OpenAI-Project": "proj_yaml123"}
        assert "anthropic-workspace-id" not in catalog_headers
    finally:
        reset_hermes_home_override(tok)


def test_catalog_and_messages_workspace_headers_are_strictly_endpoint_scoped(monkeypatch):
    """OpenAI-Project goes only to Mantle /v1[/openai/v1]; anthropic-workspace-id only to Mantle Messages."""
    cfg = {"bedrock": {"mantle_workspace_id": "proj_scoped99"}}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)

    # Messages endpoint gets anthropic-workspace-id, never OpenAI-Project; catalog helper returns {} for it.
    assert bedrock_mantle_catalog_headers(MANTLE_MESSAGES_BASE) == {}
    with patch("agent.anthropic_adapter._anthropic_sdk") as sdk:
        build_anthropic_client("bedrock-test-key", MANTLE_MESSAGES_BASE)
        msg_headers = sdk.Anthropic.call_args.kwargs["default_headers"]
        assert msg_headers["anthropic-workspace-id"] == "proj_scoped99"
        assert "OpenAI-Project" not in msg_headers

    # Catalog endpoints get OpenAI-Project; Messages builder never attaches anthropic-workspace-id to /v1.
    for models_url in (MANTLE_MODELS_BASE, "https://bedrock-mantle.us-east-1.api.aws/openai/v1"):
        assert bedrock_mantle_catalog_headers(models_url) == {"OpenAI-Project": "proj_scoped99"}

    for non_mantle_messages in (
        "https://api.anthropic.com",
        "https://proxy.example/anthropic",
        MANTLE_MODELS_BASE,
        "http://bedrock-mantle.us-east-1.api.aws/anthropic",
        "https://bedrock-mantle.us-east-1.api.aws.evil.test/anthropic",
    ):
        with patch("agent.anthropic_adapter._anthropic_sdk") as sdk:
            build_anthropic_client("sk-ant-api03-test", non_mantle_messages)
            assert "anthropic-workspace-id" not in sdk.Anthropic.call_args.kwargs.get("default_headers", {})

    for non_mantle_catalog in (
        "https://api.openai.com/v1",
        MANTLE_MESSAGES_BASE,
        "http://bedrock-mantle.us-east-1.api.aws/v1",
        "https://bedrock-mantle.us-east-1.api.aws.evil.test/v1",
    ):
        assert bedrock_mantle_catalog_headers(non_mantle_catalog) == {}


def test_setup_and_anthropic_catalog_discovery_forward_openai_project_header(monkeypatch):
    """Both Bedrock API-key setup discovery and _fetch_anthropic_models on Mantle send OpenAI-Project."""
    from hermes_cli.model_setup_flows_bedrock import _model_flow_bedrock_api_key
    from hermes_cli.models import _fetch_anthropic_models

    cfg = {"bedrock": {"mantle_workspace_id": "proj_catalog42"}}
    seen_calls = []

    def fake_fetch(api_key, base_url, timeout=5.0, api_mode=None, headers=None):
        seen_calls.append((api_key, base_url, headers))
        return ["anthropic.claude-sonnet-5", "openai.gpt-6.1-sol"]

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: cfg)
    monkeypatch.setattr("hermes_cli.config.save_config", lambda _v: None)
    monkeypatch.setattr("hermes_cli.models.fetch_api_models", fake_fetch)
    monkeypatch.setattr("hermes_cli.auth._resolve_api_key_provider_secret", lambda *a: ("bedrock-test-key", "env"))
    monkeypatch.setattr("hermes_cli.auth._prompt_model_selection", lambda models, *_a, **_k: models[0])
    monkeypatch.setattr("hermes_cli.auth._save_model_choice", lambda *a: None)
    monkeypatch.setattr("hermes_cli.auth.deactivate_provider", lambda: None)

    _model_flow_bedrock_api_key(cfg, "us-east-1")
    discovered = _fetch_anthropic_models(base_url=MANTLE_MESSAGES_BASE, api_key="native-ignored")

    assert discovered == ["anthropic.claude-sonnet-5"]
    assert seen_calls == [
        ("bedrock-test-key", MANTLE_MODELS_BASE, {"OpenAI-Project": "proj_catalog42"}),
        ("bedrock-test-key", MANTLE_MODELS_BASE, {"OpenAI-Project": "proj_catalog42"}),
    ]


@pytest.mark.parametrize("workspace", ["workspace-test", "proj_", "proj_bad\r\nheader"])
def test_invalid_workspace_fails_closed(monkeypatch, workspace):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {"bedrock": {"mantle_workspace_id": workspace}})
    with patch("agent.anthropic_adapter._anthropic_sdk") as sdk:
        with pytest.raises(ValueError, match="Invalid Bedrock Mantle workspace ID"):
            build_anthropic_client("bedrock-test-key", MANTLE_MESSAGES_BASE)
        sdk.Anthropic.assert_not_called()
    with pytest.raises(ValueError, match="Invalid Bedrock Mantle workspace ID"):
        bedrock_mantle_catalog_headers(MANTLE_MODELS_BASE)


def test_unconfigured_workspace_is_omitted(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    with patch("agent.anthropic_adapter._anthropic_sdk") as sdk:
        build_anthropic_client("bedrock-test-key", MANTLE_MESSAGES_BASE)
        assert "anthropic-workspace-id" not in sdk.Anthropic.call_args.kwargs.get("default_headers", {})
    assert bedrock_mantle_catalog_headers(MANTLE_MODELS_BASE) == {}
