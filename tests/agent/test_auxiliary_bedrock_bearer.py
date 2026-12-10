"""Claude auxiliary requests must select the same Bedrock auth path as chat."""

from unittest.mock import MagicMock, patch

import pytest


MODELS = [None, "anthropic.claude-haiku-4-5-20251001-v1:0", "global.anthropic.claude-sonnet-5"]
DEFAULT_MODEL = "anthropic.claude-haiku-4-5-20251001-v1:0"
REGION = "us-west-2"
MANTLE_MODEL = "openai.gpt-5.5"


@pytest.mark.parametrize("model", MODELS)
def test_claude_bearer_aux_uses_converse_without_anthropic_sdk(model):
    from agent.auxiliary_client import BedrockAuxiliaryClient, _build_bedrock_client

    with (
        patch("agent.bedrock_adapter.has_aws_credentials", return_value=True),
        patch("agent.bedrock_adapter.resolve_bedrock_runtime_region", return_value=REGION),
        patch("agent.bedrock_adapter.resolve_bedrock_bearer_token", return_value="test-bearer"),
        patch("agent.anthropic_adapter.build_anthropic_bedrock_client",
              side_effect=AssertionError("Bearer auth must not build the SigV4-only SDK")) as sdk,
    ):
        client, resolved_model = _build_bedrock_client("bedrock", model, raw_codex=False)

    assert isinstance(client, BedrockAuxiliaryClient)
    assert resolved_model == (model or DEFAULT_MODEL)
    assert client._model == resolved_model
    assert client._region == REGION
    sdk.assert_not_called()


@pytest.mark.parametrize("model", MODELS)
def test_claude_iam_aux_keeps_anthropic_bedrock_sdk(model):
    from agent.auxiliary_client import _build_bedrock_client

    native_client = MagicMock()
    wrapped_client = MagicMock()
    with (
        patch("agent.bedrock_adapter.has_aws_credentials", return_value=True),
        patch("agent.bedrock_adapter.resolve_bedrock_runtime_region", return_value=REGION),
        patch("agent.bedrock_adapter.resolve_bedrock_bearer_token", return_value=""),
        patch("agent.anthropic_adapter.build_anthropic_bedrock_client", return_value=native_client) as sdk,
        patch("agent.auxiliary_client.AnthropicAuxiliaryClient", return_value=wrapped_client) as wrapper,
        patch("agent.auxiliary_client.BedrockAuxiliaryClient") as converse,
    ):
        client, resolved_model = _build_bedrock_client("bedrock", model, raw_codex=False)

    assert client is wrapped_client
    assert resolved_model == (model or DEFAULT_MODEL)
    sdk.assert_called_once_with(REGION)
    wrapper.assert_called_once_with(
        native_client, resolved_model, api_key="aws-sdk",
        base_url=f"https://bedrock-runtime.{REGION}.amazonaws.com",
    )
    converse.assert_not_called()


def test_mantle_key_cmd_bearer_uses_own_gateway_not_aws(monkeypatch):
    """A key_cmd bearer targets the user's own gateway; the bare in-Region OpenAI id must never
    route it to Amazon's real Mantle host (#149486)."""
    from agent.auxiliary_client import _build_bedrock_client

    monkeypatch.setattr("agent.bedrock_adapter._bedrock_command_token_source", lambda: object())
    with (
        patch("agent.bedrock_adapter.has_aws_credentials", return_value=True),
        patch("agent.bedrock_adapter.resolve_bedrock_runtime_region", return_value=REGION),
        patch("agent.bedrock_adapter.resolve_bedrock_bearer_token", return_value="gateway-bearer"),
        patch("agent.bedrock_adapter._scoped_bedrock_endpoint", return_value="https://own-gateway.invalid/bedrock"),
        patch("agent.auxiliary_client.OpenAI") as openai_cls,
    ):
        client, resolved_model = _build_bedrock_client("bedrock", MANTLE_MODEL, raw_codex=True)

    assert resolved_model == MANTLE_MODEL
    assert client is openai_cls.return_value
    kwargs = openai_cls.call_args.kwargs
    assert kwargs["base_url"] == "https://own-gateway.invalid/bedrock"
    assert "bedrock-mantle" not in kwargs["base_url"]


def test_mantle_static_bearer_still_uses_real_aws_host(monkeypatch):
    """A plain AWS_BEARER_TOKEN_BEDROCK (AWS IAM Identity Center) is legitimate at the real
    Mantle host and must keep riding it."""
    from agent.auxiliary_client import _build_bedrock_client

    monkeypatch.setattr("agent.bedrock_adapter._bedrock_command_token_source", lambda: None)
    with (
        patch("agent.bedrock_adapter.has_aws_credentials", return_value=True),
        patch("agent.bedrock_adapter.resolve_bedrock_runtime_region", return_value=REGION),
        patch("agent.bedrock_adapter.resolve_bedrock_bearer_token", return_value="static-token"),
        patch("agent.auxiliary_client.OpenAI") as openai_cls,
    ):
        _build_bedrock_client("bedrock", MANTLE_MODEL, raw_codex=True)

    kwargs = openai_cls.call_args.kwargs
    assert kwargs["base_url"] == f"https://bedrock-mantle.{REGION}.api.aws/openai/v1"
