"""Anthropic-messages clients honour ``custom_providers[].extra_headers`` (#24293, #9721).

The OpenAI-wire clients apply the per-provider headers; ``build_anthropic_client`` used to skip
them, so a relay behind a WAF that rejects the SDK User-Agent kept 403ing in anthropic_messages mode.
"""
from unittest.mock import patch

import pytest

from agent.anthropic_adapter import build_anthropic_client

_ROUTE = "https://proxy.example.com/v1"
_CONFIG = {"custom_providers": [{
    "name": "wafproxy", "base_url": _ROUTE, "api_mode": "anthropic_messages",
    "extra_headers": {"User-Agent": "HermesAgent/1.0", "X-Privacy-Tier": "enterprise"},
}]}


def _build(route):
    with patch("agent.anthropic_adapter._require_sdk") as sdk, patch("hermes_cli.config.load_config", return_value=_CONFIG):
        build_anthropic_client("sk-test", route)
    return sdk.return_value.Anthropic.call_args.kwargs["default_headers"]


def test_matching_route_merges_extra_headers_after_betas():
    headers = _build(_ROUTE)
    assert headers["User-Agent"] == "HermesAgent/1.0"
    assert headers["X-Privacy-Tier"] == "enterprise"
    assert "anthropic-beta" in headers  # provider headers add to, not replace, the beta set


def test_other_route_does_not_inherit_extra_headers():
    headers = _build("https://other.example.com/v1")
    assert "User-Agent" not in headers and "X-Privacy-Tier" not in headers


@pytest.mark.parametrize("spelling, keeps_built_in", [("Anthropic-Beta", True), ("anthropic-beta", False)])
def test_a_configured_beta_goes_out_in_one_header(monkeypatch, spelling, keeps_built_in):
    built_in = _build(_ROUTE)["anthropic-beta"].split(",")
    monkeypatch.setitem(_CONFIG["custom_providers"][0], "extra_headers", {spelling: f"mine-1,{built_in[0]}"})
    headers = _build(_ROUTE)
    assert [name for name in headers if name.lower() == "anthropic-beta"] == [spelling]
    assert headers[spelling].split(",") == ([*built_in, "mine-1"] if keeps_built_in else ["mine-1", built_in[0]])


def _build_with_config(route, config, *, api_key="sk-test", on_typed=False, bearer_hook=False):
    from agent.anthropic_adapter import _build_anthropic_client_with_bearer_hook

    omit_sentinel = object()
    with (
        patch("agent.anthropic_adapter._require_sdk") as sdk,
        patch("hermes_cli.config.load_config", return_value=config),
        patch("gateway.session_policy.on_typed_endpoint", return_value=on_typed),
    ):
        sdk.return_value.Omit.return_value = omit_sentinel
        if bearer_hook:
            with patch("agent.azure_identity_adapter.build_bearer_http_client", return_value=object()):
                _build_anthropic_client_with_bearer_hook(lambda: "tok", route)
        else:
            build_anthropic_client(api_key, route)
        return sdk.return_value.Anthropic.call_args.kwargs["default_headers"], omit_sentinel


def test_global_model_default_headers_on_static_kimi_client_case_insensitive():
    cfg = {"model": {"default_headers": {"user-agent": "my-gateway/1.0", "X-Global": "yes"}}}
    headers, _ = _build_with_config("https://api.kimi.com/coding", cfg)
    assert [k for k in headers if k.lower() == "user-agent"] == ["User-Agent"]
    assert headers["User-Agent"] == "my-gateway/1.0"
    assert headers["X-Global"] == "yes"
    assert "anthropic-beta" in headers


def test_global_model_default_headers_on_bearer_hook_client():
    cfg = {"model": {"default_headers": {"User-Agent": "bearer-gw/1.0", "X-Trace": "abc"}}}
    headers, _ = _build_with_config("https://proxy.example.com/v1", cfg, bearer_hook=True)
    assert headers["User-Agent"] == "bearer-gw/1.0"
    assert headers["X-Trace"] == "abc"


def test_model_extra_headers_alias_wins_over_default_headers():
    cfg = {"model": {"default_headers": {"X-Test": "from-default", "X-Only-Default": "1"},
                     "extra_headers": {"x-test": "from-alias"}}}
    headers, _ = _build_with_config("https://other.example.com/v1", cfg)
    assert [k for k in headers if k.lower() == "x-test"] == ["x-test"]
    assert headers["x-test"] == "from-alias"
    assert headers["X-Only-Default"] == "1"


def test_custom_provider_extra_headers_win_over_model_default_headers():
    cfg = {
        "model": {"default_headers": {"User-Agent": "global/1.0", "X-Global": "1"},
                  "extra_headers": {"X-Privacy-Tier": "global-tier"}},
        "custom_providers": [{
            "name": "wafproxy", "base_url": _ROUTE, "api_mode": "anthropic_messages",
            "extra_headers": {"User-Agent": "provider/2.0", "X-Privacy-Tier": "enterprise"},
        }],
    }
    headers, _ = _build_with_config(_ROUTE, cfg)
    assert headers["User-Agent"] == "provider/2.0"
    assert headers["X-Privacy-Tier"] == "enterprise"
    assert headers["X-Global"] == "1"


def test_no_extra_headers_when_config_has_none():
    headers, _ = _build_with_config("https://other.example.com/v1", {})
    assert "User-Agent" not in headers and "X-Global" not in headers


def test_typed_endpoint_suppresses_global_model_default_headers():
    cfg = {"model": {"default_headers": {"X-Secret": "should-not-leak"}}}
    headers, _ = _build_with_config("https://typed.example.com/v1", cfg, on_typed=True)
    assert "X-Secret" not in headers


def test_single_credential_omit_survives_global_auth_header_override():
    # api_key path (third-party x-api-key): Authorization must remain sdk.Omit().
    cfg = {"model": {"default_headers": {"authorization": "Bearer bad-token"}}}
    headers, omit_sentinel = _build_with_config("https://other.example.com/v1", cfg, api_key="sk-test")
    assert [k for k in headers if k.lower() == "authorization"] == ["Authorization"]
    assert headers["Authorization"] is omit_sentinel

    # auth_token path (bearer hook): X-Api-Key must remain sdk.Omit().
    cfg_bearer = {"model": {"default_headers": {"x-api-key": "bad-key"}}}
    headers_b, omit_b = _build_with_config("https://proxy.example.com/v1", cfg_bearer, bearer_hook=True)
    assert [k for k in headers_b if k.lower() == "x-api-key"] == ["X-Api-Key"]
    assert headers_b["X-Api-Key"] is omit_b


def test_auxiliary_anonymous_custom_anthropic_endpoint_honors_model_default_headers():
    from agent import auxiliary_client

    cfg = {"model": {"default_headers": {"User-Agent": "aux-custom/1.0", "X-Aux": "yes"}}}
    with (
        patch.object(auxiliary_client, "_resolve_custom_runtime",
                     return_value=("https://custom-gw.example.com/v1", "sk-custom", "anthropic_messages")),
        patch("agent.anthropic_adapter._require_sdk") as sdk,
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("gateway.session_policy.on_typed_endpoint", return_value=False),
    ):
        client, _model = auxiliary_client._try_custom_endpoint()
    assert client is not None
    headers = sdk.return_value.Anthropic.call_args.kwargs["default_headers"]
    assert headers["User-Agent"] == "aux-custom/1.0"
    assert headers["X-Aux"] == "yes"


def test_auxiliary_minimax_oauth_arm_honors_model_default_headers():
    from agent.auxiliary_client import _ResolveRequest
    from agent.auxiliary_client_registry import _resolve_minimax_oauth_arm

    cfg = {"model": {"default_headers": {"User-Agent": "aux-minimax/1.0", "X-Minimax": "1"}}}
    creds = {"api_key": lambda: "tok", "base_url": "https://api.minimax.io/anthropic"}
    req = _ResolveRequest(
        provider="minimax-oauth",
        original_provider="minimax-oauth",
        model="MiniMax-M3",
        async_mode=False,
        raw_codex=False,
        explicit_base_url=None,
        explicit_api_key=None,
        api_mode=None,
        main_runtime=None,
        is_vision=False,
        task=None,
    )
    with (
        patch("hermes_cli.auth.resolve_minimax_oauth_runtime_credentials", return_value=creds),
        patch("agent.auxiliary_client._route_client", side_effect=lambda r, c, m: (c, m)),
        patch("agent.azure_identity_adapter.build_bearer_http_client", return_value=object()),
        patch("agent.anthropic_adapter._require_sdk") as sdk,
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("gateway.session_policy.on_typed_endpoint", return_value=False),
    ):
        client, _model = _resolve_minimax_oauth_arm(req)
    assert client is not None
    headers = sdk.return_value.Anthropic.call_args.kwargs["default_headers"]
    assert headers["User-Agent"] == "aux-minimax/1.0"
    assert headers["X-Minimax"] == "1"
