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
