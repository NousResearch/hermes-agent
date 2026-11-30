"""Regression for #161568: delegation falls back on a transient primary AuthError.

Red on base: the quota-capped primary aborts the spawn with a ValueError. Green with
the fix: the shared ``resolve_runtime_with_fallback`` walker resolves the first
usable ``delegation.fallback_providers`` entry instead.
"""

from unittest.mock import MagicMock, patch

from hermes_cli.auth import AuthError
from tools.delegate_tool_config import _resolve_delegation_credentials


def _parent():
    parent = MagicMock()
    parent.base_url = "https://openrouter.ai/api/v1"
    parent.api_key = "parent-key"
    parent.provider = "openrouter"
    parent.api_mode = "chat_completions"
    parent.model = "parent-model"
    return parent


@patch("hermes_cli.runtime_provider.resolve_runtime_provider")
def test_provider_auth_error_walks_delegation_fallback_providers(mock_resolve):
    mock_resolve.side_effect = [
        AuthError("quota exhausted"),
        {
            "provider": "anthropic",
            "base_url": "https://api.anthropic.com/v1",
            "api_key": "fallback-key",
            "api_mode": "anthropic_messages",
            "model": "claude-fallback",
        },
    ]
    cfg = {
        "model": "primary-model", "provider": "nous",
        "fallback_providers": [{"provider": "anthropic", "model": "claude-fallback"}],
    }
    creds = _resolve_delegation_credentials(cfg, _parent())
    assert creds["provider"] == "anthropic"
    assert creds["model"] == "claude-fallback"
    assert creds["api_key"] == "fallback-key"
    assert mock_resolve.call_count == 2
