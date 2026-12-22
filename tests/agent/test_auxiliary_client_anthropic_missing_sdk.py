"""Regression tests for missing Anthropic SDK warning in auxiliary_client."""

import logging

from agent import anthropic_adapter, auxiliary_client


def test_try_anthropic_logs_import_error_hint_instead_of_credentials(monkeypatch, caplog):
    """A missing anthropic SDK logs the caught ImportError (canonical install hint)."""
    hint = (
        "The 'anthropic' package is required for the Anthropic provider. "
        "Install it with: hermes pm install --extra anthropic"
    )

    def _raise(*_args, **_kwargs):
        raise ImportError(hint)

    monkeypatch.setattr(anthropic_adapter, "build_anthropic_client", _raise)
    monkeypatch.setattr(auxiliary_client, "_aux_probe_active", lambda: False)

    with caplog.at_level(logging.WARNING, logger=auxiliary_client.logger.name):
        client, model = auxiliary_client._try_anthropic(explicit_api_key="sk-ant-test")

    assert (client, model) == (None, None)
    assert "hermes pm install --extra anthropic" in caplog.text
    assert "pip install" not in caplog.text


def test_resolve_provider_client_anthropic_missing_sdk_message(monkeypatch, caplog):
    """Fallback warning does not blame missing credentials when the SDK is absent."""
    monkeypatch.setattr(auxiliary_client, "_try_anthropic", lambda **_kwargs: (None, None))
    req = auxiliary_client._ResolveRequest(
        provider="anthropic",
        original_provider="anthropic",
        model="claude-sonnet-4-20250514",
        async_mode=False,
        raw_codex=False,
        explicit_base_url=None,
        explicit_api_key="sk-ant-test",
        api_mode=None,
        main_runtime=None,
        is_vision=False,
        task=None,
    )
    with caplog.at_level(logging.WARNING, logger=auxiliary_client.logger.name):
        client, model = auxiliary_client._resolve_api_key_branch(req, None, lambda _p: {})

    assert (client, model) == (None, None)
    assert "no Anthropic credentials found" not in caplog.text
    assert "missing credentials or SDK" in caplog.text
