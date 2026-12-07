"""Failed resume re-resolution / refused live swap rolls back to the ambient route whole.

Before: a stored hosted provider whose credentials did not re-resolve kept the ambient
(launch) key/pool under the stored provider's name — a mismatched provider/key/endpoint
triple that persisted back into the session row — and a refused mid-chat ``switch_model``
was swallowed at debug level while the CLI fields claimed the stored route.
"""

import json
from types import SimpleNamespace

import cli as cli_mod


def _make_stub(**overrides):
    stub = object.__new__(cli_mod.HermesCLI)
    stub.model = "ambient-model"
    stub.provider = "openrouter"
    stub.requested_provider = "openrouter"
    stub.base_url = "https://openrouter.ai/api/v1"
    stub.api_key = "ambient-key"
    stub.api_mode = ""
    stub.agent = None
    stub.printed = []
    stub._console_print = stub.printed.append
    for key, value in overrides.items():
        setattr(stub, key, value)
    return stub


_ANTHROPIC_ROW = {
    "model": "claude-sonnet-4-5",
    "model_config": json.dumps({"gateway_runtime": {
        "provider": "anthropic", "base_url": "https://api.anthropic.com",
        "api_mode": "anthropic_messages"}}),
}


def _assert_ambient(stub):
    assert stub.model == "ambient-model"
    assert stub.provider == "openrouter"
    assert stub.requested_provider == "openrouter"
    assert stub.api_key == "ambient-key"
    assert stub.base_url == "https://openrouter.ai/api/v1"
    assert any("Could not restore" in line for line in stub.printed), stub.printed


def test_keyless_reresolution_for_stored_hosted_provider_rolls_back(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kw: {"api_key": "", "base_url": "https://api.anthropic.com"})
    stub = _make_stub()
    stub._restore_session_model(dict(_ANTHROPIC_ROW))
    _assert_ambient(stub)


def test_failed_reresolution_for_stored_hosted_provider_rolls_back(monkeypatch):
    def _boom(**kw):
        raise RuntimeError("no login for anthropic")

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", _boom)
    stub = _make_stub()
    stub._restore_session_model(dict(_ANTHROPIC_ROW))
    _assert_ambient(stub)


def test_mid_chat_swap_declined_rolls_back(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kw: {"api_key": "sk-ant-test", "base_url": "https://api.anthropic.com"})
    stub = _make_stub(agent=SimpleNamespace(switch_model=lambda **kw: False))
    stub._restore_session_model(dict(_ANTHROPIC_ROW))
    _assert_ambient(stub)


def test_mid_chat_swap_raises_rolls_back(monkeypatch):
    def _boom(**kw):
        raise RuntimeError("refused")

    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kw: {"api_key": "sk-ant-test", "base_url": "https://api.anthropic.com"})
    stub = _make_stub(agent=SimpleNamespace(switch_model=_boom))
    stub._restore_session_model(dict(_ANTHROPIC_ROW))
    _assert_ambient(stub)


def test_mid_chat_swap_accepted_keeps_stored_route(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda **kw: {"api_key": "sk-ant-test", "base_url": "https://api.anthropic.com"})
    stub = _make_stub(agent=SimpleNamespace(switch_model=lambda **kw: True))
    stub._restore_session_model(dict(_ANTHROPIC_ROW))
    assert stub.model == "claude-sonnet-4-5"
    assert stub.provider == "anthropic"
    assert stub.api_key == "sk-ant-test"
    assert not any("Could not restore" in line for line in stub.printed)
