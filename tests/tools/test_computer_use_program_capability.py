"""The notebook actions are gated by the provider's capability flag, not by the backend's name."""

import pytest

from tools.computer_use import schema


class _Provider:
    """Minimal stand-in: program_schema only reads the capability flag."""

    def __init__(self, supports_program):
        self.supports_program = supports_program


def _props(monkeypatch, provider):
    monkeypatch.setattr(schema, "get_active_provider", lambda: provider)
    return schema.program_schema()["parameters"]["properties"]


def test_capable_provider_gets_program_and_run_steps(monkeypatch):
    pytest.importorskip("quickjs")
    props = _props(monkeypatch, _Provider(True))
    assert "program" in props["action"]["enum"]
    assert "run_steps" in props["action"]["enum"]
    assert "code" in props and "steps" in props


def test_provider_without_the_flag_keeps_single_actions_only(monkeypatch):
    props = _props(monkeypatch, _Provider(False))
    assert "run_steps" not in props["action"]["enum"]
    assert "program" not in props["action"]["enum"]
    assert "code" not in props and "steps" not in props
    assert {"capture", "click", "type", "key"} <= set(props["action"]["enum"])


def test_unloadable_provider_offers_no_notebook(monkeypatch):
    def boom():
        raise LookupError("no provider")

    monkeypatch.setattr(schema, "get_active_provider", boom)
    props = schema.program_schema()["parameters"]["properties"]
    assert "run_steps" not in props["action"]["enum"] and "code" not in props


def test_capability_default_is_off_and_cua_opts_in():
    from plugins.computer_use.cua import CuaDriverProvider
    from tools.computer_use.backend import ComputerUseProvider

    assert ComputerUseProvider.supports_program is False
    assert CuaDriverProvider.supports_program is True
