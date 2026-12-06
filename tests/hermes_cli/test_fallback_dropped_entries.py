"""Declared-but-unusable fallback entries must warn once (deduped) and say why in the CLI.

``get_fallback_chain`` keeps returning ``[]`` for malformed entries — this card does not
make them usable by inference. The fix is visibility: one warning per distinct raw config
value (the reader is on per-turn hot paths), and ``hermes fallback list/check`` naming
the dropped entries instead of claiming nothing is configured.
"""
from __future__ import annotations

import logging
import types

import pytest
import hermes_yaml as yaml

from hermes_cli import fallback_config
from hermes_cli.fallback_config import get_fallback_chain

_SECRET = "sk-dropped-secret-" + "x" * 16

# The three shapes that collapse to [] today.
_MISSING_PROVIDER = {"model": "fb", "base_url": "https://example.invalid/v1", "api_key": _SECRET}
_MISSING_MODEL = {"provider": "custom", "base_url": "https://example.invalid/v1"}
_STRING_ENTRY = "custom/fb"


@pytest.fixture(autouse=True)
def _reset_warned_fingerprints():
    warned = getattr(fallback_config, "_WARNED_DROPPED_FINGERPRINTS", None)
    if warned is not None:
        warned.clear()
    yield
    if warned is not None:
        warned.clear()


def _config_warnings(caplog):
    return [
        r for r in caplog.records
        if r.name == "hermes_cli.fallback_config" and r.levelno >= logging.WARNING
    ]


@pytest.mark.parametrize("declared,needle", [
    pytest.param([_MISSING_PROVIDER], "missing 'provider'", id="missing-provider"),
    pytest.param([_MISSING_MODEL], "missing 'model'", id="missing-model"),
    pytest.param([_STRING_ENTRY], "{provider, model}", id="string-entry"),
])
def test_declared_but_unusable_chain_is_still_empty_and_warns_exactly_once(declared, needle, caplog):
    config = {"fallback_providers": declared}
    with caplog.at_level(logging.WARNING, logger="hermes_cli.fallback_config"):
        assert get_fallback_chain(config) == []
        assert get_fallback_chain(config) == []

    warnings = _config_warnings(caplog)
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    message = warnings[0].getMessage()
    assert needle in message
    # The dropped entry is quoted, but inline credentials are never echoed.
    assert _SECRET not in message
    assert "example.invalid" in message or "custom/fb" in message


def test_changed_config_value_warns_again(caplog):
    with caplog.at_level(logging.WARNING, logger="hermes_cli.fallback_config"):
        assert get_fallback_chain({"fallback_providers": [_MISSING_MODEL]}) == []
        assert get_fallback_chain({"fallback_providers": [_MISSING_MODEL]}) == []
        assert get_fallback_chain({"fallback_providers": [_STRING_ENTRY]}) == []

    assert len(_config_warnings(caplog)) == 2


def test_usable_chain_emits_no_warning(caplog):
    config = {"fallback_providers": [{"provider": "custom", "model": "fb"}]}
    with caplog.at_level(logging.WARNING, logger="hermes_cli.fallback_config"):
        assert len(get_fallback_chain(config)) == 1
        assert len(get_fallback_chain(config)) == 1

    assert _config_warnings(caplog) == []


def test_describe_dropped_entries_names_each_drop_without_secrets():
    config = {"fallback_providers": [_MISSING_PROVIDER, _STRING_ENTRY]}
    dropped = fallback_config.describe_dropped_fallback_entries(config)
    assert len(dropped) == 2
    assert "missing 'provider'" in dropped[0]
    assert "{provider, model}" in dropped[1]
    assert _SECRET not in " ".join(dropped)
    assert fallback_config.describe_dropped_fallback_entries({}) == []


def _write_home_config(tmp_path, monkeypatch, data):
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return home


def test_fallback_list_declared_but_unusable_names_dropped_entry(tmp_path, monkeypatch, capsys):
    _write_home_config(tmp_path, monkeypatch, {"fallback_providers": [_MISSING_PROVIDER]})

    from hermes_cli.fallback_cmd import cmd_fallback_list
    cmd_fallback_list(types.SimpleNamespace())

    out = capsys.readouterr().out
    assert "1 declared" in out and "0 usable" in out
    assert "missing 'provider'" in out
    assert "'fb'" in out
    assert _SECRET not in out
    assert "No fallback providers configured." not in out


def test_fallback_list_empty_config_keeps_old_message(tmp_path, monkeypatch, capsys):
    _write_home_config(tmp_path, monkeypatch, {})

    from hermes_cli.fallback_cmd import cmd_fallback_list
    cmd_fallback_list(types.SimpleNamespace())

    out = capsys.readouterr().out
    assert "No fallback providers configured." in out


def test_fallback_check_declared_but_unusable_names_dropped_and_keeps_exit_contract(capsys):
    from hermes_constants import get_hermes_home
    from hermes_cli import fallback_check as fc

    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({"fallback_providers": [_STRING_ENTRY]}), encoding="utf-8")

    # No chain before this change exited 0 (vacuous all-ready); the diagnostic must not
    # become a new non-zero failure mode.
    fc.cmd_fallback_check(types.SimpleNamespace(live=False, json=False))

    out = capsys.readouterr().out
    assert "1 declared" in out and "0 usable" in out
    assert "custom/fb" in out
    assert "{provider, model}" in out
    assert "No fallback providers configured." not in out


def test_fallback_check_empty_config_keeps_old_message(capsys):
    from hermes_constants import get_hermes_home
    from hermes_cli import fallback_check as fc

    (get_hermes_home() / "config.yaml").write_text(
        yaml.safe_dump({}), encoding="utf-8")

    fc.cmd_fallback_check(types.SimpleNamespace(live=False, json=False))

    out = capsys.readouterr().out
    assert "No fallback providers configured. Add one with: hermes fallback add" in out
