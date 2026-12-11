"""A declared fallback entry the chain cannot use is named by position and reason, never dropped silently (#165097)."""
from __future__ import annotations

import json
import logging
import types

import pytest
import hermes_yaml as yaml

from hermes_cli import fallback_config
from hermes_cli.fallback_config import get_fallback_chain

_SECRET = "sk-dropped-secret-" + "x" * 24
_PASSWORD = "hunter2passwordvalue"
_NUMERIC_KEY = 918273645546372819  # an unquoted YAML api_key loads as an int: no redactor's token shape
_MISSING_PROVIDER = {"model": "fb", "base_url": f"https://svc:{_PASSWORD}@example.invalid/v1", "api_key": _NUMERIC_KEY}
_MISSING_MODEL = {"provider": "custom", "base_url": f"https://example.invalid/v1?key={_SECRET}", "api_key": _SECRET}
_STRING_ENTRY = "custom/fb"


@pytest.fixture(autouse=True)
def _reset_warned():
    fallback_config._WARNED_DROPPED_FINGERPRINTS.clear()
    yield
    fallback_config._WARNED_DROPPED_FINGERPRINTS.clear()


def test_dropped_entries_warn_once_per_value_and_profile_redacted_and_blank_declares_nothing(caplog, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "default"))
    with caplog.at_level(logging.WARNING, logger="hermes_cli.fallback_config"):
        for declared in ([_MISSING_PROVIDER], [_MISSING_MODEL], [_STRING_ENTRY]):
            assert get_fallback_chain({"fallback_providers": declared}) == []
            assert get_fallback_chain({"fallback_providers": declared}) == []  # deduped
        for blank in ({}, "", [{}], None):
            assert get_fallback_chain({"fallback_providers": blank, "fallback_model": blank}) == []
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "other"))  # same entry, another profile: its own warning
        assert get_fallback_chain({"fallback_providers": [_MISSING_PROVIDER]}) == []
    messages = [r.getMessage() for r in caplog.records if r.name == "hermes_cli.fallback_config"]
    assert len(messages) == 4, messages
    joined = "\n".join(messages)
    assert "missing 'provider'" in joined and "missing 'model'" in joined and "{provider, model}" in joined
    assert _SECRET not in joined and _PASSWORD not in joined and str(_NUMERIC_KEY) not in joined


def test_fallback_list_and_check_name_dropped_entries_beside_usable_ones(tmp_path, monkeypatch, capsys):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import fallback_check as fc
    from hermes_cli.fallback_cmd import cmd_fallback_list

    (home / "config.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
    cmd_fallback_list(types.SimpleNamespace())
    assert "No fallback providers configured." in capsys.readouterr().out

    usable = {"provider": "custom", "model": "good", "base_url": "http://127.0.0.1:9/v1"}
    (home / "config.yaml").write_text(
        yaml.safe_dump({"fallback_providers": [usable, _MISSING_PROVIDER]}), encoding="utf-8")
    cmd_fallback_list(types.SimpleNamespace())
    out = capsys.readouterr().out
    assert "1. good" in out and "2 declared, 1 usable" in out and "fallback_providers[1]: missing 'provider'" in out
    assert _SECRET not in out and _PASSWORD not in out and str(_NUMERIC_KEY) not in out

    try:  # exit code follows the usable entries' verdicts, as before
        fc.cmd_fallback_check(types.SimpleNamespace(live=False, json=True))
    except SystemExit:
        pass
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["dropped_entries"]) == 1 and "missing 'provider'" in payload["dropped_entries"][0]
    assert all(s not in json.dumps(payload) for s in (_SECRET, _PASSWORD, str(_NUMERIC_KEY)))
