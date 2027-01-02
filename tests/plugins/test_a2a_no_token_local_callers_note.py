"""No-token A2A says when it cannot tell local accounts apart.

Only Linux exposes the owner of a loopback connection, so only there can the no-token listener
refuse another account. Elsewhere the operator is told at startup.
"""
from __future__ import annotations

import asyncio
import logging

import pytest

from hermes_constants import get_hermes_home
from plugins.platforms.a2a import security
from tests.plugins.test_a2a_plugin import _make_live_adapter

_ADAPTER_LOGGER = "plugins.platforms.a2a.adapter"


@pytest.mark.parametrize("platform", ["darwin", "win32"])
def test_note_names_the_token_settings_where_the_owner_cannot_be_checked(platform):
    note = security.unchecked_local_callers_note(platform)
    assert "every account on this machine" in note
    assert "A2A_PEER_TOKENS" in note and "A2A_BEARER_TOKEN" in note


def test_no_note_where_the_owner_is_checked():
    assert security.unchecked_local_callers_note("linux") is None


def _startup_warnings(monkeypatch, caplog) -> list[str]:
    monkeypatch.delenv("A2A_TRUSTED_PEERS", raising=False)
    monkeypatch.delenv("A2A_ALLOW_ALL_USERS", raising=False)
    monkeypatch.setenv("A2A_HOST", "127.0.0.1")
    adapter, _base = _make_live_adapter(monkeypatch)

    async def start_and_stop():
        with caplog.at_level(logging.WARNING, logger=_ADAPTER_LOGGER):
            assert await adapter.connect() is True
        await adapter.disconnect()

    asyncio.run(start_and_stop())
    return [r.getMessage() for r in caplog.records if r.name == _ADAPTER_LOGGER and r.levelno == logging.WARNING]


def _no_token(monkeypatch):
    monkeypatch.delenv("A2A_PEER_TOKENS", raising=False)
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)


@pytest.mark.platforms("macos", "windows")
def test_no_token_startup_warns_once_that_every_local_account_is_accepted(monkeypatch, caplog):
    _no_token(monkeypatch)
    warnings = _startup_warnings(monkeypatch, caplog)
    assert len([message for message in warnings if "every account on this machine" in message]) == 1


@pytest.mark.platforms("linux")
def test_no_token_startup_is_quiet_where_other_accounts_are_refused(monkeypatch, caplog):
    _no_token(monkeypatch)
    assert _startup_warnings(monkeypatch, caplog) == []


# The rows below hand the listener and the wizard a stand-in note, so they pin where the note is
# shown on every host; which hosts get a note is the helper's job, pinned above.
_STAND_IN = "stand-in note about local accounts"


def test_startup_logs_the_note_once_without_a_token(monkeypatch, caplog):
    _no_token(monkeypatch)
    monkeypatch.setattr(security, "unchecked_local_callers_note", lambda: _STAND_IN)
    assert _startup_warnings(monkeypatch, caplog) == [f"A2A: {_STAND_IN}"]


def test_startup_does_not_log_the_note_with_a_token(monkeypatch, caplog):
    monkeypatch.delenv("A2A_BEARER_TOKEN", raising=False)
    monkeypatch.setenv("A2A_PEER_TOKENS", "alice:tok-TEST")
    monkeypatch.setattr(security, "unchecked_local_callers_note", lambda: _STAND_IN)
    assert _startup_warnings(monkeypatch, caplog) == []


def _wizard_warnings(monkeypatch, *, configure: bool, saved: dict[str, str], typed: str = "") -> list[str]:
    """Run the setup wizard with scripted answers; return what it printed as warnings."""
    from hermes_cli import setup
    from plugins.platforms.a2a import interactive_setup

    env, warnings = dict(saved), []
    monkeypatch.setattr(security, "unchecked_local_callers_note", lambda: _STAND_IN)
    monkeypatch.setattr(setup, "get_env_value", env.get)
    monkeypatch.setattr(setup, "save_env_value", lambda name, value: env.__setitem__(name, value))
    monkeypatch.setattr(setup, "prompt", lambda label, **_kw: typed if label.startswith("Shared bearer token") else "")
    monkeypatch.setattr(setup, "prompt_yes_no", lambda *_a, **_kw: configure)
    monkeypatch.setattr(setup, "print_warning", warnings.append)
    interactive_setup()
    return warnings


@pytest.mark.parametrize("configure", [False, True], ids=["declined", "accepted-but-left-blank"])
def test_wizard_prints_the_note_when_it_ends_without_a_token(monkeypatch, configure):
    warnings = _wizard_warnings(monkeypatch, configure=configure, saved={})
    assert warnings[-1] == "Stand-in note about local accounts"
    assert warnings.count("Stand-in note about local accounts") == 1


@pytest.mark.parametrize("configure, saved, typed", [
    (False, {"A2A_BEARER_TOKEN": "tok-TEST"}, ""),      # declined, a token is already saved
    (True, {"A2A_PEER_TOKENS": "alice:tok-TEST"}, ""),  # left blank, a token is already saved
    (True, {}, "tok-TEST"),                               # a token entered now
], ids=["declined-token-saved", "blank-token-saved", "token-entered"])
def test_wizard_prints_no_note_when_a_token_is_configured(monkeypatch, configure, saved, typed):
    warnings = _wizard_warnings(monkeypatch, configure=configure, saved=saved, typed=typed)
    assert "Stand-in note about local accounts" not in warnings


# The gateway copies a top-level config.yaml scalar into an unset environment name before the
# listener reads its tokens, so the wizard has to count it too.
@pytest.mark.parametrize("configure", [False, True], ids=["declined", "accepted-but-left-blank"])
@pytest.mark.parametrize("line", ["A2A_BEARER_TOKEN: tok-TEST", "A2A_BEARER_TOKEN: 0", "A2A_PEER_TOKENS: alice:tok-TEST"])
def test_wizard_counts_a_token_in_config_yaml(monkeypatch, line, configure):
    (get_hermes_home() / "config.yaml").write_text(f"{line}\n", encoding="utf-8")
    warnings = _wizard_warnings(monkeypatch, configure=configure, saved={})
    assert "Stand-in note about local accounts" not in warnings
    assert not [message for message in warnings if "localhost-only" in message]


@pytest.mark.parametrize("line, saved", [
    ("A2A_BEARER_TOKEN: tok-TEST", {"A2A_BEARER_TOKEN": ""}),  # an empty environment value is kept
    ("A2A_PEER_TOKENS: ['alice:tok-TEST']", {}),               # only scalars are copied
], ids=["empty-in-environment", "list-in-config"])
def test_wizard_ignores_a_config_yaml_token_the_gateway_does_not_use(monkeypatch, line, saved):
    (get_hermes_home() / "config.yaml").write_text(f"{line}\n", encoding="utf-8")
    warnings = _wizard_warnings(monkeypatch, configure=False, saved=saved)
    assert warnings == ["Stand-in note about local accounts"]


@pytest.mark.parametrize("profile_file, expected", [
    (False, ["Stand-in note about local accounts"]),  # the gateway copies nothing without a profile file
    (True, []),
], ids=["no-profile-config", "profile-config-present"])
def test_wizard_counts_a_managed_token_only_when_the_profile_has_a_config_yaml(
        monkeypatch, tmp_path, profile_file, expected):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("A2A_BEARER_TOKEN: tok-TEST\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    config = get_hermes_home() / "config.yaml"
    config.unlink(missing_ok=True)
    if profile_file:
        config.write_text("{}\n", encoding="utf-8")
    assert _wizard_warnings(monkeypatch, configure=False, saved={}) == expected
