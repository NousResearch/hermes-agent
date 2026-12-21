"""1Password desktop-app integration: the app shows its own approval prompt, so Hermes must not ask
for a master password on top of it. Without the integration, unlock falls back to Hermes' prompt."""

from __future__ import annotations

import json
import stat
from unittest.mock import patch

import pytest

import tui_gateway.server as srv
from agent.vault_backends import unlock as unlock_mod
from agent.vault_backends.onepassword import OnePasswordLoginBackend

# Stand-in `op`: `signin --raw` with nothing on stdin succeeds with an EMPTY token when the integration
# is "on" (marker file beside the script), like op 2.x does; otherwise it fails the way op does.
_FAKE_OP = r'''#!/usr/bin/env python3
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[1:]
stdin = sys.stdin.read() if not sys.stdin.isatty() else ""
open(os.path.join(here, "op.log"), "a").write(json.dumps({"argv": argv, "stdin": stdin}) + "\n")
app = os.path.exists(os.path.join(here, "app_integration"))
if argv[:2] == ["signin", "--raw"]:
    if os.path.exists(os.path.join(here, "app_hangs")):
        time.sleep(30)
    if os.path.exists(os.path.join(here, "app_denied")):
        sys.stderr.write("[ERROR] authorization prompt dismissed, please try again\n"); sys.exit(1)
    if app:
        sys.exit(0)
    if stdin.strip() == "correct horse":
        print("SESSION-TOKEN-OP"); sys.exit(0)
    sys.stderr.write("No accounts configured for use with 1Password CLI.\n"); sys.exit(1)
sys.exit(2)
'''

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def fake_op(tmp_path, monkeypatch):
    exe = tmp_path / "op"
    exe.write_text(_FAKE_OP, encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.delenv("OP_SERVICE_ACCOUNT_TOKEN", raising=False)
    unlock_mod.lock()
    yield tmp_path, exe
    unlock_mod.set_unlock_prompt_callback(None)
    unlock_mod.lock()


def _unlock_with(backend):
    from tools.browser_vault_tool import browser_vault_unlock
    with patch("agent.vault_backends.enabled_backends", return_value=[backend]):
        return json.loads(browser_vault_unlock("onepassword"))


def test_app_integration_unlocks_without_hermes_prompt(fake_op):
    tmp, exe = fake_op
    (tmp / "app_integration").touch()
    prompted = []
    unlock_mod.set_unlock_prompt_callback(lambda *a: prompted.append(a) or "should not be used")
    backend = OnePasswordLoginBackend({"binary_path": str(exe), "account": "acme.1password.com"})

    result = _unlock_with(backend)

    assert result == {"success": True, "backend": "onepassword", "via": "manager_app"}
    assert prompted == [], "Hermes' master-password prompt must not fire under app integration"
    assert backend.is_unlocked()
    calls = [json.loads(l) for l in (tmp / "op.log").read_text().splitlines()]
    assert calls == [{"argv": ["signin", "--raw", "--account", "acme.1password.com"], "stdin": ""}]


def test_without_app_integration_falls_back_to_hermes_prompt(fake_op):
    tmp, exe = fake_op
    prompted = []
    unlock_mod.set_unlock_prompt_callback(lambda *a: prompted.append(a) or "correct horse")
    backend = OnePasswordLoginBackend({"binary_path": str(exe)})

    result = _unlock_with(backend)

    assert result == {"success": True, "backend": "onepassword"}
    assert prompted == [("onepassword", "1Password")]
    assert unlock_mod.get_session_token("onepassword") == "SESSION-TOKEN-OP"


def test_headless_never_tries_app_integration(fake_op, monkeypatch):
    tmp, exe = fake_op
    (tmp / "app_integration").touch()
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    unlock_mod.set_unlock_prompt_callback(lambda *_: "x")
    backend = OnePasswordLoginBackend({"binary_path": str(exe)})

    result = _unlock_with(backend)

    assert result["success"] is False and result["error_type"] == "unlock_unavailable"
    assert not (tmp / "op.log").exists(), "no 1Password app dialog may pop up for a cron/headless run"


def test_settings_rpc_password_less_unlock_uses_app_integration(fake_op):
    """Desktop browser bar / Settings send ``vault.unlock`` without a password first."""
    tmp, exe = fake_op
    backend = OnePasswordLoginBackend({"binary_path": str(exe)})
    with patch("agent.vault_backends.enabled_backends", return_value=[backend]):
        (tmp / "app_integration").touch()
        assert srv._methods["vault.unlock"](1, {"name": "onepassword"})["result"] == {"name": "onepassword",
                                                                                   "unlocked": True}
        unlock_mod.lock()
        (tmp / "app_integration").unlink()
        err = srv._methods["vault.unlock"](2, {"name": "onepassword"})["error"]
        assert "master password is required" in err["message"]
        assert not backend.is_unlocked()


@pytest.mark.parametrize("marker", ["app_denied", "app_hangs"])
def test_app_refusal_or_timeout_never_falls_back_to_hermes_prompt(fake_op, monkeypatch, marker):
    """The integration is on but the 1Password app did not approve: a Hermes master-password prompt would be
    a second, useless prompt (op ignores stdin in that mode), so the tool reports the refusal instead."""
    import agent.vault_backends.onepassword as op_mod
    monkeypatch.setattr(op_mod, "_APP_AUTH_TIMEOUT", 1.0)
    tmp, exe = fake_op
    (tmp / marker).touch()
    prompted = []
    unlock_mod.set_unlock_prompt_callback(lambda *a: prompted.append(a) or "correct horse")
    backend = OnePasswordLoginBackend({"binary_path": str(exe)})

    result = _unlock_with(backend)

    assert result["success"] is False and result["error_type"] == "unlock_failed"
    assert "1Password app" in result["error"]
    assert prompted == []
    assert not backend.is_unlocked()


def test_settings_rpc_reports_app_refusal_instead_of_asking_for_a_password(fake_op):
    tmp, exe = fake_op
    (tmp / "app_denied").touch()
    backend = OnePasswordLoginBackend({"binary_path": str(exe)})
    with patch("agent.vault_backends.enabled_backends", return_value=[backend]):
        result = srv._methods["vault.unlock"](1, {"name": "onepassword"})["result"]
    assert result["unlocked"] is False and "1Password app" in result["error"]


def test_vault_unlock_runs_on_the_rpc_pool():
    """A password-less unlock can wait ~90 s on the 1Password app; it must not hold the ordered reader."""
    assert "vault.unlock" in srv._LONG_HANDLERS
