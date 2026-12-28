"""Regression tests for ``cmd_whatsapp`` env-var write ordering.

Before the fix, ``hermes whatsapp`` wrote ``WHATSAPP_ENABLED=true`` at
step 2 — before npm install (step 4) and before QR pairing (step 6).
If the user Ctrl+C'd at any later step, ``.env`` claimed WhatsApp was
ready when the bridge still had no ``creds.json``.  Every subsequent
``hermes gateway`` then paid a 30s bridge-bootstrap timeout and queued
WhatsApp for indefinite retries — looking like "the gateway is broken."

The fix: only set ``WHATSAPP_ENABLED=true`` once pairing actually
succeeds (creds.json exists).  Aborted setup leaves no enabled state.
"""

from __future__ import annotations

import io
import os
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    hermes = home / ".hermes"
    hermes.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    # Ensure get_env_value cache doesn't carry stale state.
    for key in list(os.environ):
        if key.startswith("WHATSAPP_"):
            monkeypatch.delenv(key, raising=False)
    return hermes


def _env_value(hermes_home: Path, key: str) -> str | None:
    env_file = hermes_home / ".env"
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return None


def test_aborted_setup_does_not_enable_whatsapp(isolated_home, monkeypatch):
    """User picks mode 1, then Ctrl+C's at the allowed-users prompt.

    WHATSAPP_ENABLED must NOT be present in .env after abort.
    """
    from hermes_cli.main_platform_setup import cmd_whatsapp

    # First input() = mode choice, second input() = allowed-users prompt
    # We raise KeyboardInterrupt on the second call to simulate abort.
    inputs = iter(["1"])

    def fake_input(_prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", fake_input)
    # _require_tty calls sys.stdin.isatty — make it pass.
    monkeypatch.setattr("hermes_cli.main._require_tty", lambda *_a, **_kw: None)
    # No node, no bridge script — we shouldn't reach those steps anyway.

    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            cmd_whatsapp(SimpleNamespace())
        except KeyboardInterrupt:
            pass

    assert _env_value(isolated_home, "WHATSAPP_ENABLED") is None, (
        "Setup aborted before pairing — WHATSAPP_ENABLED must not be set. "
        f"Got .env: {(isolated_home / '.env').read_text(encoding='utf-8-sig') if (isolated_home / '.env').exists() else '(missing)'}"
    )


@pytest.mark.parametrize("paired", [True, False])
def test_existing_pairing_skip_branch_enables_only_paired_identity(isolated_home, monkeypatch, paired):
    """User runs ``hermes whatsapp`` with an existing paired session and
    chooses "no, keep my session" at the re-pair prompt.  The env var
    should be (re-)written to true so the gateway picks WhatsApp back up,
    even if the var was lost since the original pairing.
    """
    from hermes_cli.main_platform_setup import cmd_whatsapp

    # Pre-create a paired session WITHOUT WHATSAPP_ENABLED in .env.
    session = isolated_home / "whatsapp" / "session"
    session.mkdir(parents=True)
    (session / "creds.json").write_text('{"me":{"id":"15551234567:1@s.whatsapp.net"}}' if paired else "{}", encoding="utf-8-sig")
    monkeypatch.setenv("WHATSAPP_MODE", "bot")
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "15551234567")

    # mode already set → skip mode prompt; users already set → skip update
    # prompt with "no"; pairing exists → "no, keep session" → return.
    inputs = iter(["n", "n"])

    def fake_input(_prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            return "n"

    monkeypatch.setattr("builtins.input", fake_input)
    monkeypatch.setattr("hermes_cli.main._require_tty", lambda *_a, **_kw: None)
    # Dependency bootstrap has its own tests; session reuse must not depend on
    # Node/npm installed on the test host or mutate the real source checkout.
    bridge = isolated_home / "bridge"
    bridge.mkdir()
    (bridge / "bridge.js").write_text("", encoding="utf-8")
    monkeypatch.setattr("gateway.platforms.whatsapp_common.resolve_whatsapp_bridge_dir", lambda: bridge)
    monkeypatch.setattr("hermes_cli.main_platform_setup._whatsapp_install_bridge", lambda path: True)

    buf = io.StringIO()
    with redirect_stdout(buf):
        cmd_whatsapp(SimpleNamespace())

    # Keeping partial credentials must not enable an unfinished pairing.
    assert (_env_value(isolated_home, "WHATSAPP_ENABLED") == "true") == paired


def test_unmirrorable_bundle_bridge_stops_setup_before_any_install(isolated_home, monkeypatch):
    """A desktop bundle whose bridge can't be mirrored ends setup with the reason, never an npm install."""
    from gateway.platforms import whatsapp_common
    from hermes_cli.main_platform_setup import cmd_whatsapp

    monkeypatch.setenv("WHATSAPP_MODE", "bot")
    monkeypatch.setenv("WHATSAPP_ALLOWED_USERS", "15551234567")
    monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
    monkeypatch.setattr("hermes_cli.main._require_tty", lambda *_a, **_kw: None)

    def _refuse():
        raise whatsapp_common.WhatsAppBridgeUnavailable("Cannot copy the WhatsApp bridge out of the desktop app")

    installs: list[Path] = []
    monkeypatch.setattr("gateway.platforms.whatsapp_common.resolve_whatsapp_bridge_dir", _refuse)
    monkeypatch.setattr("hermes_cli.main_platform_setup._whatsapp_install_bridge", lambda path: installs.append(path))

    buf = io.StringIO()
    with redirect_stdout(buf):
        cmd_whatsapp(SimpleNamespace())

    assert installs == []
    assert "Cannot copy the WhatsApp bridge out of the desktop app" in buf.getvalue()
    assert _env_value(isolated_home, "WHATSAPP_ENABLED") is None


def _run_plugin_setup(isolated_home, monkeypatch, *, pairing_succeeds: bool) -> None:
    """Drive ``hermes setup`` -> messaging -> WhatsApp (the plugin's ``interactive_setup``) to the QR step."""
    import importlib

    adapter = importlib.import_module("plugins.platforms.whatsapp.adapter")
    monkeypatch.setattr("hermes_cli.cli_output.prompt_yes_no", lambda q, default=True: "Enable WhatsApp" in q)
    monkeypatch.setattr("hermes_cli.cli_output.prompt", lambda *_a, **_kw: "cron-chat@s.whatsapp.net")
    monkeypatch.setattr("builtins.input", lambda _p="": "1")  # mode: bot; every later prompt: default
    monkeypatch.setattr("hermes_cli.main._require_tty", lambda *_a, **_kw: None)
    monkeypatch.setattr("hermes_cli.main_platform_setup._yes_no", lambda _q: False)
    monkeypatch.setattr("hermes_cli.main_platform_setup.line_input", lambda _p="": "15551234567")
    bridge = isolated_home / "bridge"
    bridge.mkdir()
    (bridge / "bridge.js").write_text("", encoding="utf-8")
    monkeypatch.setattr("gateway.platforms.whatsapp_common.resolve_whatsapp_bridge_dir", lambda: bridge)
    monkeypatch.setattr("hermes_cli.main_platform_setup._whatsapp_install_bridge", lambda _d: True)
    monkeypatch.setattr("hermes_constants.find_node_executable", lambda _name: "node")
    session = isolated_home / "whatsapp" / "session"

    def fake_bridge(*_a, **_kw):  # the `node bridge.js --pair-only` subprocess
        if pairing_succeeds:
            (session / "creds.json").write_text('{"me":{"id":"15551234567:1@s.whatsapp.net"}}', encoding="utf-8")
        else:
            raise KeyboardInterrupt  # user gives up at the QR code
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_bridge)
    with redirect_stdout(io.StringIO()):
        adapter.interactive_setup()


def test_plugin_setup_aborted_pairing_leaves_whatsapp_disabled(isolated_home, monkeypatch):
    """The `hermes setup` entry point used to write WHATSAPP_ENABLED=true with no pairing at all."""
    _run_plugin_setup(isolated_home, monkeypatch, pairing_succeeds=False)
    assert _env_value(isolated_home, "WHATSAPP_ENABLED") is None
    assert _env_value(isolated_home, "WHATSAPP_HOME_CHANNEL") is None


def test_plugin_setup_enables_whatsapp_only_after_pairing(isolated_home, monkeypatch):
    _run_plugin_setup(isolated_home, monkeypatch, pairing_succeeds=True)
    assert _env_value(isolated_home, "WHATSAPP_ENABLED") == "true"
    assert _env_value(isolated_home, "WHATSAPP_ALLOWED_USERS") == "15551234567"
    assert _env_value(isolated_home, "WHATSAPP_HOME_CHANNEL") == "cron-chat@s.whatsapp.net"
