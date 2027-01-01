"""The launchd gateway must not run in launchd's throttled default class (#72210)."""

import plistlib

import pytest

pytest.importorskip("pwd")

from hermes_cli import gateway as gateway_cli


def test_an_installed_plist_without_process_type_is_refreshed_to_interactive(tmp_path, monkeypatch):
    """Existing installs get the fix too: a plist from before the key must read as stale."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(gateway_cli, "get_hermes_home", lambda: home)
    plist_path = tmp_path / "ai.hermes.gateway.plist"
    monkeypatch.setattr(gateway_cli, "get_launchd_plist_path", lambda: plist_path)

    generated = gateway_cli.generate_launchd_plist()
    assert plistlib.loads(generated.encode("utf-8"))["ProcessType"] == "Interactive"
    plist_path.write_text(generated, encoding="utf-8")
    assert gateway_cli.launchd_plist_is_current() is True

    old = generated.replace("    <key>ProcessType</key>\n    <string>Interactive</string>\n\n", "")
    assert old != generated
    plist_path.write_text(old, encoding="utf-8")
    assert gateway_cli.launchd_plist_is_current() is False
