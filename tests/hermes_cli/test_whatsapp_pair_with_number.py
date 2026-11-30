"""``hermes whatsapp --pair-with-number`` pairs through the bridge's phone-number code."""

import argparse
import subprocess
from types import SimpleNamespace

import pytest


# An empty value (a quoted empty shell variable) must reach the bridge, which refuses it; it must
# never fall back to QR pairing.
@pytest.mark.parametrize("phone", ["+1 555 123 4567", ""])
def test_pair_with_number_is_passed_to_the_pairing_bridge(tmp_path, monkeypatch, capsys, phone):
    from gateway.platforms import whatsapp_common
    from hermes_cli import config, main, main_platform_setup as setup
    from hermes_cli.subcommands.whatsapp import build_whatsapp_parser
    import hermes_constants

    parser = argparse.ArgumentParser()
    build_whatsapp_parser(parser.add_subparsers(), cmd_whatsapp=setup.cmd_whatsapp)
    args = parser.parse_args(["whatsapp", "--pair-with-number", phone])
    bridge = tmp_path / "bridge"
    bridge.mkdir()
    (bridge / "bridge.js").write_text("", encoding="utf-8")
    saved = {}
    monkeypatch.setattr(main, "_require_tty", lambda command: None)
    monkeypatch.setattr(main, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(setup, "_whatsapp_choose_mode", lambda *args: "self-chat")
    monkeypatch.setattr(setup, "_whatsapp_allowed_users", lambda *args: None)
    monkeypatch.setattr(setup, "_whatsapp_install_bridge", lambda path: True)
    monkeypatch.setattr(config, "get_env_value", lambda key: saved.get(key))
    monkeypatch.setattr(config, "save_env_value", lambda key, value: saved.update({key: value}))
    monkeypatch.setattr(whatsapp_common, "resolve_whatsapp_bridge_dir", lambda: bridge)
    monkeypatch.setattr(hermes_constants, "find_node_executable", lambda name: "isolated-node")
    monkeypatch.setattr(hermes_constants, "with_hermes_node_path", dict)
    commands = []

    def pair(command, **kwargs):
        commands.append(command)
        if not phone:  # bridge.js exits 1 on a number it cannot use
            return SimpleNamespace(returncode=1)
        session = tmp_path / "whatsapp" / "session"
        (session / "creds.json").write_text('{"me":{"id":"15551234567:1@s.whatsapp.net"}}', encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", pair)
    args.func(args)
    [command] = commands
    assert command[:3] == ["isolated-node", str(bridge / "bridge.js"), "--pair-only"]
    # The bridge validates and normalises the number; the wizard passes it through unchanged.
    assert command[-2:] == ["--pair-with-number", phone]
    assert (saved.get("WHATSAPP_ENABLED") == "true") == bool(phone)
    output = capsys.readouterr().out
    assert "enter the pairing code" in output
    assert "then scan" not in output
