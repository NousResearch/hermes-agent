"""``hermes plugins reload``: parser wiring and the three gateway answers.

The command is a thin wrapper over the control-socket verb ``plugins enable/disable/update``
already use, so the contract worth pinning is what it prints and what it exits with for each
answer — a reloaded registry, a gateway that refused, and no gateway at all.
"""
import argparse
import json

import pytest


def _parse(argv):
    from hermes_cli.subcommands.plugins import build_plugins_parser

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_plugins_parser(subparsers, cmd_plugins=lambda args: None)
    return parser.parse_args(["plugins", *argv])


def _answer(monkeypatch, answer):
    from hermes_cli import plugins_activation

    calls = []

    def fake_reload_running_gateway():
        calls.append(True)
        return answer

    monkeypatch.setattr(plugins_activation, "reload_running_gateway", fake_reload_running_gateway)
    return calls


def test_reload_is_a_parser_subcommand_and_dispatches(capsys, monkeypatch):
    from hermes_cli import plugins_cmd

    args = _parse(["reload"])
    assert args.plugins_action == "reload"
    assert args.json is False
    assert "reload" in plugins_cmd._PLUGIN_ACTIONS
    calls = _answer(monkeypatch, {"reloaded": True, "plugins": ["alpha"], "adapters_rewired": 0})
    plugins_cmd.plugins_command(args)
    assert calls == [True]
    out = capsys.readouterr().out
    assert "1 plugin(s)" in out
    assert "0 adapter(s) re-wired" in out


def test_json_flag_prints_the_answer(capsys, monkeypatch):
    from hermes_cli import plugins_cmd

    args = _parse(["reload", "--json"])
    assert args.json is True
    payload = {"reloaded": True, "home": "/home/x/.hermes", "plugins": ["alpha", "beta"],
               "activations": [], "adapters_rewired": 2}
    _answer(monkeypatch, payload)
    plugins_cmd.plugins_command(args)
    assert json.loads(capsys.readouterr().out.strip()) == payload


def test_no_running_gateway_is_a_hint_not_an_error(capsys, monkeypatch):
    """Without a gateway a later CLI/gateway start imports the code anyway; exit 0 keeps scripts
    that run before the gateway starts from failing."""
    from hermes_cli import plugins_cmd

    _answer(monkeypatch, None)
    plugins_cmd.cmd_reload()
    out = capsys.readouterr().out
    assert "No running gateway answered" in out


def test_a_refused_reload_exits_non_zero(capsys, monkeypatch):
    from hermes_cli import plugins_cmd

    _answer(monkeypatch, {"reloaded": False, "error": "home is not served by this gateway",
                          "home": "/home/x/.hermes"})
    with pytest.raises(SystemExit) as exc:
        plugins_cmd.cmd_reload()
    assert exc.value.code == 1
    assert "home is not served by this gateway" in capsys.readouterr().out


def test_json_refused_answer_still_prints_and_exits_non_zero(capsys, monkeypatch):
    from hermes_cli import plugins_cmd

    _answer(monkeypatch, {"reloaded": False, "error": "boom"})
    with pytest.raises(SystemExit) as exc:
        plugins_cmd.cmd_reload(as_json=True)
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out.strip())["reloaded"] is False
