"""CLI contracts for the coordinator dispatch bridge."""

import argparse
import json
from types import SimpleNamespace

import pytest

from hermes_cli.coordinator_dispatch_cmd import cmd_coordinator_dispatch
from hermes_cli.subcommands.coordinator_dispatch import build_coordinator_dispatch_parser


def test_parser_accepts_route_and_repeated_argument_tokens():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_coordinator_dispatch_parser(subparsers)

    args = parser.parse_args(
        ["coordinator-dispatch", "--route", "bigflow", "--arg", "one", "--arg", "two"]
    )

    assert args.command == "coordinator-dispatch"
    assert args.route == "bigflow"
    assert args.arg == ["one", "two"]
    assert args.func is cmd_coordinator_dispatch


@pytest.mark.parametrize(
    ("payload", "expected_rc"),
    [
        ({"outcome": "executed", "returncode": 0}, 0),
        ({"outcome": "busy", "returncode": 75}, 75),
        ({"outcome": "failed", "returncode": 23}, 23),
        ({"outcome": "error"}, 1),
    ],
)
def test_command_prints_tool_json_and_maps_exit_code(monkeypatch, capsys, payload, expected_rc):
    payload_text = json.dumps(payload)
    monkeypatch.setattr(
        "tools.coordinator_dispatch.coordinator_dispatch",
        lambda route, args: payload_text,
    )

    rc = cmd_coordinator_dispatch(SimpleNamespace(route="bigflow", arg=["one"]))

    assert rc == expected_rc
    assert capsys.readouterr().out == payload_text + "\n"


def test_command_returns_nonzero_when_tool_output_is_not_json(monkeypatch, capsys):
    monkeypatch.setattr(
        "tools.coordinator_dispatch.coordinator_dispatch",
        lambda route, args: "not-json",
    )

    rc = cmd_coordinator_dispatch(SimpleNamespace(route="bigflow", arg=None))

    assert rc == 1
    assert capsys.readouterr().out == "not-json\n"
