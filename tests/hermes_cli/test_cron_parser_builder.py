"""Unit tests for the extracted ``hermes cron`` parser builder.

Confirms ``build_cron_parser`` wires up the same subactions, aliases, options,
and ``func=cmd_cron`` dispatch that lived inline in ``main()`` before the
god-file Phase 2 extraction.
"""

from __future__ import annotations

import argparse

import pytest

from hermes_cli.subcommands.cron import build_cron_parser


def _sentinel_handler(args):  # pragma: no cover - only identity is asserted
    return "cron-handler"


def _build():
    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    build_cron_parser(subparsers, cmd_cron=_sentinel_handler)
    return parser




def test_cron_edit_no_agent_tristate():
    parser = _build()
    # --no-agent -> True, --agent -> False, neither -> None
    assert parser.parse_args(["cron", "edit", "j", "--no-agent"]).no_agent is True
    assert parser.parse_args(["cron", "edit", "j", "--agent"]).no_agent is False
    assert parser.parse_args(["cron", "edit", "j"]).no_agent is None


def test_cron_accept_hooks_flag_on_run_and_tick():
    parser = _build()
    # --accept-hooks is suppressed-default; present only when passed.
    ns = parser.parse_args(["cron", "run", "jid", "--accept-hooks"])
    assert ns.accept_hooks is True
    ns2 = parser.parse_args(["cron", "tick", "--accept-hooks"])
    assert ns2.accept_hooks is True


def test_cron_repeat_accepts_user_facing_strings():
    parser = _build()
    for seq, expected in [
        (["cron", "create", "in 1h", "x", "--repeat", "forever"], "forever"),
        (["cron", "create", "in 1h", "x", "--repeat", "once"], "once"),
        (["cron", "create", "in 1h", "x", "--repeat", "3"], "3"),
        (["cron", "edit", "j", "--repeat", "once"], "once"),
    ]:
        ns = parser.parse_args(seq)
        assert ns.repeat == expected, f"{seq} must reach the normalizer as {expected!r}"

    assert parser.parse_args(["cron", "create", "in 1h", "x"]).repeat is None


@pytest.mark.parametrize("blank", ["", "   "])
@pytest.mark.parametrize("command", [["create", "every 1h", "x"], ["edit", "j"]])
def test_cron_repeat_rejects_blank_value(command, blank, capsys):
    with pytest.raises(SystemExit):
        _build().parse_args(["cron", *command, "--repeat", blank])
    assert "blank value" in capsys.readouterr().err


def test_cron_timezone_and_grace_flags():
    parser = _build()
    created = parser.parse_args(
        ["cron", "create", "0 9 * * *", "hi", "--timezone", "Asia/Hong_Kong",
         "--grace-minutes", "0"])
    assert created.timezone == "Asia/Hong_Kong"
    assert created.grace_minutes == "0", "an int-ish string must survive to the normalizer"

    edited = parser.parse_args(["cron", "edit", "j", "--timezone", "", "--grace-minutes", ""])
    assert edited.timezone == "", "an empty value is the documented clear"
    assert edited.grace_minutes == ""

    assert parser.parse_args(["cron", "edit", "j"]).timezone is None
