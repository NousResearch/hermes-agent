"""Unit tests for the extracted ``hermes cron`` parser builder.

Confirms ``build_cron_parser`` wires up the same subactions, aliases, options,
and ``func=cmd_cron`` dispatch that lived inline in ``main()`` before the
god-file Phase 2 extraction.
"""

from __future__ import annotations

import argparse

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


def test_cli_monitor_backoff_create_edit_and_clear(monkeypatch):
    from cron.jobs import get_job, list_jobs
    from hermes_cli import cron

    monkeypatch.setattr(cron, "_warn_if_gateway_not_running", lambda: None)
    parser = _build()
    args = parser.parse_args([
        "cron", "create", "every 5m", "Report changes", "--monitor-url", "https://example.org",
        "--monitor-backoff-max-minutes", "25", "--paused",
    ])
    assert cron.cron_create(args) == 0
    job, = list_jobs(include_disabled=True)
    assert job["monitor_backoff_max_minutes"] == 25

    for value, expected in [("4", 25), ("60", 60), ("", None)]:
        args = parser.parse_args(["cron", "edit", job["id"], "--monitor-backoff-max-minutes", value])
        assert cron.cron_edit(args) == (1 if value == "4" else 0)
        assert get_job(job["id"]).get("monitor_backoff_max_minutes") == expected
