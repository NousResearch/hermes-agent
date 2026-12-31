"""Tests for the interactive CLI Hermes Mail UI (`hermes mail` / `/mail`)."""

from __future__ import annotations

from io import StringIO

from rich.console import Console

from hermes_cli.mail_ui import run_mail_cli
from tools.hermes_mail_native import HermesMailApiError, HermesMailControlResponse


def _console() -> tuple[Console, StringIO]:
    buf = StringIO()
    return Console(file=buf, force_terminal=False, width=100), buf


def test_mail_cli_status_renders_claimed_address_and_counts() -> None:
    con, buf = _console()
    calls: list[dict] = []

    def fake_control(action: dict) -> HermesMailControlResponse:
        calls.append(action)
        return HermesMailControlResponse(
            view={
                "defaultDomain": "agentmail.to",
                "inboxes": [
                    {
                        "inboxId": "alex@agentmail.to",
                        "address": "alex@agentmail.to",
                        "outboundMode": "draft_first",
                        "wakePolicy": "trusted_only",
                        "drafts": [{"draftId": "d1", "to": ["a@b.com"], "subject": "Hi [/foo]"}],
                        "held": [],
                        "trustedSenders": ["owner@example.com"],
                    }
                ],
            }
        )

    rc = run_mail_cli(subcommand="status", console=con, control=fake_control, is_tty=lambda: False)
    assert rc == 0
    assert calls == [{"kind": "status"}]
    out = buf.getvalue()
    assert "alex@agentmail.to" in out
    assert "Draft-first" in out
    assert "owner@example.com" in out


def test_mail_cli_refuses_interactive_or_mutating_runs_without_tty() -> None:
    con, buf = _console()
    called = False

    def fake_control(_action: dict) -> HermesMailControlResponse:
        nonlocal called
        called = True
        return HermesMailControlResponse(view={"inboxes": []})

    assert run_mail_cli(subcommand=None, console=con, control=fake_control, is_tty=lambda: False) == 1
    assert run_mail_cli(subcommand="claim", username="alex", console=con, control=fake_control, is_tty=lambda: False) == 1
    assert run_mail_cli(subcommand="calendar", rotate=True, console=con, control=fake_control, is_tty=lambda: False) == 1
    assert called is False
    assert "TTY" in buf.getvalue()


def test_mail_cli_claim_passes_handle_directly() -> None:
    con, buf = _console()
    calls: list[dict] = []

    def fake_control(action: dict) -> HermesMailControlResponse:
        calls.append(action)
        return HermesMailControlResponse(
            view={
                "defaultDomain": "agentmail.to",
                "inboxes": [{"inboxId": "kxee@agentmail.to", "address": "kxee@agentmail.to", "outboundMode": "direct_send"}],
            }
        )

    rc = run_mail_cli(
        subcommand="claim",
        username="KXEE",
        console=con,
        control=fake_control,
        is_tty=lambda: True,
    )
    assert rc == 0
    assert calls == [{"kind": "claim", "username": "kxee"}]
    assert "kxee@agentmail.to" in buf.getvalue()


def test_mail_cli_calendar_shows_links_and_returns_nonzero_on_failure() -> None:
    con, buf = _console()
    calls: list[dict] = []

    def fake_control(action: dict) -> HermesMailControlResponse:
        calls.append(action)
        if action["kind"] == "status":
            return HermesMailControlResponse(
                view={"inboxes": [{"inboxId": "alex@agentmail.to", "address": "alex@agentmail.to"}]}
            )
        return HermesMailControlResponse(
            links={
                "googleCalendarUrl": "https://calendar.google.com/calendar/render?cid=webcal://example.ics",
                "webcalUrl": "webcal://gw.test/v1/hermes-mail/calendar/tok.ics",
                "icsUrl": "https://gw.test/v1/hermes-mail/calendar/tok.ics",
            }
        )

    rc = run_mail_cli(
        subcommand="calendar",
        rotate=True,
        console=con,
        control=fake_control,
        is_tty=lambda: True,
    )
    assert rc == 0
    assert calls == [
        {"kind": "status"},
        {"kind": "rotate_subscribe_link", "inboxId": "alex@agentmail.to"},
    ]
    assert "webcal://gw.test/v1/hermes-mail/calendar/tok.ics" in buf.getvalue()

    def failing_calendar(action: dict) -> HermesMailControlResponse:
        if action["kind"] == "status":
            return HermesMailControlResponse(
                view={"inboxes": [{"inboxId": "alex@agentmail.to", "address": "alex@agentmail.to"}]}
            )
        raise HermesMailApiError("unavailable", "Calendar down", status=503)

    rc_fail = run_mail_cli(
        subcommand="calendar",
        rotate=False,
        console=con,
        control=failing_calendar,
        is_tty=lambda: False,
    )
    assert rc_fail == 1
