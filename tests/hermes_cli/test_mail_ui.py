"""Tests for the interactive CLI Hermes Mail UI (`hermes mail` / `/mail`)."""

from __future__ import annotations

import shlex
import sys
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from hermes_cli import mail_ui
from hermes_cli.mail_ui import run_mail_cli
from tests.waiting import wait_until
from tools.hermes_mail_native import (
    HermesMailApiError,
    HermesMailAuthError,
    HermesMailControlResponse,
    HermesMailTimeoutError,
)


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


_AGENT_PTY_PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
from hermes_cli.mail_ui import run_mail_cli
from tools.hermes_mail_native import HermesMailControlResponse

def control(action):
    print("CONTROL", action["kind"])
    return HermesMailControlResponse(view={"inboxes": []})

print("isatty", sys.stdin.isatty())
print("rc", run_mail_cli(subcommand=None, control=control))
print("status rc", run_mail_cli(subcommand="status", control=control))
"""


@pytest.mark.platforms("posix")
def test_a_pty_the_agent_opened_cannot_open_the_mail_menu(monkeypatch, tmp_path) -> None:
    """The real terminal-tool spawn: stdin is a TTY there, so only the turn's own marker can refuse."""
    from terminal_backends.process_registry import ProcessRegistry

    # A live pgid would start the owner-death supervisor for this test process.
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    registry = ProcessRegistry()
    probe = tmp_path / "probe.py"
    probe.write_text(_AGENT_PTY_PROBE, encoding="utf-8")
    repo = str(Path(__file__).resolve().parents[2])
    session = registry.spawn_local(shlex.join([sys.executable, str(probe), repo]), cwd=str(tmp_path), use_pty=True)
    try:
        wait_until(lambda: registry.poll(session.id)["status"] == "exited", timeout=60, what="mail probe exit")
        out = registry.read_log(session.id)["output"]
    finally:
        registry.kill_process(session.id)
    assert "isatty True" in out
    assert "rc 1" in out
    assert "started by a Hermes agent" in " ".join(out.split())
    # Reading stays available to the agent; nothing else reached the Portal client.
    assert "status rc 0" in out
    assert [line.split()[1] for line in out.splitlines() if line.startswith("CONTROL")] == ["status"]


def _run_menu(monkeypatch, answers: list[str], control) -> str:
    """Drive the real menu with typed *answers*; a blank answer takes the prompt's default, as Enter does."""
    pending = iter(answers)

    def ask(_prompt, *, default="", **_kwargs):
        return next(pending) or default

    monkeypatch.setattr(mail_ui.Prompt, "ask", ask)
    con, buf = _console()
    assert run_mail_cli(console=con, control=control, is_tty=lambda: True) == 0
    assert next(pending, None) is None
    return buf.getvalue()


class _Portal:
    """Answers each compose with the next outcome; an exception is raised."""

    def __init__(self, *outcomes: Exception | None) -> None:
        self.outcomes = list(outcomes)
        self.sent: list[dict] = []
        self.kinds: list[str] = []

    def __call__(self, action: dict) -> HermesMailControlResponse:
        self.kinds.append(action["kind"])
        if action["kind"] == "compose":
            self.sent.append(action)
            outcome = self.outcomes.pop(0)
            if outcome is not None:
                raise outcome
        return HermesMailControlResponse(view={"inboxes": [{"inboxId": "me@mail.test", "address": "me@mail.test"}]})


_TYPED = ["c", "frend@example.com", "Plans", "A long message", ""]


@pytest.mark.parametrize("failure", [
    HermesMailTimeoutError("Could not confirm"),
    HermesMailAuthError("Your Nous session expired."),
])
def test_compose_retry_resends_the_identical_message(monkeypatch, failure) -> None:
    portal = _Portal(failure, None)
    out = _run_menu(monkeypatch, [*_TYPED, "r", "q"], portal)
    first, second = portal.sent
    assert first == second
    assert first["text"] == "A long message"
    assert first["idempotencyKey"]
    assert "Message sent." in out
    # An unknown outcome also refreshes status once; nothing is resent without the person's answer.
    refreshes = 1 if isinstance(failure, HermesMailTimeoutError) else 0
    assert portal.kinds == ["status", "compose", *["status"] * refreshes, "compose"]


def test_compose_edit_keeps_every_other_field_and_is_a_new_message(monkeypatch) -> None:
    portal = _Portal(HermesMailApiError("invalid_request", "Bad recipient", status=400), None)
    typed = [*_TYPED[:-1], "2027-01-02T10:00:00Z"]
    _run_menu(monkeypatch, [*typed, "e", "friend@example.com", "", "", "-", "q"], portal)
    first, second = portal.sent
    assert first["mode"] == "schedule"
    assert second["to"] == ["friend@example.com"]
    assert (second["subject"], second["text"]) == ("Plans", "A long message")
    assert second["mode"] == "send"
    assert "sendAt" not in second
    assert second["idempotencyKey"] != first["idempotencyKey"]


def test_compose_cancel_stops_without_resending(monkeypatch) -> None:
    portal = _Portal(HermesMailApiError("invalid_request", "Bad recipient", status=400))
    _run_menu(monkeypatch, [*_TYPED, "c", "q"], portal)
    assert len(portal.sent) == 1
