"""A key that lands as a confirm card paints must not answer it (it was typed for the composer).

Only deny/cancel may answer inside ``CONFIRM_ARM_SECONDS``; after that every choice works as before.
"""
import queue
import time

from hermes_cli.cli_modal_mixin import CONFIRM_ARM_SECONDS
from tests.hermes_cli.test_cli_approval_ui import _make_cli_stub


def _approval(cli, shown_at):
    cli._approval_state = {"command": "dd if=/dev/zero of=x", "description": "disk copy",
                           "choices": ["once", "session", "always", "deny"], "selected": 0,
                           "response_queue": queue.Queue(), "shown_at": shown_at}
    return cli._approval_state["response_queue"]


def test_approval_ignores_allow_keys_until_the_card_has_been_shown():
    cli = _make_cli_stub()
    answers = _approval(cli, time.monotonic())
    cli._handle_approval_selection()  # the in-flight Enter on the highlighted "once"
    cli._handle_approval_selection(1)  # an in-flight "2" (session)
    assert answers.empty() and cli._approval_state is not None

    cli._handle_approval_selection(3)  # deny is never held back
    assert answers.get_nowait() == "deny"

    answers = _approval(cli, time.monotonic() - CONFIRM_ARM_SECONDS)
    cli._handle_approval_selection()
    assert answers.get_nowait() == "once"


def test_slash_confirm_holds_early_confirm_but_not_cancel():
    cli = _make_cli_stub()
    for value, shown_at, expected in (("confirm", time.monotonic(), None), ("cancel", time.monotonic(), "cancel"),
                                      ("confirm", time.monotonic() - CONFIRM_ARM_SECONDS, "confirm")):
        answers = queue.Queue()
        cli._slash_confirm_state = {"choices": [], "selected": 0, "response_queue": answers, "shown_at": shown_at}
        cli._submit_slash_confirm_response(value)
        assert (answers.get_nowait() if not answers.empty() else None) == expected
