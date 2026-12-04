"""A key that lands as an approval card first renders must not allow the command (it was typed for the
composer). The arming clock starts when the panel first renders; until CONFIRM_ARM_SECONDS later only
deny answers. A fake clock drives both sides of the boundary.
"""
import queue
from types import SimpleNamespace

import pytest

from hermes_cli import cli_modal_mixin
from hermes_cli.cli_modal_mixin import CONFIRM_ARM_SECONDS
from tests.hermes_cli.test_cli_approval_ui import _make_cli_stub


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cli_modal_mixin, "_time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


def _approval(cli):
    cli._approval_state = {"command": "dd if=/dev/zero of=x", "description": "disk copy",
                           "choices": ["once", "session", "always", "deny"], "selected": 0,
                           "response_queue": queue.Queue()}
    return cli._approval_state["response_queue"]


def test_approval_allow_keys_wait_for_the_card_to_be_on_screen(clock):
    cli = _make_cli_stub()
    answers = _approval(cli)
    cli._handle_approval_selection()  # Enter before the panel ever rendered (a held redraw)
    cli._shown_modal_state("_approval_state")  # first frame
    clock[0] += CONFIRM_ARM_SECONDS - 0.01
    cli._handle_approval_selection()  # the in-flight Enter on the highlighted "once"
    cli._handle_approval_selection(1)  # an in-flight "2" (session)
    assert answers.empty() and cli._approval_state is not None

    cli._handle_approval_selection(3)  # deny is never held back
    assert answers.get_nowait() == "deny"

    answers = _approval(cli)
    cli._shown_modal_state("_approval_state")
    clock[0] += CONFIRM_ARM_SECONDS
    cli._handle_approval_selection()
    assert answers.get_nowait() == "once"

