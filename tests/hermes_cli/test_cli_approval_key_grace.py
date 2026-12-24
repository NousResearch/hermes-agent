"""An approval panel that was just drawn ignores keys that would approve it."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from cli import HermesCLI
from hermes_cli import cli_modal_mixin


def test_approving_keys_wait_from_the_first_draw_but_deny_never_does(monkeypatch):
    """The window opens when the panel is first drawn, not when the request arrives: a redraw held by a
    resize must not use it up. The clock is driven by hand, so no runner speed decides the result."""
    clock = [100.0]
    monkeypatch.setattr(cli_modal_mixin, "_time", SimpleNamespace(monotonic=lambda: clock[0]))
    event = SimpleNamespace(app=SimpleNamespace(invalidate=MagicMock()))
    cli = HermesCLI.__new__(HermesCLI)
    cli._approval_lock = threading.Lock()
    cli._approval_state, cli._approval_deadline = None, 0
    cli._invalidate = cli._paint_now = cli._ring_bell = cli._persist_prompt_summary = MagicMock()

    def ask():
        answers = []
        worker = threading.Thread(
            target=lambda: answers.append(cli._approval_callback("rm -rf build/", "delete")), daemon=True)
        worker.start()
        give_up = time.monotonic() + 30
        while cli._approval_state is None and time.monotonic() < give_up:
            time.sleep(0.01)
        return cli._approval_state, worker, answers

    state, worker, answers = ask()
    clock[0] += 10  # requested long ago, still not on screen
    cli._handle_approval_selection()
    assert cli._approval_state is state

    cli._get_approval_display_fragments()  # first draw
    clock[0] += 0.4
    cli._get_approval_display_fragments()  # a repaint does not restart the window
    cli._handle_approval_selection()
    cli._tui_make_approval_number_handler(2)(event)
    assert cli._approval_state is state and state["selected"] == 0  # no answer, highlight unmoved

    clock[0] += 0.2
    cli._handle_approval_selection()
    worker.join(30)
    assert answers == ["once"]

    state, worker, answers = ask()
    cli._tui_make_approval_number_handler(state["choices"].index("deny"))(event)
    worker.join(30)
    assert answers == ["deny"]
