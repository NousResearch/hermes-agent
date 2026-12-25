"""OSC 7501 status leaves "blocked" as soon as a clarify panel is answered or cancelled.

Terminals that read the Program Status Protocol (e.g. Rex) show a pane that reported
``state=blocked`` as waiting on the user. Answering the clarify panel cleared ``_clarify_state``
without a repaint, so the pane stayed "blocked" until the turn ended. ``_paint_now`` is where
every modal change re-syncs the status (cli_terminal_mixin); the stub wires it the same way.
"""

import threading
import time

from cli import HermesCLI
from hermes_cli.cli_modal_mixin import ClarifyLine


def _make_cli_stub():
    cli = HermesCLI.__new__(HermesCLI)
    cli._clarify_state = None
    cli._clarify_freetext = False
    cli._clarify_multi_base = None
    cli._clarify_prefill = ""
    cli._clarify_deadline = None
    cli._clarify_line = ClarifyLine()
    cli._persist_prompt_summary = lambda *a, **k: None
    cli._ring_bell = lambda *a, **k: None
    # A turn is running while the agent asks.
    cli._agent_running = True
    cli._program_status_closed = False
    cli._program_status_last = None
    cli._program_turn_outcome = None
    cli.reports = []
    cli._report_program_status = lambda state, kind="", message="": cli.reports.append((state, kind, message))
    # Real _paint_now: repaint + _sync_program_status.
    cli._paint_now = cli._sync_program_status
    return cli


def _q(index, question, choices):
    return {"qid": f"q{index}", "question": question, "choices": list(choices),
            "choices_offered": list(choices), "multi_select": False}


def _start(cli, questions):
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("value", cli._clarify_callback(questions)),
                              daemon=True)
    thread.start()
    deadline = time.time() + 2
    # The panel installs its state, then paints (which reports "blocked").
    while (cli._clarify_state is None or not cli.reports) and time.time() < deadline:
        time.sleep(0.01)
    assert cli._clarify_state is not None and cli.reports
    return thread, result


def test_answering_every_question_reports_working_again():
    cli = _make_cli_stub()
    thread, result = _start(cli, [_q(0, "Color?", ["red", "blue"]), _q(1, "Size?", ["s", "l"])])
    assert cli.reports[-1] == ("blocked", "question", "Color?")

    state = cli._clarify_state
    cli._clarify_batch_enter(state)
    cli._clarify_batch_enter(state)
    thread.join(timeout=2)

    assert result["value"]["outcome"] == "submitted"
    assert cli.reports[-1] == ("working", "", ""), cli.reports


def test_single_question_answer_reports_working_again():
    cli = _make_cli_stub()
    thread, result = _start(cli, [_q(0, "Proceed?", ["yes", "no"])])
    cli._clarify_batch_enter(cli._clarify_state)
    thread.join(timeout=2)

    assert result["value"]["outcome"] == "submitted"
    assert cli.reports[-1] == ("working", "", "")


def test_cancel_reports_working_again():
    cli = _make_cli_stub()
    thread, result = _start(cli, [_q(0, "Proceed?", ["yes", "no"])])
    # What the interrupt handler does: answer None, drop the state, no repaint.
    state = cli._clarify_state
    cli._clarify_state = None
    state["response_queue"].put(None)
    thread.join(timeout=2)

    assert result["value"]["outcome"] == "cancelled"
    assert cli.reports[-1] == ("working", "", "")
