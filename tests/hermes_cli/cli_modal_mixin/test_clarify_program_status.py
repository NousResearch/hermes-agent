"""After a clarify question is answered mid-turn, OSC 7501 status must return to `working`."""
import threading
import time
from unittest.mock import MagicMock

from cli import HermesCLI
from hermes_cli.cli_modal_mixin import ClarifyLine


def _cli():
    cli = HermesCLI.__new__(HermesCLI)
    cli._clarify_state = None
    cli._clarify_freetext = False
    cli._clarify_multi_base = None
    cli._clarify_prefill = ""
    cli._clarify_deadline = None
    cli._clarify_line = ClarifyLine()
    cli._persist_prompt_summary = MagicMock()
    cli._ring_bell = MagicMock()
    for attr in ("_approval_state", "_slash_confirm_state", "_sudo_state", "_secret_state", "_connection_state"):
        setattr(cli, attr, None)
    cli._agent_running = True          # a turn is in progress
    cli._program_status_closed = False
    cli._program_status_last = None
    cli._program_turn_outcome = None
    cli.reports = []
    cli._report_program_status = lambda state, kind="", message="": cli.reports.append(state)
    cli._paint_now = cli._sync_program_status  # the real _paint_now syncs status first
    return cli


def _ask(cli, questions):
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("v", cli._clarify_callback(questions)), daemon=True)
    th.start()
    deadline = time.time() + 2
    while not cli.reports and time.time() < deadline:
        time.sleep(0.01)
    assert cli._clarify_state is not None
    assert cli.reports[-1] == "blocked"
    return th, out


def _q(i, text, choices=None):
    return {"qid": f"q{i}", "question": text, "choices": choices, "choices_offered": choices, "multi_select": False}


def test_choice_answer_reports_working_again():
    cli = _cli()
    th, out = _ask(cli, [_q(0, "Keep the originals?", ["keep", "delete"])])
    cli._clarify_batch_enter(cli._clarify_state)
    th.join(timeout=2)
    assert out["v"]["outcome"] == "submitted"
    assert cli.reports[-1] == "working", cli.reports


def test_freetext_answer_reports_working_again():
    cli = _cli()
    th, out = _ask(cli, [_q(0, "What should happen to them?")])
    cli._clarify_batch_lock(cli._clarify_state, "archive them", meta={"kind": "text"})
    th.join(timeout=2)
    assert out["v"]["outcome"] == "submitted"
    assert cli.reports[-1] == "working", cli.reports
