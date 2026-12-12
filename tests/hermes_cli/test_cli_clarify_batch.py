"""Batch (multi-question) clarify panel state machine — CLI side.

Drives ``_clarify_callback`` with a ``questions`` list on a background
thread (the way the agent thread calls it) and simulates the keybinding
handlers by calling the same helper methods they call
(``_clarify_batch_set_active`` for Tab, ``_clarify_batch_enter`` for
Enter, ``_clarify_batch_lock`` for the freetext submit path). No real
terminal needed — mirrors tests/hermes_cli/test_cli_approval_ui.py.
"""

import json
import queue
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from cli import HermesCLI
from hermes_cli import terminal_notify
from hermes_cli.cli_modal_mixin import ClarifyLine
from agent.i18n import t
from tests.waiting import wait_until


def _make_cli_stub():
    cli = HermesCLI.__new__(HermesCLI)
    cli._clarify_state = None
    cli._clarify_freetext = False
    cli._clarify_multi_base = None
    cli._clarify_prefill = ""
    cli._clarify_deadline = None
    cli._clarify_line = ClarifyLine()
    cli._paint_now = MagicMock()
    cli._persist_prompt_summary = MagicMock()
    return cli


def _q(index, question, choices=None, multi_select=False):
    """One normalized batch entry, shaped like _normalize_questions output."""
    return {
        "qid": f"q{index}",
        "question": question,
        "choices": list(choices) if choices else None,
        "choices_offered": list(choices) if choices else None,
        "multi_select": bool(multi_select) and bool(choices),
    }


def _start_batch(cli, questions):
    """Run the batch callback on a thread; wait for the panel state."""
    result = {}

    def _run():
        result["value"] = cli._clarify_callback(questions)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    deadline = time.time() + 2
    while cli._clarify_state is None and time.time() < deadline:
        time.sleep(0.01)
    assert cli._clarify_state is not None
    return thread, result


@pytest.fixture
def program_status_cli(monkeypatch):
    """Keep the real answer/status paths, capturing only the terminal write boundary."""
    cli = _make_cli_stub()
    cli.program_status_enabled = True
    cli._agent_running = True
    written = []
    monkeypatch.setattr(terminal_notify, "write_tty", written.append)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    return cli, written


@pytest.mark.parametrize("mode", ["choice", "text", "multi", "skip"])
def test_last_clarify_answer_reports_working_without_a_repaint(program_status_cli, mode):
    """The answer handler must clear blocked before another repaint or turn completion."""
    cli, written = program_status_cli
    state = {
        "questions": [_q(0, "Color?", None if mode == "text" else ["red", "blue"],
                         multi_select=mode == "multi")],
        "answers": {},
        "response_queue": queue.Queue(),
    }
    cli._clarify_state = state
    cli._clarify_batch_set_active(state, 0)
    cli._sync_program_status()
    assert "state=blocked:app=hermes:kind=question:" in written[-1]

    if mode == "multi":
        state["selected_indices"].update({0, 1})
    if mode in {"choice", "multi"}:
        cli._clarify_batch_enter(state)
    else:
        cli._clarify_batch_lock(state, "teal" if mode == "text" else None)

    expected = {"choice": "red", "text": "teal", "multi": '["red", "blue"]', "skip": None}
    assert state["response_queue"].get_nowait() == {"q0": expected[mode]}
    assert cli._clarify_state is None
    assert cli._agent_running is True
    assert written[-1] == "\x1b]7501;state=working:app=hermes\x1b\\"
    assert len(written) == 2
    cli._sync_program_status()  # A later paint must not duplicate the transition.
    assert len(written) == 2


def test_clarify_stays_blocked_until_every_question_is_answered(program_status_cli):
    cli, written = program_status_cli
    state = {
        "questions": [_q(0, "Color?", ["red", "blue"]), _q(1, "Size?", ["small", "large"])],
        "answers": {},
        "response_queue": queue.Queue(),
    }
    cli._clarify_state = state
    cli._clarify_batch_set_active(state, 0)
    cli._sync_program_status()

    cli._clarify_batch_enter(state)
    assert cli._clarify_state is state
    assert state["active"] == 1
    assert state["response_queue"].empty()
    assert all("state=blocked:" in seq for seq in written)

    cli._clarify_batch_enter(state)
    assert state["response_queue"].get_nowait() == {"q0": "red", "q1": "small"}
    assert cli._clarify_state is None
    assert written[-1] == "\x1b]7501;state=working:app=hermes\x1b\\"


class TestClarifyBatchPanel:
    def test_all_locked_returns_answers_dict_keyed_by_qid(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Color?", ["red", "blue"]),
            _q(1, "Size?", ["small", "large"]),
        ]
        thread, result = _start_batch(cli, questions)
        state = cli._clarify_state

        assert state["active"] == 0
        assert state["choices"] == ["red", "blue"]

        # Enter locks the active question's highlighted choice, then the
        # cursor advances to the next unanswered question.
        cli._clarify_batch_enter(state)
        assert state["answers"] == {"q0": "red"}
        assert state["active"] == 1

        state["selected"] = 1
        cli._clarify_batch_enter(state)

        thread.join(timeout=2)
        assert result["value"] == {"answers": {"q0": "red", "q1": "large"}, "outcome": "submitted"}
        assert cli._clarify_state is None

    def test_any_order_answering_via_tab_cycle(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "First?", ["a", "b"]),
            _q(1, "Second?", ["c", "d"]),
            _q(2, "Third?", ["e", "f"]),
        ]
        thread, result = _start_batch(cli, questions)
        state = cli._clarify_state

        # Tab twice: q0 -> q1 -> q2 (what the tab keybinding does).
        cli._clarify_batch_set_active(state, (state["active"] + 1) % 3)
        cli._clarify_batch_set_active(state, (state["active"] + 1) % 3)
        assert state["active"] == 2

        cli._clarify_batch_enter(state)  # lock q2 = "e"
        # Advance wraps to the next unanswered question (q0).
        assert state["active"] == 0

        state["selected"] = 1
        cli._clarify_batch_enter(state)  # lock q0 = "b"
        assert state["active"] == 1

        cli._clarify_batch_enter(state)  # lock q1 = "c"

        thread.join(timeout=2)
        assert result["value"] == {
            "answers": {"q0": "b", "q1": "c", "q2": "e"}, "outcome": "submitted"
        }

    def test_reanswer_overwrites_before_completion(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Approach?", ["quick", "thorough"]),
            _q(1, "Scope?", ["narrow", "wide"]),
        ]
        thread, result = _start_batch(cli, questions)
        state = cli._clarify_state

        cli._clarify_batch_enter(state)  # lock q0 = "quick"
        assert state["answers"]["q0"] == "quick"
        assert state["active"] == 1

        # Tab back to the answered question and change the answer.
        cli._clarify_batch_set_active(state, 0)
        state["selected"] = 1
        cli._clarify_batch_enter(state)  # overwrite q0 = "thorough"
        assert state["answers"]["q0"] == "thorough"
        # Advance lands on the still-unanswered q1.
        assert state["active"] == 1

        cli._clarify_batch_enter(state)  # lock q1 = "narrow"

        thread.join(timeout=2)
        assert result["value"] == {
            "answers": {"q0": "thorough", "q1": "narrow"}, "outcome": "submitted"
        }

    def test_timeout_returns_partials_with_timed_out_outcome(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Answered?", ["yes", "no"]),
            _q(1, "Never answered?", ["x", "y"]),
        ]
        with patch(
            "approval.clarify_gateway.resolve_clarify_timeout", return_value=1
        ):
            thread, result = _start_batch(cli, questions)
            state = cli._clarify_state
            cli._clarify_batch_enter(state)  # lock q0 only
            thread.join(timeout=5)

        assert not thread.is_alive()
        assert result["value"] == {"answers": {"q0": "yes"}, "outcome": "timed_out"}
        assert cli._clarify_state is None

    def test_multi_select_lock_produces_json_array_string(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Toppings?", ["ham", "olives", "basil"], multi_select=True),
        ]
        thread, result = _start_batch(cli, questions)
        state = cli._clarify_state

        assert state["multi_select"] is True
        state["selected_indices"].update({0, 2})
        cli._clarify_batch_enter(state)

        thread.join(timeout=2)
        answer = result["value"]["answers"]["q0"]
        assert isinstance(answer, str)
        assert json.loads(answer) == ["ham", "basil"]

    def test_open_ended_question_locks_typed_answer(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Anything else?"),
            _q(1, "Pick one", ["a", "b"]),
        ]
        thread, result = _start_batch(cli, questions)
        state = cli._clarify_state

        # Open-ended active question drops straight into freetext.
        assert cli._clarify_freetext is True
        # The Enter freetext submit path locks the typed text.
        cli._clarify_freetext = False
        cli._clarify_batch_lock(state, "custom words")
        assert state["active"] == 1

        cli._clarify_batch_enter(state)

        thread.join(timeout=2)
        assert result["value"] == {
            "answers": {"q0": "custom words", "q1": "a"}, "outcome": "submitted"
        }

    def test_locked_question_persists_scrollback_summary(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Color?", ["red", "blue"]),
            _q(1, "Size?", ["small", "large"]),
        ]
        thread, _result = _start_batch(cli, questions)
        state = cli._clarify_state

        cli._clarify_batch_enter(state)
        cli._clarify_batch_enter(state)
        thread.join(timeout=2)

        calls = cli._persist_prompt_summary.call_args_list
        assert len(calls) == 2
        assert calls[0].args == ("?", "Clarify", "Color?", "red")
        assert calls[1].args == ("?", "Clarify", "Size?", "small")

    def test_connection_callback_masks_secret_and_submits_env(self):
        cli = _make_cli_stub()
        cli._connection_state = None
        cli._capture_modal_input_snapshot = MagicMock()
        cli._restore_modal_input_snapshot = MagicMock()
        cli._ring_bell = MagicMock()
        sent = threading.Event()
        cli.agent = MagicMock()
        cli.agent.connection_respond.side_effect = lambda *a: sent.set()
        payload = {
            "op_id": "op",
            "seq": 1,
            "targets": [{
                "name": "asana",
                "state": "pending",
                "instructions": "Use an Asana app.",
                "required_env": [
                    {"name": "CLIENT_ID", "prompt": "Client ID", "required": True, "default": "default-id"},
                    {"name": "CLIENT_SECRET", "prompt": "Client secret", "required": True, "secret": True},
                ],
            }],
        }
        cli._connection_callback(payload)
        state = cli._connection_state
        state["drafts"]["asana"]["CLIENT_SECRET"] = "never-render-this"
        assert "never-render-this" not in "\n".join(cli._connection_render_lines())
        assert f"Client secret*: {t('cli.connect.secret_set')}" in cli._connection_render_lines()
        cli._connection_answer(approve=True)
        assert sent.wait(2)

        # The answer goes to the gateway's operation, not an in-process one.
        assert cli.agent.connection_respond.call_args.args == ("op", {"targets": [{
            "name": "asana",
            "status": "approved",
            "env": {"CLIENT_ID": "default-id", "CLIENT_SECRET": "never-render-this"},
        }]})
        # The gateway's settling connection.update closes the card.
        cli._connection_on_change({"op_id": "op", "seq": 2, "settled": True, "targets": []})
        assert cli._connection_state is None


    def test_connection_card_opens_on_the_unfinished_app_and_a_reopen_keeps_its_draft(self):
        cli = _make_cli_stub()
        cli._connection_state = None
        cli._capture_modal_input_snapshot = MagicMock()
        cli._restore_modal_input_snapshot = MagicMock()
        cli._ring_bell = MagicMock()
        form = [{"name": "TOKEN", "prompt": "Token", "required": True}]
        payload = {"op_id": "op", "seq": 4, "targets": [
            {"name": "linear", "state": "connected"},
            {"name": "asana", "state": "pending", "required_env": form},
        ]}
        cli._connection_callback(payload)
        assert cli._connection_state["target"]["name"] == "asana"
        cli._connection_state["drafts"]["asana"]["TOKEN"] = "typed-not-sent"
        cli._connection_callback(dict(payload))  # a replay-gap recovery re-sends the same snapshot
        assert cli._connection_state["target"]["name"] == "asana"
        assert cli._connection_state["drafts"]["asana"]["TOKEN"] == "typed-not-sent"
        cli._connection_sync_input_buffer = MagicMock()
        cli._connection_callback({**payload, "seq": 5})  # ...or a newer one, the form still open
        assert cli._connection_state["phase"] == "form"
        assert cli._connection_state["drafts"]["asana"]["TOKEN"] == "typed-not-sent"
        cli._connection_sync_input_buffer.assert_not_called()
        assert cli._capture_modal_input_snapshot.call_count == 1

    def test_connection_card_renders_mcp_launch_diff_and_action_verb(self):
        cli = _make_cli_stub()
        cli._connection_state = None
        cli._capture_modal_input_snapshot = MagicMock()
        cli._restore_modal_input_snapshot = MagicMock()
        cli._ring_bell = MagicMock()
        cli._connection_callback({
            "op_id": "op-mcp",
            "seq": 1,
            "targets": [{
                "name": "demo",
                "action": "install",
                "update": True,
                "state": "pending",
                "launch": {
                    "kind": "remote",
                    "target": "https://new.example/mcp",
                    "previous_target": "https://old.example/mcp",
                },
            }],
        })
        lines = cli._connection_render_lines()
        assert "Connects to: https://new.example/mcp" in lines
        assert "Previously: https://old.example/mcp" in lines
        assert lines[-1].startswith("Update    ")

        cli._connection_callback({
            "op_id": "op-rm",
            "seq": 1,
            "targets": [{"name": "demo", "action": "remove", "state": "pending"}],
        })
        assert cli._connection_render_lines()[-1].startswith("Remove    ")


class TestClarifyBatchNavigation:
    """Shift-Tab, answer restore on re-visit, and Other edit-prefill."""

    def test_backward_navigation_wraps(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Color?", ["red", "blue"]),
            _q(1, "Size?", ["small", "large"]),
            _q(2, "Speed?", ["slow", "fast"]),
        ]
        thread, _result = _start_batch(cli, questions)
        state = cli._clarify_state

        # Shift-Tab from question 0 wraps to the last question.
        cli._clarify_batch_set_active(state, (state["active"] - 1) % 3)
        assert state["active"] == 2
        cli._clarify_batch_set_active(state, (state["active"] - 1) % 3)
        assert state["active"] == 1

        state["response_queue"].put(None)
        thread.join(timeout=2)

    def test_revisit_choice_answer_restores_cursor(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Color?", ["red", "blue"]),
            _q(1, "Size?", ["small", "large"]),
        ]
        thread, _result = _start_batch(cli, questions)
        state = cli._clarify_state

        # Lock "blue" (index 1) on q0; the cursor advances to q1.
        state["selected"] = 1
        cli._clarify_batch_enter(state)
        assert state["active"] == 1

        # Tab back to q0: the cursor sits on the earlier answer, not row 0.
        cli._clarify_batch_set_active(state, 0)
        assert state["selected"] == 1

        state["response_queue"].put(None)
        thread.join(timeout=2)

    def test_revisit_other_answer_highlights_other_and_prefills_edit(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Color?", ["red", "blue"]),
            _q(1, "Size?", ["small", "large"]),
        ]
        thread, _result = _start_batch(cli, questions)
        state = cli._clarify_state

        # Answer q0 via Other: select the Other row, then the freetext
        # submit path locks the typed text with its meta.
        state["selected"] = 2
        cli._clarify_batch_enter(state)
        assert cli._clarify_freetext is True
        cli._clarify_freetext = False
        cli._clarify_batch_lock(
            state, "chartreuse", meta={"kind": "other", "other_text": "chartreuse"}
        )
        assert state["active"] == 1

        # Tab back to q0: the cursor highlights the Other row.
        cli._clarify_batch_set_active(state, 0)
        assert state["selected"] == 2

        # Enter on the answered Other switches to freetext and prefills the
        # earlier text for editing.
        cli._clarify_batch_enter(state)
        assert cli._clarify_freetext is True
        assert cli._clarify_prefill == "chartreuse"

        state["response_queue"].put(None)
        thread.join(timeout=2)

    def test_reanswer_overwrites_and_updates_meta(self):
        cli = _make_cli_stub()
        questions = [
            _q(0, "Color?", ["red", "blue"]),
            _q(1, "Size?", ["small", "large"]),
        ]
        thread, result = _start_batch(cli, questions)
        state = cli._clarify_state

        # First answer via Other.
        cli._clarify_batch_lock(
            state, "teal", meta={"kind": "other", "other_text": "teal"}
        )
        # Re-visit and overwrite with a plain choice.
        cli._clarify_batch_set_active(state, 0)
        assert state["selected"] == 2
        state["selected"] = 0
        cli._clarify_batch_enter(state)
        assert state["answers"]["q0"] == "red"
        assert state["answer_meta"]["q0"] == {"kind": "choice"}

        # Finish q1 so the batch resolves with the overwritten answer.
        cli._clarify_batch_set_active(state, 1)
        cli._clarify_batch_enter(state)
        thread.join(timeout=2)
        assert result["value"] == {"answers": {"q0": "red", "q1": "small"}, "outcome": "submitted"}



class TestClarifyBellOnPrompt:
    """display.bell_on_prompt rings BEL when a clarify modal opens; off is silent."""

    @staticmethod
    def _run_clarify(bell_on_prompt):
        import io

        cli = _make_cli_stub()
        cli.bell_on_prompt = bell_on_prompt
        out = io.StringIO()
        with patch("cli.sys.stdout", out), patch(
            "approval.clarify_gateway.resolve_clarify_timeout", return_value=60
        ):
            thread = threading.Thread(
                target=cli._clarify_callback, args=([_q(0, "Color?", ["red", "blue"])],), daemon=True
            )
            thread.start()
            deadline = time.time() + 2
            while cli._clarify_state is None and time.time() < deadline:
                time.sleep(0.01)
            assert cli._clarify_state is not None
            cli._clarify_state["response_queue"].put(None)
            thread.join(timeout=2)
        return out.getvalue()

    def test_bell_on_prompt_rings_and_off_is_silent(self):
        assert "\a" in self._run_clarify(True)
        assert "\a" not in self._run_clarify(False)



def _ask_on_thread(cli, questions):
    result = {}
    thread = threading.Thread(target=lambda: result.update(cli._clarify_callback(questions)), daemon=True)
    thread.start()
    return thread, result


def _second_asked(cli):
    """The second asker reached the panel: queued behind the first, or (the bug) painted over it."""
    return len(cli._clarify_line._line) == 2 or cli._clarify_state["question"] != "Plugin pick?"


class TestConcurrentAskers:
    """A plugin command running beside the turn (``ctx.ask_choice``) and the turn's clarify tool can ask at
    once: the panel shows them one at a time, in the order they asked, and each gets its own answer."""

    def test_two_askers_are_answered_in_order(self):
        cli = _make_cli_stub()
        first, first_result = _ask_on_thread(cli, [_q(0, "Plugin pick?", ["a", "b"])])
        wait_until(lambda: cli._clarify_state is not None)
        second, second_result = _ask_on_thread(cli, [_q(0, "Turn pick?", ["x", "y"])])
        wait_until(lambda: _second_asked(cli))
        assert cli._clarify_state["question"] == "Plugin pick?"
        cli._clarify_batch_enter(cli._clarify_state)
        first.join(2)
        wait_until(lambda: cli._clarify_state is not None and cli._clarify_state["question"] == "Turn pick?")
        cli._clarify_state["selected"] = 1
        cli._clarify_batch_enter(cli._clarify_state)
        second.join(2)
        assert first_result == {"answers": {"q0": "a"}, "outcome": "submitted"}
        assert second_result == {"answers": {"q0": "y"}, "outcome": "submitted"}

    def test_withdrawing_the_waiting_question_leaves_the_shown_one_open(self):
        cli = _make_cli_stub()
        first, first_result = _ask_on_thread(cli, [_q(0, "Plugin pick?", ["a", "b"])])
        wait_until(lambda: cli._clarify_state is not None)
        second, second_result = _ask_on_thread(cli, [_q(0, "Turn pick?", ["x", "y"])])
        wait_until(lambda: _second_asked(cli))
        cli._withdraw_gateway_modal("clarify", owner=second.ident)  # another viewer answered the turn's
        second.join(2)
        assert second_result == {"answers": {}, "outcome": "cancelled"}
        assert cli._clarify_state["question"] == "Plugin pick?"
        cli._clarify_batch_enter(cli._clarify_state)
        first.join(2)
        assert first_result == {"answers": {"q0": "a"}, "outcome": "submitted"}

    def test_a_question_withdrawn_at_the_handoff_never_opens(self, monkeypatch):
        """The plugin's question is answered, the turn's becomes first in line, and the withdrawal lands
        before the turn's thread puts its panel up: the question returns cancelled and never opens."""
        from approval import clarify_gateway
        handed, go = threading.Event(), threading.Event()
        timeouts = iter([60, 3])

        def _timeout(_cfg):
            value = next(timeouts)
            if value == 3:  # the turn's thread: past enter(), before its panel is up
                handed.set()
                go.wait(10)
            return value
        monkeypatch.setattr(clarify_gateway, "resolve_clarify_timeout", _timeout)
        cli = _make_cli_stub()
        first, first_result = _ask_on_thread(cli, [_q(0, "Plugin pick?", ["a", "b"])])
        wait_until(lambda: cli._clarify_state is not None)
        second, second_result = _ask_on_thread(cli, [_q(0, "Turn pick?", ["x", "y"])])
        wait_until(lambda: _second_asked(cli))
        cli._clarify_batch_enter(cli._clarify_state)
        first.join(2)
        assert first_result == {"answers": {"q0": "a"}, "outcome": "submitted"}
        assert handed.wait(5)
        cli._withdraw_gateway_modal("clarify", owner=second.ident)  # another viewer answered the turn's
        go.set()
        second.join(10)
        assert second_result == {"answers": {}, "outcome": "cancelled"}
        assert cli._clarify_state is None


class TestConnectionLayout:
    def test_wraps_long_launch_lines_and_hides_on_remove_and_connected(self):
        from hermes_cli.cli_modal_mixin import CONNECTION_MAX_LAUNCH_ROWS, connection_page_launch, connection_render_layout

        long_cmd = "npx -y @scope/server " + " ".join(f"--flag-{i}=value{i}" for i in range(24))
        state: dict = {
            "phase": "form",
            "fields": [{"name": "API_KEY", "prompt": "API key", "required": True, "type": "secret"}],
            "drafts": {"demo": {}},
            "field_index": 0,
            "selected": 0,
            "target": {
                "name": "demo",
                "action": "install",
                "update": True,
                "launch": {"kind": "stdio", "target": long_cmd, "previous_target": "npx -y @scope/old"},
            },
        }
        lines, field_offset = connection_render_layout(state)
        assert lines[0] == "Update demo"
        assert field_offset == CONNECTION_MAX_LAUNCH_ROWS + 1
        assert all(len(row) <= 72 for row in lines[1 : 1 + field_offset])
        assert "PgUp/PgDn" in lines[field_offset]
        assert lines[1 + field_offset].startswith("API key*:")

        assert connection_page_launch(state, CONNECTION_MAX_LAUNCH_ROWS) is True
        paged_lines, paged_offset = connection_render_layout(state)
        assert paged_lines[1 + paged_offset].startswith("API key*:")
        assert any("Previously: npx -y @scope/old" in row for row in paged_lines)

        state["phase"] = "connected"
        connected_lines, _ = connection_render_layout(state)
        assert not any("Runs:" in row or "Previously:" in row for row in connected_lines)

        state["phase"] = "form"
        state["target"] = {
            "name": "demo",
            "action": "remove",
            "launch": {"kind": "remote", "target": "https://example.com/mcp"},
        }
        remove_lines, _ = connection_render_layout(state)
        assert remove_lines[0] == "Remove demo"
        assert not any("Connects to:" in row for row in remove_lines)
