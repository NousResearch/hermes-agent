"""Regression tests for the classic CLI editor using Enter's composer route."""
from __future__ import annotations

import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cli import HermesCLI


class _FakeBuffer:
    def __init__(self, text=""):
        self.text = text
        self.cursor_position = len(text)
        self.reset = MagicMock(side_effect=self._reset)
        self.task = MagicMock()
        self.open_in_editor = MagicMock(return_value=self.task)

    def _reset(self, append_to_history=False):
        self.text = ""


def _make(text="", *, running=True, images=(), busy="queue"):
    c = HermesCLI.__new__(HermesCLI)
    c._agent_running = running
    c._command_running = False
    c._pending_input = queue.Queue()
    c._interrupt_queue = queue.Queue()
    c._attached_images = list(images)
    c._backtrack_edit = None
    c._sudo_state = c._secret_state = c._approval_state = c._clarify_state = None
    c._slash_confirm_state = c._connection_state = None
    c._app = SimpleNamespace(current_buffer=_FakeBuffer(text), invalidate=MagicMock())
    c._should_exit = False
    c.config = {}
    c.busy_input_mode = busy
    c.agent = None
    c._inline_pastes = MagicMock()
    c._gateway_queue_store = lambda: None
    c._skip_paste_collapse = False
    c.process_command = MagicMock(return_value=True)
    c._run_plugin_command_beside_turn = MagicMock()
    c.handle_bang_shell = MagicMock(return_value=False)
    return c, c._app.current_buffer


def _save(c, buf):
    # Invoke the real Ctrl+G handler and the registered editor completion
    # callback (the external editor itself is mocked).
    c._tui_handle_open_in_editor(SimpleNamespace(current_buffer=buf))
    buf.open_in_editor.assert_called_once_with(validate_and_handle=False)
    callback = buf.task.add_done_callback.call_args.args[0]
    callback(buf.task)


@pytest.mark.parametrize("text", ["/compress", "/autoprune on", "!echo example", "/quick"])
@pytest.mark.parametrize("busy", ["queue", "steer", "interrupt"])
def test_non_inline_commands_wait_for_turn(text, busy):
    c, buf = _make(text, busy=busy)
    _save(c, buf)
    assert c._pending_input.get_nowait() == text
    assert c._interrupt_queue.empty()
    c.process_command.assert_not_called()
    c._run_plugin_command_beside_turn.assert_not_called()
    c.handle_bang_shell.assert_not_called()
    buf.reset.assert_called_once_with(append_to_history=True)


def test_stop_uses_existing_inline_route():
    c, buf = _make("/stop")
    _save(c, buf)
    c.process_command.assert_called_once_with("/stop")
    assert c._pending_input.empty()


def test_dispatch_plugin_uses_existing_inline_route(monkeypatch):
    from hermes_cli import gateway_plugin_commands

    monkeypatch.setattr(gateway_plugin_commands, "runs_mid_turn", lambda cli, name: name == "side-look")
    c, buf = _make("/side-look example")
    _save(c, buf)
    c._run_plugin_command_beside_turn.assert_called_once_with("/side-look example")
    c.process_command.assert_not_called()
    assert c._pending_input.empty()


@pytest.mark.parametrize("text", ["", "Describe image", "/stop"])
def test_attachment_payload_preserved(monkeypatch, text):
    c, buf = _make(text, busy="steer", images=["image-example"])
    c.agent = SimpleNamespace(steer=MagicMock())
    # Avoid writing the onboarding hint in a unit test.
    monkeypatch.setattr("agent.onboarding.is_seen", lambda *_args: True)
    _save(c, buf)
    assert c._pending_input.get_nowait() == (text, ["image-example"])
    assert c._attached_images == []
    c.process_command.assert_not_called()
    c.agent.steer.assert_not_called()
    buf.reset.assert_called_once_with(append_to_history=True)


def test_idle_prompt_queued():
    c, buf = _make("Explain vector databases.\nKeep it short.", running=False)
    _save(c, buf)
    assert c._pending_input.get_nowait() == "Explain vector databases.\nKeep it short."
    buf.reset.assert_called_once_with(append_to_history=True)


def test_running_interrupt_mode_uses_interrupt_queue(monkeypatch):
    c, buf = _make("interrupt this", busy="interrupt")
    monkeypatch.setattr("agent.onboarding.is_seen", lambda *_args: True)
    _save(c, buf)
    assert c._interrupt_queue.get_nowait() == "interrupt this"
    assert c._pending_input.empty()


def test_idle_slash_waits_in_normal_queue():
    c, buf = _make("/status", running=False)
    _save(c, buf)
    assert c._pending_input.get_nowait() == "/status"
    c.process_command.assert_not_called()


def test_disabled_auto_submit_leaves_draft():
    c, buf = _make("edited draft", running=False)
    c.config = {"display": {"editor_auto_submit": False}}
    c._tui_handle_open_in_editor(SimpleNamespace(current_buffer=buf))
    buf.open_in_editor.assert_called_once_with(validate_and_handle=False)
    buf.task.add_done_callback.assert_not_called()
    assert c._pending_input.empty()
    assert buf.text == "edited draft"


def test_stale_callback_while_modal_active_leaves_draft():
    c, buf = _make("draft", running=False)
    c._tui_handle_open_in_editor(SimpleNamespace(current_buffer=buf))
    c._approval_state = {"active": True}
    callback = buf.task.add_done_callback.call_args.args[0]
    callback(buf.task)
    assert c._pending_input.empty()
    assert buf.text == "draft"
    assert c._approval_state == {"active": True}


def test_stale_callback_with_different_buffer_leaves_draft():
    c, buf = _make("draft", running=False)
    c._tui_handle_open_in_editor(SimpleNamespace(current_buffer=buf))
    c._app.current_buffer = _FakeBuffer("other")
    callback = buf.task.add_done_callback.call_args.args[0]
    callback(buf.task)
    assert c._pending_input.empty()
    assert c._app.current_buffer.text == "other"
    assert buf.text == "draft"
