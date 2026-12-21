"""display.cli_idle_exit_seconds: the classic CLI leaves an abandoned prompt cleanly.

The idle clock lives at the prompt: it starts when the prompt is live, resets on every
keypress/text change/finished turn, and never fires while a turn, slash command, queued
input, voice capture or background work is active. Exiting uses the /exit flag so the
normal shutdown path prints the resume hint and keeps the session in state.db.
"""
from __future__ import annotations

import queue
from types import SimpleNamespace

import pytest

from hermes_cli.cli_idle_exit import idle_exit_seconds
from hermes_cli.cli_tui_runtime_mixin import CLITuiRuntimeMixin

CFG = {"display": {"cli_idle_exit_seconds": 60}}


class _Cli(CLITuiRuntimeMixin):
    def __init__(self, config=None, *, now=100.0):
        self.config = config if config is not None else {}
        self._should_exit = False
        self._agent_running = False
        self._command_running = False
        self._pending_input = queue.Queue()
        self._interrupt_queue = queue.Queue()
        self._cli_last_activity_at = now
        self._background_work = False
        self._check_config_mcp_changes = lambda: None
        self._app = SimpleNamespace(is_running=True, exit_calls=0, exit=self._exit_app)

    def _exit_app(self):
        self._app.exit_calls += 1

    def _cli_idle_has_background_work(self):
        return self._background_work


class _RealBackgroundCli(_Cli):
    _cli_idle_has_background_work = CLITuiRuntimeMixin._cli_idle_has_background_work


def test_idle_exit_seconds_parses_positive_numbers_and_disables_bad_values():
    assert idle_exit_seconds({"display": {"cli_idle_exit_seconds": 3600}}) == 3600.0
    assert idle_exit_seconds({"display": {"cli_idle_exit_seconds": 1.5}}) == 1.5
    assert idle_exit_seconds({"display": {"cli_idle_exit_seconds": "45"}}) == 45.0
    for bad in (None, {}, {"display": None}, {"display": {}},
                {"display": {"cli_idle_exit_seconds": 0}},
                {"display": {"cli_idle_exit_seconds": -5}},
                {"display": {"cli_idle_exit_seconds": True}},
                {"display": {"cli_idle_exit_seconds": "nope"}},
                {"display": {"cli_idle_exit_seconds": float("nan")}},
                {"display": {"cli_idle_exit_seconds": float("inf")}}):
        assert idle_exit_seconds(bad) == 0.0


def test_config_default_is_disabled():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    assert DEFAULT_CONFIG["display"]["cli_idle_exit_seconds"] == 0


def test_disabled_key_never_exits():
    cli = _Cli({}, now=0)
    assert cli._tui_check_cli_idle_exit(now=10_000) is False
    assert cli._should_exit is False
    assert cli._app.exit_calls == 0


def test_exits_at_limit_and_calls_app_exit_once():
    cli = _Cli(CFG, now=100)
    assert cli._tui_check_cli_idle_exit(now=159.9) is False
    assert cli._should_exit is False
    assert cli._tui_check_cli_idle_exit(now=160) is True
    assert cli._should_exit is True
    assert cli._app.exit_calls == 1
    assert cli._tui_check_cli_idle_exit(now=500) is False
    assert cli._app.exit_calls == 1


def test_activity_resets_the_window():
    cli = _Cli(CFG, now=100)
    cli._cli_note_activity(now=150.0)
    assert cli._tui_check_cli_idle_exit(now=205.0) is False
    assert cli._tui_check_cli_idle_exit(now=210.0) is True


def test_after_key_press_stamps_the_activity_clock(monkeypatch):
    import hermes_cli.cli_tui_runtime_mixin as runtime
    monkeypatch.setattr(runtime.time, "monotonic", lambda: 500.0)
    cli = _Cli(CFG, now=0)
    cli._cli_after_key_press(None)
    assert cli._cli_last_activity_at == 500.0


def test_text_change_stamps_the_activity_clock(monkeypatch):
    from prompt_toolkit.buffer import Buffer
    from cli import HermesCLI
    monkeypatch.setattr("hermes_cli.cli_tui_mixin.time.monotonic", lambda: 777.0)
    shell = object.__new__(HermesCLI)
    shell._tui_enter_overlay = lambda event: False
    shell._tui_multiline_shortcuts = False
    shell._attached_images = []
    shell._agent_running = False
    shell._pending_input = queue.Queue()
    shell._tui_enter_inline_command = lambda *a, **k: False
    shell._inline_pastes = lambda buffer: None
    shell._tui_paste_counter = 0
    shell.config = {}
    shell._tui_prev_text_len = shell._tui_prev_newline_count = 0
    shell._tui_paste_just_collapsed = shell._skip_paste_collapse = False
    shell._cli_last_activity_at = 0.0
    buf = Buffer()
    buf.on_text_changed += shell._tui_on_text_changed
    buf.insert_text("hello")
    assert shell._cli_last_activity_at == 777.0


@pytest.mark.parametrize("attr", ["_agent_running", "_command_running"])
def test_running_work_defers_and_restarts_the_window(attr):
    cli = _Cli(CFG, now=100)
    setattr(cli, attr, True)
    assert cli._tui_check_cli_idle_exit(now=200) is False
    assert cli._cli_last_activity_at == 200.0
    setattr(cli, attr, False)
    assert cli._tui_check_cli_idle_exit(now=250) is False  # only 50s since work ended
    assert cli._tui_check_cli_idle_exit(now=260) is True


@pytest.mark.parametrize("queue_attr", ["_pending_input", "_interrupt_queue"])
def test_queued_input_defers_and_restarts_the_window(queue_attr):
    cli = _Cli(CFG, now=100)
    getattr(cli, queue_attr).put("next")
    assert cli._tui_check_cli_idle_exit(now=200) is False
    assert cli._cli_last_activity_at == 200.0
    getattr(cli, queue_attr).get_nowait()
    assert cli._tui_check_cli_idle_exit(now=250) is False
    assert cli._tui_check_cli_idle_exit(now=260) is True


@pytest.mark.parametrize("attr,value", [
    ("_voice_recording", True),
    ("_voice_processing", True),
    ("_voice_rt_session", object()),
])
def test_voice_work_defers_exit(attr, value):
    cli = _Cli(CFG, now=100)
    setattr(cli, attr, value)
    assert cli._tui_check_cli_idle_exit(now=200) is False
    assert cli._cli_last_activity_at == 200.0


def test_background_work_defers_and_restarts_the_window():
    cli = _Cli(CFG, now=100)
    cli._background_work = True
    assert cli._tui_check_cli_idle_exit(now=200) is False
    assert cli._cli_last_activity_at == 200.0
    cli._background_work = False
    assert cli._tui_check_cli_idle_exit(now=250) is False
    assert cli._tui_check_cli_idle_exit(now=260) is True


def test_background_counts_pause_the_timer(monkeypatch):
    import hermes_cli.gateway_tools as gateway_tools
    counts = {"active_background_processes": 1, "active_background_subagents": 0}
    monkeypatch.setattr(gateway_tools, "background_counts", lambda: counts)
    cli = _RealBackgroundCli(CFG, now=100)
    assert cli._tui_check_cli_idle_exit(now=200) is False
    assert cli._cli_last_activity_at == 200.0
    counts["active_background_processes"] = 0
    assert cli._tui_check_cli_idle_exit(now=250) is False
    assert cli._tui_check_cli_idle_exit(now=260) is True


def test_idle_tick_runs_the_idle_exit_check(monkeypatch):
    import hermes_cli.cli_tui_runtime_mixin as runtime
    monkeypatch.setattr(runtime.time, "monotonic", lambda: 200.0)
    cli = _Cli(CFG, now=100)
    cli._check_termios_drift = lambda: None
    cli._drain_process_notifications = lambda *a, **k: None
    cli._maybe_fire_loop_tick = lambda: None
    cli._maybe_resume_parked_goal = lambda: None
    cli._tui_idle_tick()
    assert cli._should_exit is True
    assert cli._app.exit_calls == 1


def test_already_exiting_session_does_not_fire_again():
    cli = _Cli(CFG, now=100)
    cli._should_exit = True
    assert cli._tui_check_cli_idle_exit(now=1000) is False
    assert cli._app.exit_calls == 0
