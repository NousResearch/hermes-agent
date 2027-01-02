"""Classic CLI ``/yolo`` mid-turn (approvals.yolo_immediate) and the ``/yolo!`` prompt gesture (inline_yolo).

Drives the real composer, editor, dispatch and dequeue methods on a bare ``HermesCLI``.
"""
import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from prompt_toolkit.buffer import Buffer

import approval.gate as approval_module
from cli import HermesCLI
from hermes_cli import yolo_inline
from hermes_cli.cli_loops_mixin import SubmittedPrompt

SESSION_KEY = "test-cli-yolo-inline"
DEFERRED = {"approvals": {"yolo_immediate": False}}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
    monkeypatch.setattr(approval_module, "_YOLO_MODE_FROZEN", False)
    approval_module.clear_session(SESSION_KEY)
    yield
    approval_module.clear_session(SESSION_KEY)


def _yolo_on() -> bool:
    return bool(approval_module.is_session_yolo_enabled(SESSION_KEY))


def _cli(config=None, *, running=False, mode="queue"):
    cli = HermesCLI.__new__(HermesCLI)
    cli.__dict__.update(
        session_id=SESSION_KEY, config=config or {}, busy_input_mode=mode, _agent_running=running,
        _attached_images=[], _pending_input=queue.Queue(), _interrupt_queue=queue.Queue(), _session_db=None,
        _pending_resume_sessions=None, _pending_agent_seed=None, _should_exit=False, _slash_metrics_surface=None,
        agent=MagicMock(_supports_active_turn_redirect=True), _app=MagicMock(),
        _tui_multiline_shortcuts=False, _tui_paste_counter=0, _command_running=False,
        _sudo_state=None, _secret_state=None, _approval_state=None, _slash_confirm_state=None,
        _clarify_state=None, _model_picker_state=None)
    cli.agent.steer.return_value = True
    cli.agent.redirect.return_value = True
    cli._inline_pastes = lambda buf: None
    return cli


def _enter(cli, text):
    buf = Buffer()
    buf.text = text
    cli._tui_submit_buffer(SimpleNamespace(app=MagicMock(current_buffer=buf)), buf)


def _editor(cli, text):
    buf = Buffer()
    buf.text = text
    cli._submit_editor_buffer(buf)


def _run_next(cli):
    """Dequeue one input through the real router; returns what reaches ``chat()``."""
    sent = []
    cli.chat = lambda message, **kw: sent.append((str(message), _yolo_on()))
    cli._tui_after_turn = lambda **kw: None
    cli._print_user_message_preview = lambda message: None
    cli._turn_summary_begin = lambda: None
    cli._sync_program_status = cli._sync_program_resume = lambda **kw: None
    cli._tui_dock_drop_dequeued = lambda: None
    cli._typed_voice_stop = lambda text: False
    cli._tui_process_one_input(cli._pending_input.get_nowait())
    return sent


# --- the gesture ------------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("fix the build /yolo!", "fix the build"),
    ("fix the build /YOLO!  ", "fix the build"),
    ("keep  double  spaces\n\n  and indent /yolo!", "keep  double  spaces\n\n  and indent"),
    ("/tmp/build.log explain /yolo!", "/tmp/build.log explain"),
    ("run `make` /yolo!", "run `make`"),
])
def test_trailing_gesture_is_recognised_and_stripped(text, expected):
    assert yolo_inline.split_inline_yolo(text) == (True, expected)


@pytest.mark.parametrize("text", [
    "what does /yolo do?", "fix the build /yolo", "/yolo fix the build", "what does /yolo! do?",
    "/yolo", "/yolo!", "  /yolo!  ", "fix/yolo!", "see docs/yolo!",
    "explain `x /yolo!`", "explain `x /yolo!", "```\nhermes /yolo!", "~~~\nhermes /yolo!",
    "```\na\n```\n```\nb /yolo!", "the docs say:\n> fix the build /yolo!", "the docs say:\n    fix the build /yolo!",
    "!rm -rf build /yolo!", "/queue fix it /yolo!", "/yolo off /yolo!",
])
def test_anything_else_stays_literal(text):
    assert yolo_inline.split_inline_yolo(text) == (False, text)


@pytest.mark.parametrize("cfg, immediate, inline", [
    (None, False, False),
    ({}, True, True),
    ({"approvals": {}}, True, True),
    ({"approvals": None}, False, False),
    ({"approvals": {"yolo_immediate": "false"}}, False, True),
    ({"approvals": {"inline_yolo": 0}}, True, False),
])
def test_missing_keys_inherit_the_shipped_defaults(cfg, immediate, inline):
    assert yolo_inline.yolo_immediate_enabled(cfg) is immediate
    assert yolo_inline.inline_yolo_enabled(cfg) is inline


# --- composer, editor and dequeue -------------------------------------------------------------

@pytest.mark.parametrize("submit", [_enter, _editor])
def test_idle_gesture_applies_when_the_prompt_runs(submit):
    cli = _cli()
    submit(cli, "do it /yolo!")
    assert not _yolo_on()
    assert _run_next(cli) == [("do it", True)]


@pytest.mark.parametrize("submit", [_enter, _editor])
def test_prose_mentioning_yolo_reaches_the_model_untouched(submit):
    cli = _cli()
    submit(cli, "what does /yolo do? /yolo")
    assert _run_next(cli) == [("what does /yolo do? /yolo", False)]


def test_inline_opt_out_keeps_the_gesture_literal():
    cli = _cli({"approvals": {"inline_yolo": False}})
    _enter(cli, "do it /yolo!")
    assert _run_next(cli) == [("do it /yolo!", False)]


def test_text_not_typed_in_the_composer_never_activates():
    cli = _cli()
    cli._pending_input.put("background result /yolo!")
    assert _run_next(cli) == [("background result /yolo!", False)]


def test_submission_metadata_survives_and_flagged_prompts_are_not_joined():
    cli = _cli()
    cli._pending_input.put(SubmittedPrompt("first", submitted_at=12.0))
    _enter(cli, "second /yolo!")
    assert _run_next(cli) == [("first", False)]
    queued = cli._pending_input.queue[0]
    assert isinstance(queued, SubmittedPrompt) and queued.submitted_at and queued.yolo
    assert _run_next(cli) == [("second", True)]


def test_deferred_prompt_with_a_dropped_file_still_applies(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("x")
    cli = _cli()
    _enter(cli, f"{note} summarise /yolo!")
    assert [on for _, on in _run_next(cli)] == [True]


@pytest.mark.parametrize("typed, paste, trim", [
    ("", "the docs say: fix it /yolo!", ""), ("see ", "example /yolo!", ""), ("fix it ", "/yolo!", ""),
    ("", "notes\nfix it /yolo!\nmore", "\nmore"),
])
def test_pasted_gesture_is_not_activation(typed, paste, trim):
    cli = _cli()
    buf = Buffer()
    buf.insert_text(typed)
    cli._tui_handle_paste(SimpleNamespace(data=paste, current_buffer=buf, app=MagicMock()))
    buf.text = buf.text.removesuffix(trim)  # the user may trim an example down to its gesture line
    cli._tui_submit_buffer(SimpleNamespace(app=MagicMock(current_buffer=buf)), buf)
    assert _run_next(cli) == [(typed + paste.removesuffix(trim), False)]


def test_literal_submission_never_activates():
    text = SubmittedPrompt("example /yolo!", literal=True, submitted_at=15.0)
    assert yolo_inline.submit_composer_yolo(_cli(), text) is text


@pytest.mark.parametrize("submit", [_enter, _editor])
def test_indented_example_stays_literal(submit):
    cli = _cli()
    submit(cli, "    example /yolo!")
    assert _run_next(cli) == [("example /yolo!", False)]


def test_paste_history_is_local_and_editing_prefix_does_not_enable():
    cli = _cli()
    buf = Buffer()
    cli._tui_handle_paste(SimpleNamespace(data="example /yolo!", current_buffer=buf, app=MagicMock()))
    _enter(cli, "edited /yolo!")
    assert _run_next(cli) == [("edited /yolo!", False)]
    _enter(cli, "edited /yolo!")
    assert _run_next(cli) == [("edited /yolo!", False)]
    other = _cli()
    _enter(other, "example /yolo!")
    assert _run_next(other) == [("example", True)]


def test_typing_the_gesture_after_an_unrelated_paste_activates():
    cli = _cli()
    buf = Buffer()
    cli._tui_handle_paste(SimpleNamespace(data="error: boom ", current_buffer=buf, app=MagicMock()))
    buf.insert_text("fix that /yolo!")
    cli._tui_submit_buffer(SimpleNamespace(app=MagicMock(current_buffer=buf)), buf)
    assert _run_next(cli) == [("error: boom fix that", True)]


@pytest.mark.parametrize("submit", [_enter, _editor])
@pytest.mark.parametrize("mode", ["queue", "steer", "interrupt"])
def test_mid_turn_gesture_with_immediate_routes_the_prompt_on(submit, mode):
    cli = _cli(running=True, mode=mode)
    submit(cli, "also tidy up /yolo!")
    assert _yolo_on()
    queued = [*cli._pending_input.queue, *cli._interrupt_queue.queue]
    live = [c.args[0] for c in [*cli.agent.steer.call_args_list, *cli.agent.redirect.call_args_list]]
    assert [str(x) for x in queued + live] == ["also tidy up"]


@pytest.mark.parametrize("submit", [_enter, _editor])
@pytest.mark.parametrize("mode", ["queue", "steer", "interrupt"])
def test_mid_turn_gesture_without_immediate_waits_as_its_own_turn(submit, mode):
    """Never steered, redirected or handed to the owner's FIFO, which would skip the local dequeue."""
    cli = _cli(DEFERRED, running=True, mode=mode)
    cli._queue_enqueue = MagicMock()
    cli._gateway_queue_store = lambda: object()
    submit(cli, "also tidy up /yolo!")
    assert not _yolo_on() and cli._interrupt_queue.empty()
    assert not (cli.agent.steer.called or cli.agent.redirect.called or cli._queue_enqueue.called)
    cli._agent_running = False
    cli._gateway_queue_store = lambda: None
    assert _run_next(cli) == [("also tidy up", True)]


@pytest.mark.parametrize("submit", [_enter, _editor])
@pytest.mark.parametrize("command, before, after", [
    ("/yolo", False, True), ("/yolo on", False, True), ("/yolo off", True, False),
    ("/yolo of", True, True), ("/yolo of", False, False), ("/yolo\noff", True, False),
])
def test_standalone_command_keeps_its_grammar_mid_turn(submit, command, before, after):
    cli = _cli(running=True)
    if before:
        cli._toggle_yolo(True)
    submit(cli, command)
    assert _yolo_on() is after
    assert cli._pending_input.empty()


@pytest.mark.parametrize("submit", [_enter, _editor])
def test_standalone_command_queues_when_immediate_is_off(submit):
    cli = _cli(DEFERRED, running=True)
    submit(cli, "/yolo")
    assert not _yolo_on()
    assert cli._pending_input.get_nowait() == "/yolo"
