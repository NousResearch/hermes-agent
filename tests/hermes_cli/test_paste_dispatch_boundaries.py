"""Exercise production input consumers, not paste-helper/source assertions."""
import json
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
from cli import HermesCLI
from hermes_cli import cli_stream_mixin
from hermes_cli.goals import manager as goals


@pytest.fixture(autouse=True)
def composer_pastes(monkeypatch):
    monkeypatch.setattr(cli_stream_mixin, "COMPOSER_PASTES", set())


def chip(path, text):
    path.write_text(text, encoding="utf-8")
    return f"[Pasted text #1: {text.count(chr(10)) + 1} lines → {path}]"


def paste(tmp_path, text):
    placeholder = chip(tmp_path / "paste.txt", text)
    cli_stream_mixin.COMPOSER_PASTES.add(placeholder)
    return placeholder


def runtime(monkeypatch):
    cli = HermesCLI.__new__(HermesCLI)
    cli._tui_unwrap_input = lambda value: (value, False, False)
    cli._typed_voice_stop = lambda _: False
    cli._pending_resume_sessions = None
    cli._should_exit = False
    cli._sync_program_resume = MagicMock()
    cli._app = MagicMock(is_running=False)
    cli._turn_summary_begin = MagicMock()
    cli._tui_after_turn = MagicMock()
    cli._print_user_message_preview = MagicMock()
    cli._console_print = MagicMock()
    cli.chat = MagicMock()
    monkeypatch.setattr("cli._cprint", MagicMock())
    monkeypatch.setattr("hermes_cli.bang_shell.bang_shell_enabled", lambda: True)
    return cli


@pytest.mark.parametrize("text", ["!Ref MyBucket\nResources:\n  Bucket: AWS::S3::Bucket", "!important.png\n*.log\nbuild/", "!literal\n*.tmp"])
def test_pasted_bang_data_reaches_chat_not_shell(tmp_path, monkeypatch, text):
    cli = runtime(monkeypatch)
    shell = MagicMock(return_value=0)
    monkeypatch.setattr("hermes_cli.bang_shell.run_bang_command", shell)
    cli._tui_process_one_input(paste(tmp_path, text))
    shell.assert_not_called()
    cli.chat.assert_called_once_with(text, images=None, voice_input=False)


# (typed before the paste, pasted text, where it must land). Every paste holds words that the command, the
# slash dispatcher or the shell would act on if they were typed.
@pytest.mark.parametrize("typed, text, lands", [
    ("/queue ", "edit 1 paragraph\nper section", "queue"),
    ("/queue ", "rm 1\nis what I ran", "queue"),
    ("/queue ", "add a feature\nand test it", "queue"),
    ("/goal ", "Add a feature\nverify: by hand", "goal"),
    ("/goal ", "Status page\n\nmust load", "goal"),
    ("/goal ", "clear", "goal"),
    ("/goal ", "!touch pwned\nis the bug", "goal"),
    ("/goal ", "/title is broken\nfix it", "goal"),
    ("/goal -- ", "pause the cron\nat night", "goal"),
    ("/title ", "now --yes\nKeep Case", "title"),
    ("/new ", "do it now\n--yes", "new"),
    ("/plug ", "!literal\n--flag", "plugin"),
])
def test_pasted_text_is_never_read_as_a_control(tmp_path, monkeypatch, typed, text, lands):
    cli = runtime(monkeypatch)
    cli._slash_metrics_surface = cli._pending_agent_seed = cli.agent = None
    cli.config, cli.session_id, cli._agent_running, cli._pending_input = {}, "test", False, Queue()
    cli._title_session_id, cli._session_db, cli.new_session = lambda: "test", MagicMock(), MagicMock()
    shell, confirm, plugin = MagicMock(return_value=0), MagicMock(return_value="once"), MagicMock(return_value="")
    monkeypatch.setattr("hermes_cli.bang_shell.run_bang_command", shell)
    monkeypatch.setattr("hermes_cli.cli_modal_mixin._gated_confirm", confirm)
    monkeypatch.setattr("cli._get_plugin_cmd_handler_names", lambda: {"plug"})
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_command_handler", lambda _: plugin)
    goals._DB_CACHE.clear()
    mgr = goals.GoalManager(session_id="paste-goal")
    mgr.set("old goal")
    cli._session_manager = lambda *_: mgr
    for waiting in ("first", "second"):
        cli._pending_input.put(waiting)

    cli._tui_process_one_input(typed + paste(tmp_path, text))
    queued = [str(cli._pending_input.get()) for _ in range(cli._pending_input.qsize())]
    for waiting in ("first", "second"):
        queued.remove(waiting)
    for item in queued:  # a goal's first turn, or the queued message: past the "/" and "!" checks again
        cli._tui_process_one_input(item)

    assert (mgr.state.subgoals, mgr.state.status) == ([], "active")
    landed = {
        "goal": mgr.state.goal,
        "title": cli._session_db.set_session_title.call_args,
        "new": cli.new_session.call_args,
        "plugin": plugin.call_args and plugin.call_args.args[0],
        "chat": cli.chat.call_args,
    }
    chat = call(text, images=None, voice_input=False)
    assert landed == {"goal": "old goal", "title": None, "new": None, "plugin": None, "chat": None} | {
        "queue": {"chat": chat},
        "goal": {"goal": text, "chat": chat},
        "title": {"title": call("test", " ".join(text.split()))},
        "new": {"new": call(title=text)},
        "plugin": {"plugin": text},
    }[lands]
    assert confirm.called == (lands == "new")  # a pasted "now" never skips the question
    shell.assert_not_called()


@pytest.mark.parametrize("multi", [False, True])
def test_clarify_freetext_expands_answer_and_revisit_prefill(tmp_path, multi):
    cli = HermesCLI.__new__(HermesCLI)
    cli._paint_now = MagicMock()
    cli._persist_prompt_summary = MagicMock()
    cli._clarify_prefill = ""
    cli._clarify_multi_base = ["a"] if multi else None
    questions = [{"qid": "q0", "question": "first", "choices": ["a"], "multi_select": multi},
                 {"qid": "q1", "question": "second", "choices": ["b"], "multi_select": False}]
    state = {"questions": questions, "active": 0, "answers": {}, "response_queue": Queue()}
    cli._clarify_state = state
    inner = tmp_path / "inner.txt"
    inner.write_text('inner "quoted"\nline', encoding="utf-8")
    text = f'first\n"quoted"\\path [Pasted text #9: 2 lines → {inner}]'  # a pasted transcript can hold a chip
    cli_stream_mixin.COMPOSER_PASTES.add(text[text.index("["):])
    buffer = MagicMock(text=paste(tmp_path, text))
    event = SimpleNamespace(app=SimpleNamespace(current_buffer=buffer, invalidate=MagicMock()))
    cli._tui_enter_clarify_freetext(event)
    answer = state["answers"]["q0"]
    assert (json.loads(answer) if multi else answer) == (["a", text] if multi else text)
    assert state["answer_meta"]["q0"]["other_text"] == text
    cli._clarify_batch_set_active(state, 0)
    cli._tui_enter_clarify_choice(event)
    assert buffer.text == text
    cli._clarify_freetext = True
    cli._tui_enter_clarify_freetext(event)  # Enter on the unchanged answer
    assert state["answer_meta"]["q0"]["other_text"] == text
    cli._clarify_batch_lock(state, "b")
    assert state["response_queue"].get_nowait()["q0"] == answer


def test_text_that_only_looks_like_a_paste_stays_text(tmp_path):
    typed = chip(tmp_path / "notes.txt", "not pasted here")  # names a real file the composer never wrote
    assert cli_stream_mixin.expand_paste_references(typed) == typed
