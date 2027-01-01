"""The classic CLI never offers to resume a session whose reply the store did not take."""

from types import SimpleNamespace

import cli as cli_mod


def test_exit_summary_offers_no_resume_once_a_reply_of_this_session_was_not_saved(capsys, monkeypatch):
    monkeypatch.setattr(cli_mod, "_session_end_messages", [])
    obj = cli_mod.HermesCLI()
    obj.session_id = "sess-full-disk"
    obj.conversation_history = [{"role": "user", "content": "ping"}, {"role": "assistant", "content": "pong"}]
    unsaved = SimpleNamespace(result={"unsaved": "disk", "warning": "This reply was not saved."})
    saved = SimpleNamespace(result={"final_response": "later"})

    obj._chat_note_unsaved(unsaved)
    obj._chat_note_unsaved(saved)  # a later turn that saved does not bring the lost reply back
    obj._print_exit_summary(clear_screen=False)
    out = capsys.readouterr().out
    assert "This reply was not saved." in out
    assert "--resume" not in out and "No resume command this time" in out

    obj.session_id = "sess-other"  # /new: a different session resumes normally
    obj._print_exit_summary(clear_screen=False)
    assert "hermes --resume sess-other" in capsys.readouterr().out


def test_a_kept_chat_that_ran_out_of_context_prints_the_gateways_warning(capsys):
    obj = cli_mod.HermesCLI()
    obj._chat_note_unsaved(SimpleNamespace(result={"failed": True, "compression_exhausted": True, "warning": "Loop paused"}))
    assert "Loop paused" in capsys.readouterr().out
