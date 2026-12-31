"""``hermes sessions label|summary <id> <text>`` and ``fork --label/--summary``: the non-python entry on a temp
HERMES_HOME store, through the real command path (``cmd_sessions`` opens the store exactly as the CLI does)."""

from argparse import Namespace
import re

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import BRANCH_SUMMARY_MAX_CHARS, LABEL_MAX_CHARS, NewSession
from persistence_assembly import open_persistence, profile_scope

PARENT = "parent-session"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.chdir(tmp_path)
    return root


def _seed(root) -> None:
    db = open_persistence(profile_scope(home=root))
    try:
        db.sessions.create(NewSession(session_id=SessionId(PARENT), source="cli", model="test-model", system_prompt="the prompt"))
        for n in (1, 2):
            db.messages.append_batch(SessionId(PARENT), [
                NewMessage(role="user", content=f"prompt {n}", timestamp=float(n)),
                NewMessage(role="assistant", content=f"reply {n}", timestamp=float(n) + 0.5),
            ])
    finally:
        db.close()


def _run(action, session_id, text=None, **flags):
    from hermes_cli.sessions_cmd import cmd_sessions
    opts = dict(sessions_action=action, session_id=session_id, text=text, after_turn=None, through_row=None,
                title=None, label=None, summary=None)
    opts.update(flags)
    return cmd_sessions(Namespace(**opts)) or 0


def _record(root, session_id):
    db = open_persistence(profile_scope(home=root))          # a fresh handle every time: a reopen, as the CLI does
    try:
        return db.sessions.get(SessionId(session_id))
    finally:
        db.close()


def _child_id(output: str) -> str:
    return re.search(r"into '([^']+)'", output).group(1)


def test_label_and_summary_set_read_back_survive_a_reopen_and_clear(home, capsys):
    _seed(home)
    assert _run("label", PARENT, "alpha") == 0
    assert _record(home, PARENT).label == "alpha"              # the record read verb
    assert _run("summary", PARENT, "the config audit") == 0
    assert (_record(home, PARENT).label, _record(home, PARENT).branch_summary) == ("alpha", "the config audit")
    assert _run("label", PARENT, "") == 0                     # an empty argument clears
    assert _run("summary", PARENT, "") == 0
    record = _record(home, PARENT)
    assert record.label is None and record.branch_summary is None
    assert "Cleared the label" in capsys.readouterr().out


def test_unknown_id_exits_1_with_nothing_written(home, capsys):
    _seed(home)
    assert _run("label", "missing-session", "x") == 1
    assert "No session" in capsys.readouterr().out
    assert _run("summary", "missing-session", "x") == 1
    assert _record(home, PARENT).label is None and _record(home, PARENT).branch_summary is None


def test_over_cap_exits_1_with_the_message_and_nothing_written(home, capsys):
    _seed(home)
    assert _run("summary", PARENT, "y" * BRANCH_SUMMARY_MAX_CHARS) == 0      # exactly the cap passes
    assert len(_record(home, PARENT).branch_summary) == BRANCH_SUMMARY_MAX_CHARS
    assert _run("summary", PARENT, "y" * (BRANCH_SUMMARY_MAX_CHARS + 1)) == 1  # one more is refused
    out = capsys.readouterr().out
    assert "cap" in out and "Nothing written" in out
    assert len(_record(home, PARENT).branch_summary) == BRANCH_SUMMARY_MAX_CHARS
    assert _run("label", PARENT, "x" * (LABEL_MAX_CHARS + 1)) == 1
    assert "cap" in capsys.readouterr().out
    assert _record(home, PARENT).label is None


def test_fork_options_land_on_the_child_only_and_an_empty_option_is_skipped(home, capsys):
    _seed(home)
    assert _run("fork", PARENT, label="A", summary="B") == 0
    child = _child_id(capsys.readouterr().out)
    assert (_record(home, child).label, _record(home, child).branch_summary) == ("A", "B")
    assert _record(home, PARENT).label is None and _record(home, PARENT).branch_summary is None   # the parent unchanged
    assert _run("fork", PARENT, label="") == 0                  # an empty value is skipped like an absent option
    child = _child_id(capsys.readouterr().out)
    assert _record(home, child).label is None


def test_fork_with_an_over_cap_summary_keeps_the_child_and_exits_1(home, capsys):
    _seed(home)
    assert _run("fork", PARENT, summary="y" * (BRANCH_SUMMARY_MAX_CHARS + 1)) == 1
    out = capsys.readouterr().out
    child = _child_id(out)
    assert child in out and "cap" in out and "forked child stays" in out
    assert _record(home, child).branch_summary is None          # the child exists, the summary was never written
    assert _record(home, PARENT).branch_summary is None
