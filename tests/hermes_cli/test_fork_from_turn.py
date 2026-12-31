"""``hermes sessions fork``: the non-python entry on a temp HERMES_HOME store, through the real command path
(``cmd_sessions`` opens the store exactly as the CLI does); the child carries the rows through the chosen turn
and the parent stays open and unchanged."""

from argparse import Namespace

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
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
        for n in (1, 2, 3):
            db.messages.append_batch(SessionId(PARENT), [
                NewMessage(role="user", content=f"prompt {n}", timestamp=float(n)),
                NewMessage(role="assistant", content=f"reply {n}", timestamp=float(n) + 0.5),
            ])
    finally:
        db.close()


def _run(session_id, **flags):
    from hermes_cli.sessions_cmd import cmd_sessions
    opts = dict(sessions_action="fork", session_id=session_id, after_turn=None, through_row=None, title=None)
    opts.update(flags)
    return cmd_sessions(Namespace(**opts)) or 0


def _child_id(output: str) -> SessionId:
    """The child the command reported (``Forked '<parent>' into '<child>' (N messages copied).``)."""
    import re
    return SessionId(re.search(r"into '([^']+)'", output).group(1))


def _shape(db, session_id):
    return [(row.role, row.content) for row in db.messages.read_transcript(session_id, TranscriptRead(view=TranscriptView.ALL))]


def _read(root, *ids):
    """Row shapes and session records of ``ids``, read before the handle closes."""
    db = open_persistence(profile_scope(home=root))
    try:
        return ({sid: _shape(db, sid) for sid in ids}, {sid: db.sessions.get(sid) for sid in ids})
    finally:
        db.close()


def test_fork_after_a_turn_copies_through_that_turn_and_leaves_the_parent_open(home, capsys):
    _seed(home)
    before, _ = _read(home, SessionId(PARENT))

    assert _run(PARENT, after_turn=2) == 0
    out = capsys.readouterr().out
    child = _child_id(out)
    assert "4 messages copied" in out
    shapes, records = _read(home, SessionId(PARENT), child)
    assert shapes[child] == before[SessionId(PARENT)][:4]
    assert shapes[SessionId(PARENT)] == before[SessionId(PARENT)]
    parent = records[SessionId(PARENT)]
    assert parent.ended_at is None
    assert parent.parent_session_id is None and parent.branched_from is None
    assert records[child].parent_session_id == SessionId(PARENT)


def test_fork_through_a_row_and_with_a_title(home, capsys):
    _seed(home)
    assert _run(PARENT, through_row=2, title="the fork") == 0
    child = _child_id(capsys.readouterr().out)
    shapes, records = _read(home, child)
    assert [role for role, _ in shapes[child]] == ["user", "assistant"]
    assert records[child].title == "the fork"


def test_unknown_turn_or_session_fails_with_nothing_written(home, capsys):
    _seed(home)
    before, _ = _read(home, SessionId(PARENT))
    assert _run(PARENT, after_turn=9) == 1
    assert "turn 9 does not exist" in capsys.readouterr().out
    assert _run("no-such-session") == 1
    assert "No session" in capsys.readouterr().out
    assert _read(home, SessionId(PARENT))[0] == before


def test_fork_past_an_unfinished_tool_turn_closes_the_child_only(home, capsys):
    """A parent whose last turn was interrupted after a tool result: the real command forks it, the child ends on
    the hidden interrupted closure row, and the parent's rows are unchanged."""
    from agent.agent_runtime_helpers_placeholders import _INTERRUPTED_PLACEHOLDER
    call = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    db = open_persistence(profile_scope(home=home))
    try:
        db.sessions.create(NewSession(session_id=SessionId("interrupted"), source="cli"))
        db.messages.append_batch(SessionId("interrupted"), [
            NewMessage(role="user", content="look", timestamp=1.0),
            NewMessage(role="assistant", content="checking", tool_calls=(call,), timestamp=2.0),
            NewMessage(role="tool", content="file", tool_call_id="call_1", tool_name="read_file", timestamp=3.0),
        ])
    finally:
        db.close()
    before, _ = _read(home, SessionId("interrupted"))

    assert _run("interrupted") == 0
    child = _child_id(capsys.readouterr().out)
    shapes, _ = _read(home, SessionId("interrupted"), child)
    assert [role for role, _ in shapes[SessionId("interrupted")]] == ["user", "assistant", "tool"]
    assert shapes[SessionId("interrupted")] == before[SessionId("interrupted")]
    db = open_persistence(profile_scope(home=home))
    try:
        tail = db.messages.read_transcript(child, TranscriptRead(view=TranscriptView.ALL))[-1]
        assert (tail.role, tail.display_kind, tail.finish_reason, tail.api_content) == (
            "assistant", "hidden", "interrupted", _INTERRUPTED_PLACEHOLDER)
    finally:
        db.close()
