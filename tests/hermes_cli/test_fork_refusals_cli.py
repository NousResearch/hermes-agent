"""Fork refusals through the real command: an active compression lock exits 1 with the reason and nothing written
(F10); a parent whose started turn holds its raw-tool tail back forks on the CLI's single retry without closure
rows, the child carrying only the pre-turn rows (F07)."""

from argparse import Namespace

import pytest

from persistence import SessionId
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession, SessionOrder, SessionQuery, SessionWindow
from persistence_assembly import open_persistence, profile_scope

PARENT = "guarded-parent"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "home"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.chdir(tmp_path)
    return root


def _seed(root, unfinished_tail):
    db = open_persistence(profile_scope(home=root))
    db.sessions.create(NewSession(session_id=SessionId(PARENT), source="cli", model="m", system_prompt="p"))
    rows = [NewMessage(role="user", content="prompt 1", timestamp=1.0),
            NewMessage(role="assistant", content="reply 1", timestamp=1.5),
            NewMessage(role="user", content="prompt 2", timestamp=2.0),
            NewMessage(role="assistant", content="reply 2", timestamp=2.5)]
    if unfinished_tail:
        rows += [NewMessage(role="user", content="prompt 3", timestamp=3.0),
                 NewMessage(role="assistant", content="", timestamp=3.5,
                            tool_calls=({"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": "{}"}},)),
                 NewMessage(role="tool", content="{}", tool_call_id="c1", tool_name="write_file", timestamp=4.0)]
    db.messages.append_batch(SessionId(PARENT), rows)
    db.close()


def _fork(session_id):
    from hermes_cli.sessions_cmd import cmd_sessions
    return cmd_sessions(Namespace(sessions_action="fork", session_id=session_id, after_turn=None, through_row=None,
                                  title=None, label=None, summary=None)) or 0


def _sessions(root):
    db = open_persistence(profile_scope(home=root))
    try:
        return [(str(e.session.session_id), str(e.session.parent_session_id)) for e in db.sessions.list_sessions(
            SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True), SessionWindow(limit=50))]
    finally:
        db.close()


def _rows(root, session_id):
    db = open_persistence(profile_scope(home=root))
    try:
        return [(r.role, r.content, r.display_kind) for r in
                db.messages.read_transcript(SessionId(session_id), TranscriptRead(view=TranscriptView.ALL))]
    finally:
        db.close()


def test_fork_under_a_compression_lock_exits_1_with_the_reason_and_nothing_written(home, capsys):
    _seed(home, unfinished_tail=False)
    db = open_persistence(profile_scope(home=home))
    assert db.coordination.try_acquire_compression_lock(session_id=SessionId(PARENT), holder="foreign-compressor")
    db.close()
    assert _fork(PARENT) == 1
    out = capsys.readouterr().out
    assert "could not fork" in out and "compress" in out.lower()
    assert [s for s, _ in _sessions(home)] == [PARENT]


def test_fork_of_a_started_turn_retries_once_without_closure_rows(home, capsys):
    _seed(home, unfinished_tail=True)
    before = _rows(home, PARENT)
    db = open_persistence(profile_scope(home=home))
    assert db.coordination.try_acquire_turn_lease(session_id=SessionId(PARENT), holder="foreign-turn")
    db.close()
    assert _fork(PARENT) == 0                                      # the first call's closure refusal, then one retry
    sessions = _sessions(home)
    children = [s for s, parent in sessions if parent == PARENT]
    assert len(children) == 1, sessions                           # the refused call left no child behind
    child_rows = _rows(home, children[0])
    assert [r[0] for r in child_rows] == ["user", "assistant", "user", "assistant"]   # only the pre-turn rows
    assert not [r for r in child_rows if r[2] == "hidden"]        # no closure row in the child
    assert _rows(home, PARENT) == before                          # the parent is unchanged


def _empty_session(root):
    db = open_persistence(profile_scope(home=root))
    db.sessions.create(NewSession(session_id=SessionId("empty-parent"), source="cli", model="m", system_prompt="p"))
    db.close()


def test_an_empty_session_forks_without_a_boundary(home, capsys):
    _empty_session(home)
    assert _fork("empty-parent") == 0                                # F07: no boundary supplied, nothing to validate
    assert "0 messages copied" in capsys.readouterr().out
    assert [s for s, parent in _sessions(home) if parent == "empty-parent"]


def test_an_absent_or_oversized_through_row_exits_1_with_nothing_written(home, capsys):
    _seed(home, unfinished_tail=False)
    before = _rows(home, PARENT)
    for bad in (424242, 2 ** 64):
        from hermes_cli.sessions_cmd import cmd_sessions
        rc = cmd_sessions(Namespace(sessions_action="fork", session_id=PARENT, after_turn=None, through_row=bad,
                                    title=None, label=None, summary=None)) or 0
        assert rc == 1, bad
        out = capsys.readouterr().out
        assert "could not fork" in out and "not a row" in out
    assert _rows(home, PARENT) == before
    assert [s for s, _ in _sessions(home)] == [PARENT]


def test_a_fork_past_a_started_admission_retries_once_with_the_closure_row(home):
    """F04: a started admission's watermark ends on the tool result while the newer transcript ends on a user
    prompt, so the CLI computes no closure; the store asks for one and the CLI retries ONCE with the canonical
    closure row under a fresh child id."""
    _seed(home, unfinished_tail=True)
    db = open_persistence(profile_scope(home=home))
    epoch = db.runtime.begin_epoch(instance_id="a")
    db.admissions.admit(epoch=epoch, principal_id="p", session_id=PARENT, request_id="r", payload={"text": "x"})
    claim = db.admissions.claim(epoch=epoch, session_id=PARENT)
    tool_row = _rows(home, PARENT)[-1]
    assert tool_row[0] == "tool" and claim.transcript_mark == 7     # the watermark is the tool result row
    db.messages.append_batch(SessionId(PARENT), [NewMessage(role="user", content="prompt 4", timestamp=5.0)])
    db.close()
    before = _rows(home, PARENT)
    assert _fork(PARENT) == 0
    children = [s for s, parent in _sessions(home) if parent == PARENT]
    assert len(children) == 1
    child_rows = _rows(home, children[0])
    assert [r[0] for r in child_rows[:7]] == ["user", "assistant", "user", "assistant", "user", "assistant", "tool"]
    assert len(child_rows) == 8 and child_rows[7][2] == "hidden"      # exactly one closure row, hidden
    assert _child_finish_reasons(home, children[0])[7] == "interrupted"
    assert _rows(home, PARENT) == before


def _child_finish_reasons(root, session_id):
    db = open_persistence(profile_scope(home=root))
    try:
        return [r.finish_reason for r in db.messages.read_transcript(SessionId(session_id), TranscriptRead(view=TranscriptView.ALL))]
    finally:
        db.close()
