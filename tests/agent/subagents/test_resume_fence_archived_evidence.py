"""RUN-036: a resumed child's fence reads its whole saved transcript, not only the rows still replayed to the model.

A compaction archives the child's uncertain call in place, and an older build's rotation left it in the child's
previous segment. Either way an identical write must still be refused, while finished writes, approved repeats, other
calls and other agents' calls are untouched, and the archived rows stay out of the history the model gets back.
Drives the real ``continuation._start`` over a real store; only the child's build and its dispatch are stubbed.
"""

import json
from types import SimpleNamespace

import pytest

from agent.subagents import continuation, effect_fence
from agent.subagents.sessions import SUBAGENT_ID_KEY
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session

SID, TIP = "sa-archived-1", "child-tip"
LOST, DONE, NO_RESULT = {"error": "connection closed", "outcome_uncertain": True}, {"ok": True}, None


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.subagents.live_log.create_live_transcripts", lambda *a, **kw: (None, [], []))
    monkeypatch.setattr("agent.subagents.resumable.last_workspace", lambda *a, **kw: None)
    effect_fence._fences.clear()
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "p", "cli")
        yield db
    effect_fence._fences.clear()


def _segment(db, session_id, parent, *, delegate_from="p", sid=SID):
    config = {"_delegate_from": delegate_from, SUBAGENT_ID_KEY: sid}
    seed_session(db, session_id, "subagent", parent_session_id=parent,
                 model_config={key: value for key, value in config.items() if value})


def _write(db, session_id, result, ticket="T-1", call_id="call_1"):
    call = {"id": call_id, "type": "function",
            "function": {"name": "remote_submit", "arguments": json.dumps({"ticket": ticket})}}
    db.messages.append(session_id, NewMessage(role="user", content=f"file {ticket}"))
    db.messages.append(session_id, NewMessage(role="assistant", content="", tool_calls=(call,)))
    if result is not NO_RESULT:
        db.messages.append(session_id, NewMessage(role="tool", tool_call_id=call_id, content=json.dumps(result)))


def _live(db, session_id, **kw):
    return [m.as_openai_message() for m in db.messages.read_conversation(session_id, ConversationRequest(**kw))]


def _compact(db, session_id, keep=0):
    tail = _live(db, session_id, include_row_ids=True)[-keep:] if keep else []
    db.messages.compact(session_id, [NewMessage.from_live({"role": "user", "content": "SUMMARY"}),
                                     *map(NewMessage.from_live, tail)], carried_tail_count=len(tail))


def _rotate(db, old, new, keep=0):
    tail = _live(db, old)[-keep:] if keep else []
    db.sessions.end(old, "compression")
    _segment(db, new, old)
    for message in ({"role": "user", "content": "SUMMARY"}, *tail):
        db.messages.append(new, NewMessage.from_live(message))


def _start(db):
    parent = SimpleNamespace(session_id="p", _session_db=db, persistence=None)
    route = SimpleNamespace(creds={"provider": "custom", "model": "m"})
    return continuation._start(SID, "go on", {"route": route, "session_id": TIP, "goal": "file the ticket"}, parent,
                               background=True)


def _resume(db, monkeypatch):
    """The history the child was resumed with, in a new process."""
    child = SimpleNamespace(_session_init_model_config={}, _delegate_resume={})
    effect_fence._fences.clear()
    monkeypatch.setattr("agent.subagents.spawn._build_children", lambda *a, **kw: ([(0, {}, child)], None))
    monkeypatch.setattr("agent.subagents.batch._run_batch", lambda batch, _background: "started")
    assert _start(db) == ("started", None)
    return child._delegate_continue_history


def _refused(ticket="T-1", session_id=TIP):
    return effect_fence.refusal(session_id, "remote_submit", {"ticket": ticket}) is not None


@pytest.mark.parametrize("result, uncertain", [(LOST, True), (NO_RESULT, True), (DONE, False)],
                         ids=["lost reply", "no result", "finished"])
@pytest.mark.parametrize("moved", ["compacted", "compacted twice", "compacted, tail kept", "rotated",
                                   "rotated, tail kept", "rotated then compacted"])
def test_only_an_uncertain_write_is_refused_wherever_its_rows_went(store, monkeypatch, moved, result, uncertain):
    first = "child-old" if moved.startswith("rotated") else TIP
    _segment(store, first, "p")
    _write(store, first, result)
    kept = 2 if result is NO_RESULT else 3
    if moved.startswith("rotated"):
        _rotate(store, first, TIP, keep=kept if "tail" in moved else 0)
    else:
        _compact(store, TIP, keep=kept if "tail" in moved else 0)
    if moved in ("compacted twice", "rotated then compacted"):
        _compact(store, TIP)
    expected_history = continuation._conversation(store, TIP)

    assert _resume(store, monkeypatch) == expected_history  # the archive is evidence, never replayed
    assert _refused() is uncertain
    assert not _refused("T-2") and not _refused(session_id="another-session")
    assert len(effect_fence._load(SID).get("ops", [])) == int(uncertain)  # a carried copy is the same attempt


def test_a_result_that_landed_after_a_rotation_settles_the_call_it_answers(store, monkeypatch):
    _segment(store, "child-old", "p")
    _write(store, "child-old", NO_RESULT)
    _rotate(store, "child-old", TIP, keep=2)
    store.messages.append(TIP, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(DONE)))
    _resume(store, monkeypatch)
    assert not _refused()


def test_an_approval_covers_its_own_attempt_after_a_compaction_and_no_later_one(store, monkeypatch):
    _segment(store, TIP, "p")
    _write(store, TIP, LOST)
    _resume(store, monkeypatch)
    [op] = effect_fence._load(SID)["ops"]
    assert effect_fence.approve(SID, "p", op["operation"])
    _compact(store, TIP)
    _resume(store, monkeypatch)
    assert not _refused()

    _write(store, TIP, LOST)  # the approved repeat, same provider call id, loses its reply too
    _compact(store, TIP)
    _resume(store, monkeypatch)
    assert _refused()
    assert sorted(o["status"] for o in effect_fence._load(SID)["ops"]) == ["approved", "unresolved"]


@pytest.mark.parametrize("delegate_from, marker", [("p-older", SID), (None, SID), ("p-older", None)])
def test_the_delegators_and_a_siblings_uncertain_calls_never_fence_the_child(store, monkeypatch, delegate_from, marker):
    """A child row that does not name its real parent reads as that parent's continuation, so the lineage alone would
    lend it the delegator's calls."""
    _write(store, "p", LOST, ticket="T-parent")
    store.sessions.end("p", "compression")
    _segment(store, "sibling", "p", sid="sa-sibling")
    _write(store, "sibling", LOST, ticket="T-sibling")
    _segment(store, TIP, "p", delegate_from=delegate_from, sid=marker)
    _write(store, TIP, LOST)
    _compact(store, TIP)
    _resume(store, monkeypatch)
    assert _refused() and not _refused("T-parent") and not _refused("T-sibling")


@pytest.mark.parametrize("unreadable", ["child-old", TIP])
def test_an_unreadable_archive_starts_nothing(store, monkeypatch, unreadable):
    _segment(store, "child-old", "p")
    _write(store, "child-old", LOST)
    _rotate(store, "child-old", TIP)
    read, started = store.messages.read_conversation, []

    def outage(session_id, request=ConversationRequest()):
        if session_id == unreadable and request.view is TranscriptView.DISPLAY:
            raise OSError("archive unavailable")
        return read(session_id, request)
    monkeypatch.setattr(type(store.messages), "read_conversation", lambda _self, *a, **kw: outage(*a, **kw))
    monkeypatch.setattr("agent.subagents.spawn._build_children", lambda *a, **kw: started.append(a) or ([], "built"))
    with pytest.raises(OSError, match="archive unavailable"):
        _start(store)
    assert not started and effect_fence._load(SID) == {}
