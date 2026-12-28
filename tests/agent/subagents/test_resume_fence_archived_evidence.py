"""RUN-036: a resumed child's fence reads its whole saved transcript, not only the rows still replayed to the model.

A compaction archives the child's uncertain call in place, and an older build's rotation left it in one of the child's
previous segments, however many there are and whether or not the rows it carried kept their ids. Either way an identical write must still be refused, while finished writes, approved repeats, other
calls and other agents' calls are untouched, and the archived rows stay out of the history the model gets back.
Drives the real ``continuation._start`` over a real store; only the child's build and its dispatch are stubbed.
"""

import json
from types import SimpleNamespace

import pytest

from agent.subagents import continuation, effect_fence
from agent.subagents.sessions import SUBAGENT_ID_KEY
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.fixtures.storage_holder import raw_holder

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


def _start(db, tip=TIP):
    parent = SimpleNamespace(session_id="p", _session_db=db, persistence=None)
    route = SimpleNamespace(creds={"provider": "custom", "model": "m"})
    return continuation._start(SID, "go on", {"route": route, "session_id": tip, "goal": "file the ticket"}, parent,
                               background=True)


def _resume(db, monkeypatch, tip=TIP):
    """The history the child was resumed with, in a new process."""
    child = SimpleNamespace(_session_init_model_config={}, _delegate_resume={})
    effect_fence._fences.clear()
    monkeypatch.setattr("agent.subagents.spawn._build_children", lambda *a, **kw: ([(0, {}, child)], None))
    monkeypatch.setattr("agent.subagents.batch._run_batch", lambda batch, _background: "started")
    assert _start(db, tip) == ("started", None)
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
    parent = SimpleNamespace(session_id="p", _session_db=store, persistence=None)
    spec = {"route": SimpleNamespace(creds={"provider": "custom", "model": "m"}), "session_id": TIP, "goal": "file"}
    monkeypatch.setattr(continuation, "_claim", lambda *a: (spec, None, None))
    monkeypatch.setattr(continuation, "_release_resume", lambda *a: None)
    result = continuation.continue_subagent(SID, "go on", parent, background=True)
    assert "archive unavailable" in result
    assert not started and effect_fence._load(SID) == {}


def _attempt(db, session_id, result):
    """One more identical call in the same turn: a server that reuses its call ids, or a retry loop."""
    call = {"id": "call_1", "type": "function",
            "function": {"name": "remote_submit", "arguments": json.dumps({"ticket": "T-1"})}}
    db.messages.append(session_id, NewMessage(role="assistant", content="", tool_calls=(call,)))
    if result is not NO_RESULT:
        db.messages.append(session_id, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(result)))


def _publish(db, old, new, keep, how):
    """The store's own rotation of *old* into *new*, its last *keep* rows cloned or handed over."""
    rows = _live(db, old, include_row_ids=True)
    tail = [{key: value for key, value in row.items() if key != "_row_id"} for row in rows[-keep:]]
    handoff = [{"role": "user", "content": "SUMMARY"}, *(tail if how == "handed over" else [])]
    db.lineage.publish_compression_child(
        old, CompressionChild(session_id=new, source="subagent", model_config=dict(db.sessions.get(old).model_config)),
        [NewMessage.from_live(row) for row in handoff], require_compression_lease=False,
        watermark=rows[-keep - 1]["_row_id"] if how == "cloned" else None)


def _forget_ids(db, identity):
    """Rows as an older build left them: every copy was given a ``message_uid`` of its own afterwards. A build that
    did not mint call uids either leaves only the message's own time, which a coarse clock gives to several rows;
    before that was carried, nothing."""
    sets = ["message_uid = lower(hex(randomblob(16)))"]
    if identity != "call uids":
        sets += ["tool_call_uids = NULL", "tool_call_uid = NULL"]
    if identity == "nothing":
        sets += ["timestamp = timestamp + id"]
    if identity == "a shared time":
        sets += ["timestamp = 1700000000.0"]
    raw_holder(db)._execute_write(lambda conn: conn.execute(f"UPDATE messages SET {', '.join(sets)}"))


CARRIED = pytest.mark.parametrize("how", ["cloned", "handed over"])


@pytest.mark.parametrize("result, uncertain", [(LOST, True), (DONE, False)], ids=["lost reply", "finished"])
@pytest.mark.parametrize("segments", [100, 101, 230])
def test_a_write_is_judged_however_many_rotations_ago_it_was_made(store, monkeypatch, segments, result, uncertain):
    """The store reads at most 100 segments of a lineage at once; the child's tip is found past any number."""
    _write(store, "p", LOST, ticket="T-parent")
    store.sessions.end("p", "compression")
    names = [*(f"child-{n}" for n in range(segments - 1)), TIP]
    for parent, name in zip(["p", *names], names):
        _segment(store, name, parent, delegate_from="p-older")  # reads on into the delegator, which is not the child
        store.messages.append(name, NewMessage(role="user", content="SUMMARY"))
        if name == names[0]:
            _write(store, name, result)
        if name != TIP:
            store.sessions.end(name, "compression")
    _resume(store, monkeypatch, names[0])
    assert _refused() is uncertain
    assert not _refused("T-parent")


@CARRIED
@pytest.mark.parametrize("identity", ["call uids", "its time"])
@pytest.mark.parametrize("late, uncertain", [(DONE, False), (LOST, True), (NO_RESULT, True)],
                         ids=["finished late", "lost late", "no result"])
def test_a_carried_call_with_a_new_uid_is_still_one_attempt(store, monkeypatch, how, identity, late, uncertain):
    _segment(store, "child-old", "p")
    _write(store, "child-old", NO_RESULT)
    _publish(store, "child-old", TIP, 1, how)
    if late is not NO_RESULT:
        store.messages.append(TIP, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(late)))
    _forget_ids(store, identity)
    _resume(store, monkeypatch)
    assert _refused() is uncertain
    assert len(effect_fence._load(SID).get("ops", [])) == int(uncertain)


@CARRIED
@pytest.mark.parametrize("identity", ["call uids", "its time", "a shared time", "nothing"])
@pytest.mark.parametrize("first, second", [(NO_RESULT, DONE), (LOST, DONE), (DONE, NO_RESULT), (DONE, LOST)],
                         ids=["interrupted, done", "lost, done", "done, interrupted", "done, lost"])
def test_identical_attempts_never_settle_each_other(store, monkeypatch, how, identity, first, second):
    """Only the second attempt is carried. Taking it for the first, or leaving its result behind for the first, would
    let the uncertain one run again."""
    _segment(store, "child-old", "p")
    _write(store, "child-old", first)
    _attempt(store, "child-old", second)
    _publish(store, "child-old", TIP, 1 if second is NO_RESULT else 2, how)
    _forget_ids(store, identity)
    _resume(store, monkeypatch)
    assert _refused()
    if identity in ("call uids", "its time"):  # else the copy may count twice, which only costs a readback
        assert len(effect_fence._load(SID)["ops"]) == 1


@CARRIED
@pytest.mark.parametrize("identity", ["call uids", "its time"])
def test_an_approval_follows_its_attempt_through_a_rotation_that_changed_its_uid(store, monkeypatch, how, identity):
    _segment(store, "child-old", "p")
    _write(store, "child-old", LOST)
    _forget_ids(store, identity)
    _resume(store, monkeypatch, "child-old")
    [op] = effect_fence._load(SID)["ops"]
    assert effect_fence.approve(SID, "p", op["operation"])
    _publish(store, "child-old", TIP, 2, how)
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE session_id = ?", (TIP,)))
    if identity != "call uids":  # the build that rotated it did not mint call uids either
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET tool_call_uids = NULL, tool_call_uid = NULL WHERE session_id = ?", (TIP,)))
    _resume(store, monkeypatch, "child-old")
    assert not _refused()

    _attempt(store, TIP, LOST)  # the approved repeat loses its reply too
    _resume(store, monkeypatch, "child-old")
    assert _refused()
    assert sorted(o["status"] for o in effect_fence._load(SID)["ops"]) == ["approved", "unresolved"]
