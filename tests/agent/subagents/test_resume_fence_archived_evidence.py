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


def _publish(db, old, new, keep, how, shortened=None):
    """The store's own rotation of *old* into *new*, its last *keep* rows cloned or handed over; the copied results
    read *shortened* when given, cut before a hand-over or in the new segment."""
    rows = _live(db, old, include_row_ids=True)
    tail = [{key: value for key, value in row.items() if key != "_row_id"} for row in rows[-keep:]]
    if shortened and how == "handed over":
        tail = [{**row, "content": shortened, "effect_disposition": None} if row["role"] == "tool" else row for row in tail]
    handoff = [{"role": "user", "content": "SUMMARY"}, *(tail if how == "handed over" else [])]
    db.lineage.publish_compression_child(
        old, CompressionChild(session_id=new, source="subagent", model_config=dict(db.sessions.get(old).model_config)),
        [NewMessage.from_live(row) for row in handoff], require_compression_lease=False,
        watermark=rows[-keep - 1]["_row_id"] if how == "cloned" else None)
    if shortened and how == "cloned":
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET content = ?, effect_disposition = NULL WHERE role = 'tool' AND session_id = ?", (shortened, new)))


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
@pytest.mark.parametrize("late, uncertain", [(DONE, False), (LOST, True), (NO_RESULT, True)],
                         ids=["finished late", "lost late", "no result"])
def test_a_carried_call_with_a_new_uid_is_still_one_attempt(store, monkeypatch, how, late, uncertain):
    _segment(store, "child-old", "p")
    _write(store, "child-old", NO_RESULT)
    _publish(store, "child-old", TIP, 1, how)
    if late is not NO_RESULT:
        store.messages.append(TIP, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(late)))
    _forget_ids(store, "call uids")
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
    if identity == "call uids":  # else the copy may count twice, which only costs a readback
        assert len(effect_fence._load(SID)["ops"]) == 1


@CARRIED
def test_an_approval_follows_its_attempt_through_a_rotation_that_changed_its_uid(store, monkeypatch, how):
    _segment(store, "child-old", "p")
    _write(store, "child-old", LOST)
    _forget_ids(store, "call uids")
    _resume(store, monkeypatch, "child-old")
    [op] = effect_fence._load(SID)["ops"]
    assert effect_fence.approve(SID, "p", op["operation"])
    _publish(store, "child-old", TIP, 2, how)
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE session_id = ?", (TIP,)))
    _resume(store, monkeypatch, "child-old")
    assert not _refused()

    _attempt(store, TIP, LOST)  # the approved repeat loses its reply too
    _resume(store, monkeypatch, "child-old")
    assert _refused()
    assert sorted(o["status"] for o in effect_fence._load(SID)["ops"]) == ["approved", "unresolved"]


@CARRIED
@pytest.mark.parametrize("identity", ["message uids", "call uids", "its time"])
@pytest.mark.parametrize("first, typed, late, uncertain", [
    (LOST, False, NO_RESULT, True), (DONE, True, NO_RESULT, True), (LOST, False, DONE, False), (DONE, False, NO_RESULT, False),
], ids=["lost reply", "typed unknown", "finished late", "finished"])
@pytest.mark.parametrize("shortened", [
    "[Old tool output cleared to save context space]",
    "[terminal] ran `make deploy` -> exit 130, 1 line output | last: [Command interrupted]",
], ids=["placeholder", "summary"])
def test_a_shortened_copy_never_settles_the_lost_reply_it_was_cut_from(
    store, monkeypatch, tmp_path, how, identity, first, typed, late, uncertain, shortened,
):
    _segment(store, "child-old", "p")
    _write(store, "child-old", first)
    if typed:  # the row's own field is all that says the effect is unknown
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET effect_disposition = 'unknown' WHERE role = 'tool'"))
    if identity == "its time":  # rows from before call uids are handed over without any
        _forget_ids(store, identity)
    _publish(store, "child-old", TIP, 2, how, shortened)
    if late is not NO_RESULT:
        store.messages.append(TIP, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(late)))
    if identity != "message uids":
        _forget_ids(store, identity)
    if identity == "its time" and first is LOST:
        uncertain = True  # nothing says the late reply answers the original too
    with open_persistence(profile_scope(home=tmp_path)) as reopened:
        _resume(reopened, monkeypatch)
    assert _refused() is uncertain
    assert len(effect_fence._load(SID).get("ops", [])) == int(uncertain)


@CARRIED
def test_each_lost_reply_of_calls_sharing_an_id_survives_shortening(store, monkeypatch, how):
    _segment(store, "child-old", "p")
    calls = tuple({"id": "call_1", "type": "function", "function": {
        "name": "remote_submit", "arguments": json.dumps({"ticket": ticket})}} for ticket in ("T-1", "T-2"))
    store.messages.append("child-old", NewMessage(role="user", content="file both"))
    store.messages.append("child-old", NewMessage(role="assistant", content="", tool_calls=calls))
    for _ in calls:
        store.messages.append("child-old", NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(LOST)))
    _publish(store, "child-old", TIP, 3, how, "[Old tool output cleared to save context space]")
    _resume(store, monkeypatch)
    assert _refused("T-1") and _refused("T-2")


@pytest.mark.parametrize("history", ["cloned", "handed over", "written again"])
@pytest.mark.parametrize("first, late, approved, uncertain", [
    (LOST, NO_RESULT, True, True), (NO_RESULT, NO_RESULT, True, True), (LOST, DONE, False, True),
    (NO_RESULT, DONE, False, True), (DONE, NO_RESULT, False, False),
], ids=["approved, lost", "approved, no result", "lost, then done", "no result, then done", "finished"])
def test_a_legacy_write_with_an_earlier_ones_time_is_never_taken_for_it(
    store, monkeypatch, history, first, late, approved, uncertain,
):
    """Without uids, a copy and an identical new write whose call and reply repeat the stored times leave equal rows.
    The fence cannot tell which it reads, so neither an approval nor a late reply reaches the other row."""
    def sql(query, *args):
        raw_holder(store)._execute_write(lambda conn: conn.execute(query, args))

    _segment(store, "child-old", "p")
    _write(store, "child-old", first)
    _forget_ids(store, "its time")
    if approved:
        _resume(store, monkeypatch, "child-old")
        [op] = effect_fence._load(SID)["ops"]
        assert effect_fence.approve(SID, "p", op["operation"])
    if history == "written again":
        _rotate(store, "child-old", TIP)
        _attempt(store, TIP, first)
        for role in ("assistant", "tool"):
            sql("UPDATE messages SET timestamp = (SELECT timestamp FROM messages WHERE session_id = 'child-old' AND role = ?) "
                "WHERE session_id = ? AND role = ?", role, TIP, role)
    else:
        _publish(store, "child-old", TIP, 1 if first is NO_RESULT else 2, history)
    if late is not NO_RESULT:
        store.messages.append(TIP, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(late)))
    sql("UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE session_id = ?", TIP)
    sql("UPDATE messages SET tool_call_uids = NULL, tool_call_uid = NULL")
    _resume(store, monkeypatch)
    assert _refused() is uncertain
    statuses = sorted(op["status"] for op in effect_fence._load(SID).get("ops", []))
    assert statuses == ["approved"] * approved + ["unresolved"] * uncertain

    for op in effect_fence._load(SID).get("ops", []):  # the owner can still release it
        effect_fence.approve(SID, "p", op["operation"])
    _resume(store, monkeypatch)
    assert not _refused()


def _carry_shortened(db, order, one_uid):
    """Rotate child-old's one call row with its replies cut short, in *order* (positions as stored; one left out is dropped)."""
    _, call, *replies = _live(db, "child-old")
    db.sessions.end("child-old", "compression")
    _segment(db, TIP, "child-old")
    cut = {"content": "[Old tool output cleared to save context space]", "effect_disposition": None}
    for row in ({"role": "user", "content": "SUMMARY"}, call, *({**replies[at], **cut} for at in order)):
        db.messages.append(TIP, NewMessage.from_live(row))
    if one_uid:  # the store's map holds one uid per id, so siblings can share it and so can their replies
        for sql in ("UPDATE messages SET tool_call_uids = '{\"call_1\": \"u1\"}' WHERE role = 'assistant'",
                    "UPDATE messages SET tool_call_uid = 'u1' WHERE role = 'tool'"):
            raw_holder(db)._execute_write(lambda conn, sql=sql: conn.execute(sql))


@pytest.mark.parametrize("calls_order", [(0, 1), (1, 0)], ids=["write called first", "read called first"])
@pytest.mark.parametrize("stored, copied", [((0, 1), (1, 0)), ((1, 0), (0, 1)), ((0, 1), (0, 1)), ((1, 0), (1, 0))],
                         ids=["write moved back", "write moved up", "write first", "read first"])
@pytest.mark.parametrize("written, uncertain", [(LOST, True), (DONE, False)], ids=["lost", "finished"])
@pytest.mark.parametrize("one_uid", [False, True], ids=["uids as stored", "one uid for both"])
def test_a_lost_reply_stays_with_its_own_call_when_siblings_share_an_id(
    store, monkeypatch, tmp_path, calls_order, stored, copied, written, uncertain, one_uid,
):
    """The next segment holds the replies shortened and maybe in another order: only their tool names tell them apart."""
    write, read = ("remote_submit", {"ticket": "T-1"}), ("read_file", {"path": "a"})
    calls = tuple({"id": "call_1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                  for name, args in ((write, read)[i] for i in calls_order))
    _segment(store, "child-old", "p")
    store.messages.append("child-old", NewMessage(role="user", content="file it"))
    store.messages.append("child-old", NewMessage(role="assistant", content="", tool_calls=calls))
    for i in stored:
        store.messages.append("child-old", NewMessage(
            role="tool", tool_call_id="call_1", tool_name=(write, read)[i][0], content=json.dumps((written, DONE)[i])))
    _carry_shortened(store, [stored.index(i) for i in copied], one_uid)
    with open_persistence(profile_scope(home=tmp_path)) as reopened:
        _resume(reopened, monkeypatch)
    assert _refused() is uncertain
    assert [op["tool"] for op in effect_fence._load(SID).get("ops", [])] == ["remote_submit"] * uncertain


@pytest.mark.parametrize("named", [True, False], ids=["tool named on the row", "row from an older build"])
@pytest.mark.parametrize("stored, copied", [((0, 1), (1, 0)), ((1, 0), (0, 1)), ((1, 0), (0,)), ((0, 1), (1,)), ((1, 0), (1, 0))],
                         ids=["lost moved back", "lost moved up", "finished dropped", "lost dropped", "same order"])
def test_the_item_id_on_a_reply_outranks_the_uid_two_writes_share(store, monkeypatch, tmp_path, stored, copied, named):
    """Two writes share a call id, and so one uid and one tool name: only ``call|item`` says which reply was lost."""
    calls = tuple({"id": "call_1", "response_item_id": f"fc_{i}", "type": "function", "function": {
        "name": "remote_submit", "arguments": json.dumps({"ticket": f"T-{i}"})}} for i in (0, 1))
    _segment(store, "child-old", "p")
    store.messages.append("child-old", NewMessage(role="user", content="file both"))
    store.messages.append("child-old", NewMessage(role="assistant", content="", tool_calls=calls))
    for i in stored:
        store.messages.append("child-old", NewMessage(
            role="tool", tool_call_id=f"call_1|fc_{i}", content=json.dumps((LOST, DONE)[i]),
            **({"tool_name": "remote_submit"} if named else {})))
    _carry_shortened(store, [stored.index(i) for i in copied], one_uid=True)
    with open_persistence(profile_scope(home=tmp_path)) as reopened:
        _resume(reopened, monkeypatch)
    assert _refused("T-0")
    assert _refused("T-1") is (1 not in copied)  # a finished write whose reply was dropped only costs a readback


def _hand_over(db, old, new, rows, watermark=None):
    """The store's own publication of *old* into *new*, handing over exactly *rows* (live dicts, uids kept) and
    cloning every row of *old* after *watermark*."""
    db.lineage.publish_compression_child(
        old, CompressionChild(session_id=new, source="subagent", model_config=dict(db.sessions.get(old).model_config)),
        [NewMessage.from_live(row) for row in ({"role": "user", "content": "SUMMARY"}, *rows)],
        require_compression_lease=False, watermark=watermark)


def _uids(db, session_id, role):
    return [row["message_uid"] for row in _live(db, session_id) if row["role"] == role]


@pytest.mark.parametrize("late", ["cloned", "appended", None], ids=["late reply cloned", "late reply appended", "no late reply"])
def test_a_later_reply_to_a_carried_call_is_its_own_receipt_not_the_lost_one(store, monkeypatch, tmp_path, late):
    """The hand-over keeps the call (same message uid) but not its lost reply R1. A later conclusive R2 has a uid of its
    own and settles the call; only a call left with no conclusive reply stays fenced."""
    _segment(store, "child-old", "p")
    _write(store, "child-old", LOST)
    rows = _live(store, "child-old", include_row_ids=True)
    call = {key: value for key, value in rows[1].items() if key != "_row_id"}
    if late == "cloned":  # appended while the summary was written: the real watermark clone carries it over
        store.messages.append("child-old", NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(DONE)))
    _hand_over(store, "child-old", TIP, [call], watermark=rows[-1]["_row_id"] if late == "cloned" else None)
    if late == "appended":
        store.messages.append(TIP, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(DONE)))
    if late:
        [r1], [r2] = _uids(store, "child-old", "tool")[:1], _uids(store, TIP, "tool")
        assert r1 != r2 and _uids(store, TIP, "assistant") == _uids(store, "child-old", "assistant")
    with open_persistence(profile_scope(home=tmp_path)) as reopened:
        _resume(reopened, monkeypatch)
    assert _refused() is (late is None)


SHORT = "[Old tool output cleared to save context space]"


@pytest.mark.parametrize("carried", ["system row between", "reply alone", "reply a segment later"])
def test_a_shortened_lost_reply_keeps_its_word_wherever_it_is_carried(store, monkeypatch, tmp_path, carried):
    _segment(store, "child-old", "p")
    store.messages.append("child-old", NewMessage(role="user", content="file T-1"))
    call = {"id": "call_1", "type": "function", "function": {"name": "remote_submit", "arguments": json.dumps({"ticket": "T-1"})}}
    store.messages.append("child-old", NewMessage(role="assistant", content="", tool_calls=(call,)))
    if carried == "system row between":
        store.messages.append("child-old", NewMessage(role="system", content="note"))
    store.messages.append("child-old", NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(LOST)))
    _, *rows = _live(store, "child-old")
    cut = [{**row, "content": SHORT, "effect_disposition": None} if row["role"] == "tool" else row for row in rows]
    if carried == "reply a segment later":
        _hand_over(store, "child-old", "child-mid", rows[:1])
        _hand_over(store, "child-mid", TIP, cut[-1:])
    else:
        _hand_over(store, "child-old", TIP, cut if carried == "system row between" else cut[-1:])
    with open_persistence(profile_scope(home=tmp_path)) as reopened:
        _resume(reopened, monkeypatch)
    assert _refused()


@pytest.mark.parametrize("first", ["re-keyed", "uids kept"], ids=["older build first", "uids kept first"])
@pytest.mark.parametrize("carried", ["with its call", "alone"], ids=["reply with its call", "reply alone"])
@pytest.mark.parametrize("late, uncertain", [(NO_RESULT, True), (LOST, True), (DONE, False)],
                         ids=["no late reply", "lost late", "finished late"])
def test_a_lost_reply_restored_by_its_call_keeps_its_word_through_a_second_rotation(
    store, monkeypatch, tmp_path, first, carried, late, uncertain,
):
    """The first rotation carries the call and its shortened lost reply, an older build giving each copy a message uid
    of its own: only the call uid pairs the copy with the lost reply. The second keeps every uid, so the copy's copy
    shares the restored copy's uid, with its call or apart from it. Only a later conclusive reply settles the call."""
    _segment(store, "child-old", "p")
    store.messages.append("child-old", NewMessage(role="user", content="file T-1"))
    call = {"id": "call_1", "type": "function", "function": {"name": "remote_submit", "arguments": json.dumps({"ticket": "T-1"})}}
    store.messages.append("child-old", NewMessage(role="assistant", content="", tool_calls=(call,)))
    store.messages.append("child-old", NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(LOST)))
    _, *rows = _live(store, "child-old")
    _hand_over(store, "child-old", "child-mid", [{**row, "content": SHORT, "effect_disposition": None}
                                                 if row["role"] == "tool" else row for row in rows])
    if first == "re-keyed":
        raw_holder(store)._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE session_id = 'child-mid'"))
        assert set(_uids(store, "child-mid", "tool")).isdisjoint(_uids(store, "child-old", "tool"))
    _, mid_call, mid_reply = _live(store, "child-mid")
    between = [{"role": "user", "content": "go on"}] if carried == "alone" else []
    _hand_over(store, "child-mid", TIP, [mid_call, *between, mid_reply])
    assert _uids(store, TIP, "tool") == _uids(store, "child-mid", "tool")
    if late is not NO_RESULT:
        store.messages.append(TIP, NewMessage(role="tool", tool_call_id="call_1", content=json.dumps(late)))
    if carried == "alone":
        uncertain = True  # past a user turn the store names no call for the late reply, so it settles nothing
    with open_persistence(profile_scope(home=tmp_path)) as reopened:
        _resume(reopened, monkeypatch)
    assert _refused() is uncertain
    assert len(effect_fence._load(SID).get("ops", [])) == int(uncertain)


def test_a_uid_two_writes_share_never_pairs_replies_with_different_ids(store, monkeypatch, tmp_path):
    """Two writes share one call uid; their replies name ``fc_0`` (finished) and ``fc_1`` (lost). Only fc_1's shortened
    reply is carried, by a build that gave every copy a new uid: the shared uid must not pair it with fc_0's."""
    calls = tuple({"id": "call_1", "response_item_id": f"fc_{i}", "type": "function", "function": {
        "name": "remote_submit", "arguments": json.dumps({"ticket": f"T-{i}"})}} for i in (0, 1))
    _segment(store, "child-old", "p")
    store.messages.append("child-old", NewMessage(role="user", content="file both"))
    store.messages.append("child-old", NewMessage(role="assistant", content="", tool_calls=calls))
    for i in (0, 1):
        store.messages.append("child-old", NewMessage(
            role="tool", tool_call_id=f"fc_{i}", tool_name="remote_submit", content=json.dumps((DONE, LOST)[i])))
    _carry_shortened(store, [1], one_uid=True)
    raw_holder(store)._execute_write(lambda conn: conn.execute(
        "UPDATE messages SET message_uid = lower(hex(randomblob(16))) WHERE session_id = ?", (TIP,)))
    with open_persistence(profile_scope(home=tmp_path)) as reopened:
        _resume(reopened, monkeypatch)
    assert _refused("T-1")
