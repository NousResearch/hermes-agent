"""Invariant: the user-turn rewind leaves the IDENTICAL active message set whichever way a surface calls it (with
the warm in-memory history /undo holds, with that history and durable row-id adoption, or from the durable
transcript alone), and an out-of-range target changes nothing in any call shape."""

from __future__ import annotations

import pytest

from persistence.sqlite.conversation._store.messages import (
    append_message, get_messages_as_conversation, get_resume_conversations,
)
from persistence.sqlite.conversation._store.rewind import RewindTargetUnavailableError, rewind_user_turn
from persistence.sqlite.conversation._store.sessions import create_session

CALLS = ("warm", "warm_adopting_row_ids", "durable")


_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}


def _seed(holder, sid: str, turns: int = 3, rich: bool = False) -> None:
    """``rich``: every turn is an image-bearing user ask answered through a tool_call/tool_result pair."""
    create_session(holder, sid, source="cli")
    for i in range(1, turns + 1):
        if not rich:
            append_message(holder, sid, "user", f"q{i}")
            append_message(holder, sid, "assistant", f"a{i}")
            continue
        append_message(holder, sid, "user", [{"type": "text", "text": f"q{i}"}, dict(_IMAGE)])
        append_message(holder, sid, "assistant", None, tool_calls=[
            {"id": f"call-{i}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
        append_message(holder, sid, "tool", f"out{i}", tool_call_id=f"call-{i}", tool_name="terminal")
        append_message(holder, sid, "assistant", f"a{i}")


def _active_rows(holder, sid: str):
    return [tuple(r) for r in holder._read_all(
        "SELECT id, role, content, active FROM messages WHERE session_id = ? ORDER BY id", (sid,))]


def _rewind_via(call: str, holder, sid: str, n: int):
    """Back up ``n`` user turns through one call shape; returns the rewind outcome or raises on refusal."""
    if call == "durable":
        return rewind_user_turn(holder, sid, -n)
    warm = get_resume_conversations(holder, sid)[0]  # the live process holds the alternation-repaired projection
    user_turns = sum(1 for m in warm if m.get("role") == "user")
    return rewind_user_turn(holder, sid, user_turns - n, warm_history=warm,
                            adopt_row_ids=call == "warm_adopting_row_ids")


@pytest.fixture()
def holder(backend, scope_a):
    return backend.open(scope_a).holder()


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("rich", [False, True], ids=["text", "tool_calls+image"])
def test_every_call_persists_the_same_active_set(holder, n, rich):
    expected = None
    for call in CALLS:
        sid = f"rewind-{call}-{n}-{rich}"
        _seed(holder, sid, rich=rich)
        assert _rewind_via(call, holder, sid, n).rewound_count
        rows = [(role, content, active) for _id, role, content, active in _active_rows(holder, sid)]
        expected = expected or rows
        assert rows == expected, call
    active = [(r, c) for r, c, a in expected if a]
    if not rich:
        assert [c for _r, c in active] == [f"q{i}" if k == 0 else f"a{i}" for i in range(1, 4 - n) for k in (0, 1)]
    else:
        # The whole tool exchange of a rewound turn goes with it (no orphan tool_result), and the
        # surviving image-bearing user rows stay byte-identical to what was stored.
        assert [r for r, _c in active] == ["user", "assistant", "tool", "assistant"] * (3 - n)
        assert [c for r, c in active if r == "user"] == [
            c for r, c, _a in expected if r == "user"][: 3 - n]
        assert all("QUJD" in c for r, c in active if r == "user")


def test_warm_rewind_leaves_the_warm_history_shape_alone_while_adoption_takes_row_ids(holder):
    """``_row_id`` adoption is asked for by a surface whose clients address follow-ups by durable row; a warm
    history that had no ids before the rewind must not grow them otherwise."""
    for sid in ("shape-cli", "shape-tui"):
        _seed(holder, sid)
    warm = get_messages_as_conversation(holder, "shape-cli")
    assert not any("_row_id" in m for m in warm)
    prefix = rewind_user_turn(holder, "shape-cli", 2, warm_history=warm).prefix
    assert len(prefix) == 4 and not any("_row_id" in m for m in prefix)

    installed = _rewind_via("warm_adopting_row_ids", holder, "shape-tui", 1).prefix
    assert [m["_row_id"] for m in installed] == [row[0] for row in _active_rows(holder, "shape-tui") if row[3]]


@pytest.mark.parametrize("call", CALLS)
def test_out_of_range_target_changes_nothing_in_every_call(holder, call):
    sid = f"oob-{call}"
    _seed(holder, sid, turns=1)
    before = _active_rows(holder, sid)
    # A transcript with no user turn at all is refused without touching the store.
    create_session(holder, sid + "-empty", source="cli")
    with pytest.raises(RewindTargetUnavailableError):
        _rewind_via(call, holder, sid + "-empty", 1)
    assert _active_rows(holder, sid + "-empty") == []
    assert _active_rows(holder, sid) == before


@pytest.mark.parametrize("call", CALLS)
def test_undo_after_an_unanswered_turn_rewinds_the_merged_turn_in_every_call(holder, call):
    """#115493: a turn that ended with no assistant reply leaves a stored ``user;user`` pair that live replay
    merges into one turn. /undo 1 takes back that merged turn (both stored rows) instead of refusing with
    "history changed" forever, and /undo 1 again reaches the turn before it."""
    sid = f"wedged-{call}"
    create_session(holder, sid, source="cli")
    for role, content in (("user", "q1"), ("assistant", "a1"), ("user", "q2_failed"), ("user", "q3"),
                          ("assistant", "a3")):
        append_message(holder, sid, role, content)
    assert len([m for m in get_resume_conversations(holder, sid)[0] if m["role"] == "user"]) == 2
    assert _rewind_via(call, holder, sid, 1) is not None
    assert [c for _i, _r, c, a in _active_rows(holder, sid) if a] == ["q1", "a1"]
    assert _rewind_via(call, holder, sid, 1) is not None
    assert [c for _i, _r, c, a in _active_rows(holder, sid) if a] == []


def _seed_mid_reply_compaction(holder, sid: str) -> None:
    """Turn 1 completes, then turn 2 runs tool steps, compacts mid-reply carrying turn 1 + q2, and finishes."""
    from persistence.sqlite.conversation._store.messages import archive_and_compact

    create_session(holder, sid, source="cli")
    append_message(holder, sid, "user", "q1")
    append_message(holder, sid, "assistant", "a1")
    append_message(holder, sid, "user", "q2")
    append_message(holder, sid, "assistant", "", tool_calls=[
        {"id": "call-2a", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
    append_message(holder, sid, "tool", "step-2a-output", tool_call_id="call-2a", tool_name="terminal")
    append_message(holder, sid, "assistant", "partial step 2a")
    carried = [m for m in get_messages_as_conversation(holder, sid) if m.get("content") in {"q1", "a1", "q2"}]
    archive_and_compact(
        holder,
        sid,
        [*carried, {"role": "assistant", "content": "[CONTEXT COMPACTION] mid-reply summary"}],
        carried_messages=carried,
    )
    append_message(holder, sid, "assistant", "a2 final")


def _compacted_visible_contents(holder, sid: str) -> list[str]:
    from persistence.sqlite.conversation._store.messages import get_messages

    return [r.get("content") for r in get_messages(holder, sid, include_compacted=True)]


def test_rewind_retires_mid_reply_pre_compaction_rows(holder):
    """#178142: undoing turn 2 after a mid-reply compaction must also retire turn 2's archived steps."""
    sid = "mid-reply-rewind"
    _seed_mid_reply_compaction(holder, sid)
    assert rewind_user_turn(holder, sid, -1).rewound_count
    visible = _compacted_visible_contents(holder, sid)
    assert "q1" in visible and "a1" in visible
    for leaked in ("q2", "step-2a-output", "partial step 2a", "[CONTEXT COMPACTION] mid-reply summary", "a2 final"):
        assert leaked not in visible, f"{leaked!r} survived rewind in {visible!r}"


def test_replace_archive_dropped_retires_mid_reply_pre_compaction_rows(holder):
    """Sibling path: replace_messages(..., archive_dropped=True) must match rewind on mid-reply compaction."""
    from persistence.sqlite.conversation._store.messages import replace_messages

    sid = "mid-reply-replace"
    _seed_mid_reply_compaction(holder, sid)
    kept = [m for m in get_messages_as_conversation(holder, sid) if m.get("content") in {"q1", "a1"}]
    replace_messages(holder, sid, kept, archive_dropped=True)
    visible = _compacted_visible_contents(holder, sid)
    assert "q1" in visible and "a1" in visible
    for leaked in ("q2", "step-2a-output", "partial step 2a", "[CONTEXT COMPACTION] mid-reply summary", "a2 final"):
        assert leaked not in visible, f"{leaked!r} survived replace_messages in {visible!r}"


def test_rewind_after_two_compactions_preserves_earlier_turn_archived_rows(holder):
    """Multi-compaction invariant: turn 1 carried into compaction 1 and then archived in compaction 2 has a
    higher row id / display_order than turn 2's original row, yet its birth id precedes turn 2 and must stay."""
    from persistence.sqlite.conversation._store.messages import archive_and_compact

    sid = "two-compactions-rewind"
    create_session(holder, sid, source="cli")
    append_message(holder, sid, "user", "q1")
    append_message(holder, sid, "assistant", "a1")
    append_message(holder, sid, "user", "q2")
    append_message(holder, sid, "assistant", "t2 step 1")

    # Compaction 1 carries turn 1 + q2 forward (new rows with ids above original q2), archiving t2 step 1.
    carried_1 = [m for m in get_messages_as_conversation(holder, sid) if m.get("content") in {"q1", "a1", "q2"}]
    archive_and_compact(
        holder,
        sid,
        [*carried_1, {"role": "assistant", "content": "[CONTEXT COMPACTION] c1"}],
        carried_messages=carried_1,
    )
    append_message(holder, sid, "assistant", "t2 step 2")

    # Compaction 2 summarizes turn 1 (so turn 1's carried rows become active=0, compacted=1 with id > orig q2)
    # while carrying only q2 forward.
    carried_2 = [m for m in get_messages_as_conversation(holder, sid) if m.get("content") in {"q2"}]
    summary_msg = {
        "role": "user",
        "content": "[CONTEXT COMPACTION] c2 summary of t1",
        "_compressed_summary": True,
    }
    archive_and_compact(
        holder,
        sid,
        [summary_msg, *carried_2],
        carried_messages=carried_2,
    )
    append_message(holder, sid, "assistant", "a2 final")

    assert rewind_user_turn(holder, sid, -1).rewound_count
    visible = _compacted_visible_contents(holder, sid)
    assert "q1" in visible and "a1" in visible, f"turn 1 archived rows were falsely retired: {visible!r}"
    for leaked in ("q2", "t2 step 1", "[CONTEXT COMPACTION] c1", "t2 step 2", "a2 final"):
        assert leaked not in visible, f"{leaked!r} survived rewind in {visible!r}"
    active = [m.get("content") for m in get_messages_as_conversation(holder, sid)]
    assert "[CONTEXT COMPACTION] c2 summary of t1" in active


def test_rewind_hides_the_archived_steps_when_the_prompt_was_merged_into_the_summary(holder):
    """#178142 as compaction usually leaves it: the summary row carries the running prompt, not a row of its own."""
    from persistence.sqlite.conversation._store.messages import archive_and_compact
    from session_rules.turns import _SUMMARY_END_MARKER, ABSORBED_MESSAGE_UIDS, MESSAGE_UID, SUMMARY_PREFIX

    sid = "prompt-in-summary"
    create_session(holder, sid, source="cli")
    for role, content in (("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "step 1")):
        append_message(holder, sid, role, content)
    *carried, prompt, _step = get_messages_as_conversation(holder, sid)
    carrier = {"role": "user", "content": f"{SUMMARY_PREFIX}\nearlier work\n\n{_SUMMARY_END_MARKER}\n\nq2",
               "_compressed_summary": True, ABSORBED_MESSAGE_UIDS: [prompt[MESSAGE_UID]]}
    archive_and_compact(holder, sid, [*carried, carrier], carried_messages=carried)
    append_message(holder, sid, "assistant", "a2 final")
    assert {"q1", "a1", "q2", "step 1", "a2 final"} <= set(_compacted_visible_contents(holder, sid))

    assert rewind_user_turn(holder, sid, -1).live_text == "q2"
    visible = set(_compacted_visible_contents(holder, sid))
    assert {"q1", "a1"} <= visible and not {"q2", "step 1", "a2 final"} & visible


def test_a_second_undo_keeps_the_turns_before_a_reply_that_was_compacted_repeatedly(holder):
    """The last compaction leaves the prompt, then an earlier reply, then a summary that carries the prompt too.
    The first undo drops the summary's copy, the second the prompt: the earlier reply says nothing about it."""
    from persistence.sqlite.conversation._store.messages import archive_and_compact
    from session_rules.turns import _SUMMARY_END_MARKER, MESSAGE_UID, SUMMARY_PREFIX

    sid = "prompt-before-earlier-reply"
    create_session(holder, sid, source="cli")
    earlier = [text for n in range(4) for text in (f"q{n}", f"a{n}")]
    for i, text in enumerate(earlier):
        append_message(holder, sid, "assistant" if i % 2 else "user", text)
    append_message(holder, sid, "user", "long question")
    append_message(holder, sid, "assistant", "step 1")
    rows = get_messages_as_conversation(holder, sid)
    prompt, reply = rows[-2], rows[1]
    carrier = {"role": "user", "content": f"{SUMMARY_PREFIX}\nearlier work\n\n{_SUMMARY_END_MARKER}\n\nlong question",
               "_compressed_summary": True, MESSAGE_UID: prompt[MESSAGE_UID]}
    archive_and_compact(holder, sid, [prompt, reply, carrier], carried_messages=[prompt, reply])
    append_message(holder, sid, "assistant", "final")

    for _ in range(2):
        assert rewind_user_turn(holder, sid, -1).live_text == "long question"
        # Main drops the carried a0 with the prompt it now follows; every other earlier message stays.
        visible = set(_compacted_visible_contents(holder, sid))
        assert set(earlier) - {"a0"} <= visible and not {"step 1", "final"} & visible
    assert "long question" not in visible


@pytest.mark.parametrize("path", ["undo", "replace"])
def test_an_earlier_turn_carried_under_new_ids_stays_when_a_later_turn_is_dropped(holder, path):
    """A context engine can carry rows without their message ids. The copies of turn 1, its tool step included,
    then look as new as turn 2's own steps, and they are the only rows that still show turn 1."""
    from persistence.sqlite.conversation._store.messages import archive_and_compact, replace_messages
    from session_rules.turns import MESSAGE_UID

    sid = f"carried-without-ids-{path}"
    create_session(holder, sid, source="cli")
    append_message(holder, sid, "user", "q1")
    append_message(holder, sid, "assistant", "", tool_calls=[
        {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}])
    append_message(holder, sid, "tool", "tool output 1", tool_call_id="call-1", tool_name="terminal")
    append_message(holder, sid, "assistant", "a1")
    append_message(holder, sid, "user", "q2")
    append_message(holder, sid, "assistant", "step 1")
    *turn_1, prompt, _step = get_messages_as_conversation(holder, sid)
    turn_1 = [{k: v for k, v in m.items() if k not in (MESSAGE_UID, "_row_id", "_db_persisted")} for m in turn_1]
    turn_1[2]["content"] = "[old tool output cleared]"
    archive_and_compact(holder, sid, [*turn_1, prompt, {"role": "assistant", "content": "summary 1"}],
                        carried_messages=[*turn_1, prompt])
    append_message(holder, sid, "assistant", "step 2")
    prompt = next(m for m in get_messages_as_conversation(holder, sid) if m["content"] == "q2")
    summary = {"role": "user", "content": "[CONTEXT COMPACTION] summary 2", "_compressed_summary": True}
    archive_and_compact(holder, sid, [summary, prompt], carried_messages=[prompt])
    append_message(holder, sid, "assistant", "a2")

    if path == "undo":
        assert rewind_user_turn(holder, sid, -1).rewound_count
    else:
        replace_messages(holder, sid, get_messages_as_conversation(holder, sid)[:1], archive_dropped=True)
    visible = _compacted_visible_contents(holder, sid)
    assert "q1" in visible and "a1" in visible and {"tool output 1", "[old tool output cleared]"} & set(visible)
    assert "a2" not in visible


def test_undo_reads_a_long_archived_chat_once_on_a_store_without_the_uid_index(holder):
    """A store that had history before the uid index never gets it, so a lookup per archived row reads the chat
    once per row: an undo that holds the write lock for minutes. Twice the rows may cost about twice the work."""
    from persistence.sqlite.conversation._store.compaction_display import retire_pre_compaction_rows

    def work(conn, rows: int) -> int:
        sid = f"long-{rows}"
        conn.execute("INSERT INTO sessions(id, source, started_at) VALUES (?, 'cli', 1)", (sid,))
        add = ("INSERT INTO messages(session_id, role, content, timestamp, active, compacted, message_uid) "
               "VALUES (?, ?, ?, 1, ?, ?, ?)")
        conn.executemany(add, [(sid, "assistant" if i % 2 else "user", f"row {i}", 0, 1, f"{sid}-{i}") for i in range(rows)])
        target = conn.execute(add, (sid, "user", "prompt", 1, 0, f"{sid}-{rows - 10}")).lastrowid
        ticks = [0]

        def tick() -> int:
            ticks[0] += 1
            return 0
        conn.set_progress_handler(tick, 100)
        try:
            retire_pre_compaction_rows(conn, sid, target)
        finally:
            conn.set_progress_handler(None, 0)
        assert conn.execute("SELECT COUNT(*) FROM messages WHERE session_id = ? AND active = 0 AND compacted = 0",
                            (sid,)).fetchone()[0] == 10
        return ticks[0]

    def both(conn):
        conn.execute("DROP INDEX IF EXISTS idx_messages_session_any_uid")
        return work(conn, 400), work(conn, 800)

    short, long = holder._execute_write(both)
    assert long < 3 * short


@pytest.mark.parametrize("call", CALLS)
def test_undoing_a_mixed_message_keeps_its_background_result_for_the_model(holder, call):
    """The terminal's /undo and edit hand back only the person's words, so the rewind keeps the result; /retry
    sends the whole text again and keeps nothing."""
    from session_rules.mixed_batches import INTERNAL_NOTIFICATION_FOOTER, joined_batch

    result = f"[Internal notification, not user input]\nBuild finished\n\n{INTERNAL_NOTIFICATION_FOOTER}"
    mixed = f"[User message]\nwhy is it slow?\n\n{result}"
    sid = f"mixed-{call}"
    _seed(holder, sid, turns=1)
    append_message(holder, sid, "user", mixed, display_metadata={"mixed_batch": joined_batch(mixed, ["why is it slow?"])})
    append_message(holder, sid, "assistant", "reply")

    outcome = _rewind_via(call, holder, sid, 1)
    assert outcome.live_view["display_content"] == "why is it slow?"
    stored = get_messages_as_conversation(holder, sid, include_row_ids=True)
    assert [m["content"] for m in stored] == ["q1", "a1", result]
    assert (outcome.prefix[-1]["content"], outcome.prefix[-1]["_row_id"]) == (result, stored[-1]["_row_id"])

    # The kept row is no turn of its own: the resent words are what the next undo takes back.
    append_message(holder, sid, "user", "why is it slow?")
    assert rewind_user_turn(holder, sid, -1).rewound_count == 1
    append_message(holder, sid, "user", mixed)
    assert rewind_user_turn(holder, sid, -1, require_retryable=True).live_text == mixed
    assert [m["content"] for m in get_messages_as_conversation(holder, sid)] == ["q1", "a1", result]
