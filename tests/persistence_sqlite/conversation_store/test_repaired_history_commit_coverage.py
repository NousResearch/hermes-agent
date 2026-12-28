"""The alternation repair's provenance keeps compaction from archiving rows the compressor never held.

Another surface appends rows after this process loaded its prefix. The held history is repaired
(dropped tool rows, merged users, folded assistants) and reloaded without row ids, so the commit has
to name each held row from the repair's records. Falling back to the watermark, or matching by text,
archives those unseen rows: they leave the model's history without being in the summary. A carried
tail must not leave its originals summarized beside the live copy either.
"""

import pytest

from session_rules.turns import repair_message_sequence
from agent.compaction.conversation_compression_archive import coverage_for_commit
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    get_active_message_watermark,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session

SUMMARY = "summary of the held rows"
UNSEEN = [("user", "UNSEEN_USER", {}), ("assistant", "UNSEEN_REPLY", {})]


def _call(call_id):
    return {"tool_calls": [{"id": call_id, "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]}


# behaviour -> (rows another surface writes before the held suffix, the held suffix, render the held
# suffix with gateway timestamps, rows written after the snapshot, the active rows expected after commit,
# how many held dicts the compaction carries verbatim)
CASES = {
    "partial_batch_notice_does_not_claim_unseen_rows": (
        UNSEEN, [("user", "U2", {}),
                 ("assistant", "batch", {"tool_calls": _call("a")["tool_calls"] + _call("b")["tool_calls"]}),
                 ("tool", "result a", {"tool_call_id": "a"}), ("user", "U3", {})], False, [],
        [SUMMARY, "UNSEEN_USER", "UNSEEN_REPLY"], 0),
    "timestamp_rendered_merged_user_names_its_run": (
        UNSEEN, [("user", "U2", {}), ("user", "U3", {}), ("assistant", "A3", {})], True, [],
        [SUMMARY, "UNSEEN_USER", "UNSEEN_REPLY"], 0),
    "dropped_row_is_named_not_a_watermark_fallback": (
        UNSEEN, [("user", "U2", {}), ("assistant", "A2", {}), ("tool", "ORPHAN", {"tool_call_id": "killed"}),
                 ("user", "U3", {}), ("assistant", "A3", {})], False, [],
        [SUMMARY, "UNSEEN_USER", "UNSEEN_REPLY"], 0),
    "composed_drops_record_the_original_row_once": (
        UNSEEN, [("user", "U2", {}), ("assistant", "tool setup", _call("z")),
                 ("tool", "answer z", {"tool_call_id": "z"}), ("assistant", "", _call("a")),
                 ("assistant", "", _call("b")), ("user", "U3", {}), ("assistant", "A3", {})], False, [],
        [SUMMARY, "UNSEEN_USER", "UNSEEN_REPLY"], 0),
    "users_adjacent_only_after_a_drop_skip_the_dropped_row": (
        UNSEEN, [("user", "U2", {}), ("tool", "orphan", {"tool_call_id": "orphan"}), ("user", "U3", {}),
                 ("assistant", "A3", {})], False, [],
        [SUMMARY, "UNSEEN_USER", "UNSEEN_REPLY"], 0),
    "folded_assistant_text_never_claims_a_later_row": (
        [], [("user", "U2", {}), ("assistant", "A2", {}), ("assistant", "A2b", {}), ("user", "U3", {}),
             ("assistant", "A3", {})], False, [("user", "UNSEEN_USER", {}), ("assistant", "A2\nA2b", {})],
        [SUMMARY, "UNSEEN_USER", "A2\nA2b"], 0),
    # Two equal orphans cannot be named apart, so the commit keeps the watermark: the carried tail's
    # rewind must widen by the rows counted behind A2, or A2's original stays summarized beside its copy.
    "watermark_tail_rewind_widens_by_rows_dropped_behind_a_carried_dict": (
        [], [("user", "U2", {}), ("assistant", "A2", {}), ("tool", "ORPHAN", {"tool_call_id": "killed"}),
             ("tool", "ORPHAN", {"tool_call_id": "killed"}), ("user", "U3", {}), ("assistant", "A3", {})],
        False, [], [SUMMARY, "A2", "U3", "A3"], 3),
}


@pytest.mark.parametrize("case", list(CASES))
def test_repaired_reload_commit_archives_only_held_rows(backend, scope_a, case):
    from gateway.run import _build_gateway_agent_history

    unseen, suffix, render, late, expected, tail_count = CASES[case]
    store = backend.open(scope_a)
    db = store.holder()
    create_session(db, "sid", source="test")
    append_message(db, "sid", "user", "U1")
    append_message(db, "sid", "assistant", "A1")
    held = get_messages_as_conversation(db, "sid", include_row_ids=True)
    for role, content, fields in [*unseen, *suffix]:
        append_message(db, "sid", role, content, **fields)
    held.extend(get_messages_as_conversation(db, "sid", include_row_ids=False)[2 + len(unseen):])
    watermark = get_active_message_watermark(db, "sid")
    repair_message_sequence(None, held)
    if render:
        held[2:], _ = _build_gateway_agent_history(held[2:], inject_timestamps=True)
    for role, content, fields in late:
        append_message(db, "sid", role, content, **fields)

    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    if case == "partial_batch_notice_does_not_claim_unseen_rows":
        from agent.compaction.conversation_compression_archive import commit_compaction

        # Carry batch + notice verbatim. The synthetic slot must neither rewind U2
        # out of recall nor turn into a real result on the next reload.
        tail = held[-4:]
        assert any(m.get("_projected_orphan") for m in tail)
        commit_compaction(db, store, "sid", [{"role": "user", "content": SUMMARY}, *tail],
                          watermark=watermark, tail_count=len(tail), covered_ids=covered, unresolved_held=unresolved)
        assert db._conn.execute("SELECT compacted FROM messages WHERE content='U2'").fetchone()[0] == 1
        restored = get_messages_as_conversation(db, "sid", repair_alternation=True)
        assert [m["tool_call_id"] for m in restored if m.get("_projected_orphan")] == ["b"]
        assert [row["content"] for row in get_messages(db, "sid")] == [
            SUMMARY, "batch", "result a", "U3", "UNSEEN_USER", "UNSEEN_REPLY"]
        return
    archive_and_compact(
        db, "sid", [{"role": "user", "content": SUMMARY}, *held[len(held) - tail_count:]],
        watermark=watermark, tail_count=tail_count, covered_ids=covered, unresolved_held=unresolved)

    live = [row["content"] for row in get_messages(db, "sid")]
    assert live == expected
    # A live row is never also summarized away: recall would return it twice.
    recalled = [row[0] for row in db._conn.execute(
        "SELECT content FROM messages WHERE session_id = 'sid' AND (active = 1 OR compacted = 1)").fetchall()]
    assert [recalled.count(content) for content in live] == [1] * len(live)
