"""A held message is its ``message_uid``, not its text, when an in-place compaction decides what it summarized.

A gateway reload carries no ``_row_id`` and renders timestamps into prompts. When the chat repeats itself,
text cannot say which row a held message is, and giving up on the proof archives messages another surface
wrote after the load: they leave the model's history without being in the summary.
"""

import pytest

from agent.compaction.conversation_compression_archive import coverage_for_commit
from gateway.run import _build_gateway_agent_history
from persistence.sqlite.conversation._store.messages import (
    append_message, archive_and_compact, get_active_message_watermark, get_messages, get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session

SUMMARY = {"role": "user", "content": "SUMMARY"}
CHAT = [("user", "first"), ("assistant", "start"), *[("user", "again"), ("assistant", "same")] * 2]


def _loaded(db):
    create_session(db, "sid", source="telegram")
    for role, content in CHAT:
        append_message(db, "sid", role, content)
    held, _ = _build_gateway_agent_history(
        get_messages_as_conversation(db, "sid", repair_alternation=True), inject_timestamps=True)
    assert held[0]["content"] != "first"  # the replay renders a timestamp into the prompt
    return held


def _compact(store, db, held, tail_count):
    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    archive_and_compact(
        db, "sid", [dict(SUMMARY), *map(dict, held[len(held) - tail_count:])], tail_count=tail_count,
        watermark=get_active_message_watermark(db, "sid"), covered_ids=covered, unresolved_held=unresolved)


@pytest.mark.parametrize("edited", [None, 0, 4], ids=["no_edit", "edit_in_summary", "edit_in_kept_tail"])
def test_repeated_text_keeps_what_another_surface_wrote_after_the_load(backend, scope_a, edited):
    store = backend.open(scope_a)
    db = store.holder()
    held = _loaded(db)
    rows = get_messages(db, "sid")
    append_message(db, "sid", "user", "BRIEF")
    if edited is not None:
        db._execute_write(lambda conn: conn.execute(
            "UPDATE messages SET content = 'EDITED' WHERE id = ?", (rows[edited]["id"],)))

    _compact(store, db, held, tail_count=2)

    live = [row["content"] for row in get_messages(db, "sid")]
    assert live == ["SUMMARY", held[-2]["content"], "same", *(["EDITED"] if edited is not None else []), "BRIEF"]
    # Every summarized message stays in recall: none is hidden in place of a kept message's original.
    archived = {row["id"] for row in get_messages(db, "sid", include_inactive=True) if row["compacted"]}
    assert archived == {row["id"] for index, row in enumerate(rows[:4]) if index != edited}


def test_an_unsaved_prompt_repeating_earlier_text_keeps_the_proof(backend, scope_a):
    store = backend.open(scope_a)
    db = store.holder()
    held = [*_loaded(db), {"role": "user", "content": "again", "message_uid": "not-saved-yet"}]
    append_message(db, "sid", "user", "BRIEF")

    _compact(store, db, held, tail_count=0)

    assert [row["content"] for row in get_messages(db, "sid")] == ["SUMMARY", "BRIEF"]
