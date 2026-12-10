"""In-place/rotation compaction persists the user's authored text, not the model-view stamp (#166805).

With ``gateway.message_timestamps.enabled`` the gateway renders a leading ``[Tue ... ]`` prefix onto
earlier user rows for the model's view; replay re-applies it from the stored row's timestamp. The
in-memory compaction list holds that rendered text, and the commit used to write it verbatim: the
transcript row became the prefixed copy, so readers saw the timestamp as part of what the person
wrote. The commit passes every compacted row through ``durable_compaction_messages`` first.
"""

from __future__ import annotations

import pytest

from gateway.message_timestamps import render_user_content_with_timestamp
from persistence.conversation.messages import CompactionResult

STAMP = 1_700_000_000.0


def _rendered(text: str) -> str:
    rendered = render_user_content_with_timestamp(text, STAMP)
    assert rendered != text  # the toggle-on rendering really adds the prefix
    return rendered


def test_durable_compaction_messages_strips_only_the_model_view_prefix():
    from agent.conversation_compression_archive import durable_compaction_messages

    stamped = _rendered("testing: the dashboard is slow")
    messages = [
        {"role": "user", "content": stamped, "timestamp": STAMP, "_row_id": 7},
        {"role": "assistant", "content": stamped},  # an assistant quote of the stamp is not authored text
        {"role": "user", "content": "clean user text"},
        {"role": "user", "content": [{"type": "text", "text": "multimodal"}]},
        {"role": "tool", "content": "tool output"},
    ]
    durable = durable_compaction_messages(messages)

    assert durable[0]["content"] == "testing: the dashboard is slow"
    assert durable[0]["timestamp"] == STAMP and durable[0]["_row_id"] == 7  # durability fields kept
    assert durable[1] is messages[1]
    assert durable[2] is messages[2]  # already clean: same object, no needless copy
    assert durable[3] is messages[3]
    assert durable[4] is messages[4]
    # The live list is the model's view and keeps the rendered prefix.
    assert messages[0]["content"] == stamped


def test_commit_compaction_writes_clean_rows_and_leaves_the_model_view_alone():
    from agent.conversation_compression_archive import commit_compaction

    stamped = _rendered("hello there")
    messages = [{"role": "user", "content": stamped}, {"role": "assistant", "content": "ack"}]
    written: list = []

    class _Messages:
        def compact(self, _session_id, replacement, **_kwargs):
            written.extend(replacement)
            return CompactionResult(active_count=len(messages), rows=())

    class _Persistence:
        messages = _Messages()

    commit_compaction(None, _Persistence(), "session-1", messages)

    assert [m.role for m in written] == ["user", "assistant"]
    assert written[0].content == "hello there"
    assert messages[0]["content"] == stamped  # live/model view untouched


def test_commit_compaction_legacy_session_db_writes_clean_rows():
    from agent.conversation_compression_archive import commit_compaction

    stamped = _rendered("legacy path")
    messages = [{"role": "user", "content": stamped, "timestamp": STAMP}]
    written: list = []

    class _SessionDb:
        def archive_and_compact(self, _session_id, compacted_messages, **_kwargs):
            written.extend(compacted_messages)

    commit_compaction(_SessionDb(), None, "session-1", messages)

    assert written[0]["content"] == "legacy path"
    assert written[0]["timestamp"] == STAMP
    assert messages[0]["content"] == stamped
