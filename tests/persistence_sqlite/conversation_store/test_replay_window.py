"""Replay adjacency is bounded by assistant replies, not by tool or empty rows."""
from persistence.sqlite.conversation._store import replayed_user


def test_distinct_burst_and_replays(monkeypatch):
    calls = 0
    original = replayed_user._canonical_replayed_user_content

    def count(row):
        nonlocal calls
        calls += 1
        return original(row)

    monkeypatch.setattr(replayed_user, "_canonical_replayed_user_content", count)
    index = replayed_user.ReplayUserIndex()
    rows = []

    def add(role, text, timestamp):
        row = dict(role=role, content=text, timestamp=timestamp)
        if not index.skip(rows, row):
            rows.append(row)

    for i in range(100):
        add("user", str(i), i)
    assert calls <= 200
    add("assistant", "", 101)
    add("user", "0", 102)  # adjacent duplicate through an empty reply
    add("assistant", "done", 103)
    add("user", "0", 104)  # a new ask after a reply
    add("user", "1", 1)  # exact clone still replaces the earlier row across replies
    assert [r["timestamp"] for r in rows] == [0, *range(2, 100), 101, 103, 104, 1]

def test_decode_reads_optional_columns_once():
    from collections import Counter
    from typing import Any, cast

    from persistence.sqlite.conversation._store import messages

    counts = Counter()

    class Row(dict):
        def __getitem__(self, name):
            counts[name] += 1
            return self.get(name)

    row = Row(role="assistant", content="text", timestamp=1, reasoning="why", finish_reason="stop")
    result = messages._rows_to_conversation(
        cast(Any, None), [row], session_id="s", include_ancestors=False, repair_alternation=False
    )
    assert result[0]["reasoning"] == "why"
    assert counts["reasoning"] == counts["timestamp"] == counts["role"] == 1
