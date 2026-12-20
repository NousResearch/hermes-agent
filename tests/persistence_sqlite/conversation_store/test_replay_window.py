"""Resume decoding: distinct user bursts stay linear, and the per-row index answers exactly like sqlite3.Row."""
import json
import sqlite3
from contextlib import closing
from typing import Any, cast

from persistence.sqlite.conversation._store import messages, replayed_user

COLUMNS = messages._CONVERSATION_ROW_COLUMNS.split(", ")


def _rows(db, specs, names=COLUMNS, lead="", tail=""):
    sql = "SELECT " + lead + ", ".join(f"? AS {name}" for name in names) + tail
    return [db.execute(sql, [spec.get(name.lower()) for name in names]).fetchone() for spec in specs]


def _decode(rows, include_ancestors=False, include_row_ids=False):
    return messages._rows_to_conversation(cast(Any, None), rows, session_id="s", include_ancestors=include_ancestors,
                                          repair_alternation=False, include_row_ids=include_row_ids)


def test_distinct_user_burst_is_linear_and_keeps_replay_rules(monkeypatch):
    calls = 0
    original = replayed_user._canonical_replayed_user_content

    def count(row):
        nonlocal calls
        calls += 1
        return original(row)

    monkeypatch.setattr(replayed_user, "_canonical_replayed_user_content", count)
    specs = [dict(id=i + 1, role="user", content=str(i), timestamp=i + 10) for i in range(100)]
    specs += [dict(id=101, role="assistant", content="", timestamp=201),
              dict(id=102, role="user", content="0", timestamp=202),  # adjacent duplicate through an empty reply
              dict(id=103, role="assistant", content="done", timestamp=203),
              dict(id=104, role="user", content="0", timestamp=204),  # a new ask after a substantive reply
              dict(id=105, role="user", content="1", timestamp=11)]  # an exact clone still wins across replies
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        result = _decode(_rows(db, specs), include_ancestors=True)
    assert calls <= 3 * len(specs)
    assert [m["timestamp"] for m in result] == [10, *range(12, 110), 201, 203, 204, 11]


def test_row_index_matches_sqlite_row_lookup_for_every_projection_shape():
    class Plain:  # not a sqlite3.Row, so the decoder reads through the Row's own name lookup
        def __init__(self, row):
            self.row = row

        def __getitem__(self, key):
            return self.row[key]

    def outcome(rows):
        try:
            return json.dumps(_decode(rows, include_row_ids=True))
        except Exception as exc:  # the error type is part of the parity
            return type(exc).__name__

    spec = dict(id=4, role="assistant", content="ok", reasoning="why", reasoning_content="", message_uid="uid")
    shapes = {
        "exact": (COLUMNS, "", ""), "reversed": (COLUMNS[::-1], "", ""),
        "case": ([n.upper() if n == "reasoning" else n for n in COLUMNS], "", ""),
        "duplicate": (COLUMNS, "", ", 'other' AS reasoning"),
        "case_duplicate_first": (COLUMNS, "'other' AS Reasoning, ", ""),
        "missing": ([n for n in COLUMNS if n != "reasoning"], "", ""),
    }
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        seen = {}
        for name, (names, lead, tail) in shapes.items():
            rows = _rows(db, [spec, spec], names, lead, tail)
            seen[name] = (outcome(rows), outcome([Plain(row) for row in rows]))
    assert all(fast == slow for fast, slow in seen.values()), seen
    assert '"reasoning": "why"' in seen["case"][0] and seen["missing"][0] == "IndexError"
