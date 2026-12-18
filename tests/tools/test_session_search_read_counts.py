"""Discovery walks each scanned session's lineage once per call, and reads storage state only for the asking lineage."""
import collections
import json

import pytest

from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


class _Counting:
    def __init__(self, inner, calls, ns=None):
        self._inner, self._calls, self._ns = inner, calls, ns

    def __getattr__(self, name):
        value = getattr(self._inner, name)
        if self._ns is None:
            return _Counting(value, self._calls, name) if name in ("sessions", "messages") else value
        if not callable(value):
            return value

        def wrapped(*args, **kwargs):
            self._calls[(self._ns, name, args[0] if args else None)] += 1
            return value(*args, **kwargs)
        return wrapped


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        prev = None
        for depth in range(4):  # a 4-hop compression lineage holding many matches
            sid = f"deep_{depth}"
            seed_session(db, sid, "cli")
            seed_messages(db, sid, *({"role": "user", "content": f"deploy kraken step {i}"} for i in range(15)))
            raw_holder(db)._execute_write(lambda c, sid=sid, prev=prev, depth=depth: c.execute(
                "UPDATE sessions SET parent_session_id=?, end_reason=? WHERE id=?",
                (prev, "compression" if depth < 3 else None, sid)))
            prev = sid
        for k in range(3):
            seed_session(db, f"other_{k}", "cli")
            seed_messages(db, f"other_{k}", {"role": "user", "content": "deploy kraken elsewhere " + "unrelated filler words " * 30})
    with open_persistence_reader(tmp_path) as reader:
        yield reader


def test_discovery_reads_each_session_row_a_bounded_number_of_times(store):
    calls = collections.Counter()
    out = json.loads(session_search(query="deploy kraken", limit=3, persistence=_Counting(store, calls)))
    assert out["success"] and out["count"] == 3
    per_session = {k[2]: v for k, v in calls.items() if k[:2] == ("sessions", "get")}
    # One lineage walk per distinct scanned session plus hydration/title lookups — not one walk per FTS row.
    assert max(per_session.values()) <= 6, per_session
    # No asking session: compaction state is never consulted.
    assert not any(k[:2] == ("messages", "message_storage_state") for k in calls), calls

