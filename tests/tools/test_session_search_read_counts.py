"""Discovery reads compaction state only for the asking session's lineage (or its own id), and
a single transient metadata read failure never changes what a call returns."""
import collections
import json
import sqlite3
from typing import Any
from unittest.mock import patch

import pytest

from persistence.conversation.messages import NewMessage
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
        # Fault fixtures: a child whose first hit is a recall-only echo, and a session whose
        # in-place compacted (archived) rows match the query.
        seed_session(db, "parent", "cli")
        seed_session(db, "echochild", "cli", parent_session_id="parent")
        seed_messages(db, "echochild", {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call", "type": "function", "function": {
                "name": "session_search", "arguments": json.dumps({"query": "recallprobe"})}}]},
            {"role": "user", "content": "recallprobe evidence"}, {"role": "user", "content": "recallprobe more"})
        seed_session(db, "current", "cli", parent_session_id="parent")
        seed_messages(db, "current", *({"role": "user", "content": f"archiveprobe {i}"} for i in range(2)))
        db.messages.compact("current", [NewMessage.from_live({"role": "assistant", "content": "summary"})])
        seed_messages(db, "current", {"role": "user", "content": "archiveprobe live"})
        raw_holder(db)._execute_write(lambda c: c.execute("UPDATE messages SET timestamp=1700000000+id"))
    with open_persistence_reader(tmp_path) as reader:
        yield reader


def test_compaction_state_is_read_only_for_the_asking_lineage(store):
    calls = collections.Counter()
    out = json.loads(session_search(query="deploy kraken", limit=3, persistence=_Counting(store, calls)))
    assert out["success"] and out["count"] == 3
    assert not any(k[:2] == ("messages", "message_storage_state") for k in calls), calls
    calls.clear()
    out = json.loads(session_search(query="deploy kraken", limit=3, current_session_id="other_0",
                                    persistence=_Counting(store, calls)))
    assert out["success"]
    # Only other_0's own matching row is checked, never the 60 rows of the unrelated lineage.
    assert sum(v for k, v in calls.items() if k[:2] == ("messages", "message_storage_state")) <= 1, calls


@pytest.mark.parametrize("query,kwargs,fail_sid,nth", [
    ("recallprobe", {"exclude_session_ids": ["parent"]}, "echochild", 1),
    ("recallprobe", {"current_session_id": "parent"}, "echochild", 1),
    ("recallprobe", {}, "echochild", 1),
    ("archiveprobe", {"current_session_id": "current", "sort": "newest"}, "current", 1),
    ("archiveprobe", {"current_session_id": "current", "sort": "newest"}, "current", 2),
])
def test_one_transient_session_read_failure_does_not_change_results(store, query, kwargs, fail_sid, nth):
    call_kwargs: dict[str, Any] = {"sort": "oldest", **kwargs}
    clean = session_search(query=query, persistence=store, **call_kwargs)
    get, seen = type(store.sessions).get, []

    def flaky(self, sid, *a, **kw):
        seen.append(sid)
        if sid == fail_sid and seen.count(sid) == nth:
            raise sqlite3.OperationalError("single transient read error")
        return get(self, sid, *a, **kw)

    with patch.object(type(store.sessions), "get", flaky):
        faulted = session_search(query=query, persistence=store, **call_kwargs)
    assert seen.count(fail_sid) >= nth  # the fault actually fired
    assert json.loads(faulted) == json.loads(clean)
