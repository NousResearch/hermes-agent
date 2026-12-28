"""A title match reads only the rows it can show, and nothing at all when a filter drops it."""
import json
from unittest.mock import patch

import pytest

from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "long", "cli", title="release plan")
        seed_messages(db, "long", *({"role": "user", "content": f"row {i}"} for i in range(30)),
                      *({"role": "tool", "content": f"tail {i}", "tool_call_id": "x"} for i in range(9)))
    with open_persistence_reader(tmp_path) as reader:
        yield reader


def _run(store, **kw):
    cls, read, rows = type(store.messages), type(store.messages).read_transcript, []

    def counting(self, *a, **k):
        got = read(self, *a, **k)
        rows.append(len(got))
        return got
    with patch.object(cls, "read_transcript", counting):
        return json.loads(session_search(query="release plan", persistence=store, **kw)), sum(rows)


def test_title_match_pages_head_and_tail(store):
    out, rows = _run(store)
    [hit] = out["results"]
    assert rows <= 8
    assert [m["content"] for m in hit["messages"]] == [f"row {i}" for i in range(6)]
    assert [m["content"] for m in hit["bookend_start"]] == ["row 0", "row 1", "row 2"]
    assert [m["content"] for m in hit["bookend_end"]] == ["row 27", "row 28", "row 29"]
    assert hit["link"].endswith("/long")


@pytest.mark.parametrize("kw", [{"exclude_session_ids": ["long"]}, {"after": "2999-01-01"}, {"before": "2001-01-01"}])
def test_filtered_title_match_reads_no_transcript(store, kw):
    out, rows = _run(store, **kw)
    assert out["results"] == [] and rows == 0


def test_view_failure_still_counts_the_whole_transcript(store):
    with patch.object(type(store.messages), "read_anchored_view", side_effect=RuntimeError("boom")):
        out, _ = _run(store)
    [hit] = out["results"]
    assert (len(hit["messages"]), hit["messages_after"]) == (5, 34)
    assert [m["content"] for m in hit["bookend_end"]] == ["tail 6", "tail 7", "tail 8"]
