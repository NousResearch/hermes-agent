"""Only results that show bookends pay for reading them."""
import json
from unittest.mock import patch

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


@pytest.mark.parametrize("detail, shown", [("adaptive", 1), ("full", 3)])
def test_only_results_with_bookends_read_them(tmp_path, detail, shown):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "s", "cli")
        seed_messages(db, "s", *({"role": role, "content": f"{role} {i}" + (" needleword" if role == "user" and i in (20, 25, 30) else "")}
                                 for i in range(50) for role in ("user", "assistant")))
        reads, read = [], type(db.messages).read_anchored_view

        def spy(self, *args, **kwargs):
            view = read(self, *args, **kwargs)
            reads.append(bool(view.bookend_start or view.bookend_end))
            return view

        with patch.object(type(db.messages), "read_anchored_view", spy):
            out = json.loads(session_search(query="needleword", session_id="s", limit=3, detail=detail, persistence=db))["results"]
    assert len(out) == len(reads) == 3
    assert [bool(r["bookend_start"] and r["bookend_end"]) for r in out] == reads
    assert sum(reads) == shown
