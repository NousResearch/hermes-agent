"""Gateway title candidates retain provenance and reject nonnumeric suffixes."""

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


@pytest.mark.parametrize("title", ["Work", "100%_done"])
def test_candidates_rank_numeric_continuations_with_full_provenance(tmp_path, title):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        for sid, suffix in [("exact", ""), ("numbered", " #2"), ("archive", " #archive")]:
            seed_session(db, sid, "telegram", title=title + suffix, user_id="123", chat_id="123",
                         session_key="agent:main:telegram:dm:123", origin={"proof": "retained"})
        candidates = db.sessions.title_candidates(title)
        assert [row.session_id for row in candidates] == ["numbered", "exact"]
        assert all(row.user_id == "123" and row.origin == {"proof": "retained"} for row in candidates)
        assert db.sessions.resolve_by_title(title) == "numbered"


def test_canonical_bot_chat_never_resolves_a_numbered_sibling(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, "branch", "local", title="Bot Chat #2")
        assert db.sessions.title_candidates("Bot Chat") == ()
        seed_session(db, "canonical", "local", title="Bot Chat")
        assert [row.session_id for row in db.sessions.title_candidates("Bot Chat")] == ["canonical"]
