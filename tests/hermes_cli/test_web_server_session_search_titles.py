"""GET /api/sessions/search must match session titles, not only ids and FTS5 message content.

Regression for #66242: the search endpoint composed only
``search_sessions_by_id`` (id/lineage LIKE) with ``search_messages`` (FTS5 over
message content), so a term that lived solely in a manually-set
``sessions.title`` returned zero results. The DB layer already had title
matching — ``list_sessions_rich(search_query=...)`` LIKE-matches titles across
the whole compression chain — and the endpoint never called it. The fix
backfills remaining result slots through that existing helper via the same
add_lineage_result dedup path (content hits keep BM25 priority).

These tests drive a real state.db through the real route handler (no fake
DB) so the title lane is exercised end to end, including the SQLite
read-only connection the endpoint opens.
"""

import asyncio

import pytest

import hermes_cli.web_server_sessions as _web_server_sessions
import hermes_cli.web_routers.sessions as _rt_sessions
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def real_db(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        # A session whose message content never contains the search needle:
        # only its (manually set) title does.
        seed_session(db, "titled_session", "cli", model="m", title="Building the Modpack Server")
        seed_messages(db, "titled_session", {"role": "user", "content": "hello world"})
        # A content-matching session: the needle appears in message text only.
        seed_session(db, "content_session", "cli", model="m")
        seed_messages(db, "content_session", {"role": "user", "content": "modpack build notes"})
        # An unrelated session that must never surface.
        seed_session(db, "other_session", "cli", model="m")
        seed_messages(db, "other_session", {"role": "user", "content": "completely unrelated"})
        yield db


@pytest.fixture
def db_path_for_profile(real_db, tmp_path, monkeypatch):
    """Point the endpoint's profile DB opener at the real temp state.db."""
    monkeypatch.setattr(
        _web_server_sessions, "_session_db_path_for_profile", lambda profile: tmp_path / "state.db"
    )


def test_search_finds_session_by_partial_title(db_path_for_profile):
    """A term that appears ONLY in the title is findable (#66242); the snippet
    falls back to the session preview, and rows carry the same shape as id hits."""
    response = asyncio.run(_rt_sessions.search_sessions(q="Modpack", limit=20))
    ids = [row["session_id"] for row in response["results"]]
    assert "titled_session" in ids
    row = next(r for r in response["results"] if r["session_id"] == "titled_session")
    assert row["snippet"]  # preview or the title-match fallback text
    assert row["title"] == "Building the Modpack Server"


@pytest.mark.parametrize("query", ["modpack notes.\n", '"modpack build".', "build `modp`..."])
def test_search_ignores_a_closing_full_stop_and_backticks(db_path_for_profile, query):
    """The route adds a prefix star to each word, which would leave them inside the query (#146747)."""
    response = asyncio.run(_rt_sessions.search_sessions(q=query, limit=20))
    assert [row["session_id"] for row in response["results"]] == ["content_session"]


def test_search_title_lane_keeps_content_hits_priority(db_path_for_profile):
    """Content hits keep their BM25 priority; the title lane only fills
    remaining slots and dedupes by lineage root against earlier lanes."""
    response = asyncio.run(_rt_sessions.search_sessions(q="modpack", limit=20))
    ids = [row["session_id"] for row in response["results"]]
    assert set(ids) == {"content_session", "titled_session"}
    assert ids[0] == "content_session"  # FTS content hit outranks the title backfill
    assert "other_session" not in ids


def test_search_title_lane_respects_limit(db_path_for_profile):
    """The merged result stays capped at limit across all lanes."""
    response = asyncio.run(_rt_sessions.search_sessions(q="modpack", limit=1))
    assert len(response["results"]) == 1


def test_search_lists_a_rotated_chat_once(real_db, db_path_for_profile):
    """Rotation writes the continuation before it ends the parent, so start and end times cannot link the two."""
    seed_session(real_db, "chat", "cli")
    seed_messages(real_db, "chat", {"role": "user", "content": "quokka plan"})
    real_db.lineage.publish_compression_child("chat", CompressionChild("chat-2", "cli"),
                                              [NewMessage("user", "quokka summary")], require_compression_lease=False)
    results = asyncio.run(_rt_sessions.search_sessions(q="quokka", limit=10))["results"]
    assert [(row["session_id"], row["lineage_root"]) for row in results] == [("chat-2", "chat")]


def test_search_keeps_the_live_segment_and_the_subagents_of_an_old_rotated_chat(real_db, db_path_for_profile):
    """Later segments copy the /new marker, which stops the tip walk: the live one must still be listed."""
    seed_session(real_db, "mon", "cli")
    real_db.sessions.end("mon", "session_reset")
    seed_session(real_db, "tue", "cli", parent_session_id="mon", lineage_kind=SessionLineageKind.RESET)
    seed_session(real_db, "worker", "subagent", parent_session_id="tue")
    for sid in ("tue", "worker"):
        seed_messages(real_db, sid, {"role": "user", "content": "quokka plan"})
    real_db.lineage.publish_compression_child("tue", CompressionChild("tue-2", "cli", model_config={"_reset_from": "mon"}),
                                              [NewMessage("user", "quokka summary")], require_compression_lease=False)
    rows = {row["session_id"]: row["lineage_root"] for row in
            asyncio.run(_rt_sessions.search_sessions(q="quokka", limit=10))["results"]}
    assert rows == {sid: sid for sid in ("tue", "tue-2", "worker")}


def test_newest_orders_content_before_cutoff_and_keeps_exact_id_first(real_db, db_path_for_profile):
    for i in range(55):
        sid = f"old_{i}"
        seed_session(real_db, sid, "cli")
        seed_messages(real_db, sid, {"role": "user", "content": "migration " * 6, "timestamp": 100 + i})
    seed_session(real_db, "recent_hit", "cli")
    seed_messages(real_db, "recent_hit", {"role": "user", "content": "migration " + "context " * 20,
                                           "timestamp": 500})

    def top(**opts):
        return asyncio.run(_rt_sessions.search_sessions(q="migration", limit=1, **opts))["results"][0]["session_id"]

    assert top().startswith("old_")
    assert top(sort="newest") == "recent_hit"
    seed_session(real_db, "migration", "cli")
    assert top(sort="newest") == "migration"
