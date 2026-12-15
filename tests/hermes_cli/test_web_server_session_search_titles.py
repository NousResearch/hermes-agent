"""GET /api/sessions/search must match session titles, not only ids and FTS5 message content.

Regression for #66242: the search endpoint composed only
``search_sessions_by_id`` (id/lineage LIKE) with ``search_messages`` (FTS5 over
message content), so a term that lived solely in a manually-set
``sessions.title`` returned zero results. The DB layer already had title
matching — ``list_sessions_rich(search_query=...)`` LIKE-matches titles across
the whole compression chain — and the endpoint never called it. The fix
originally backfilled remaining slots through that helper. Regression for
#151685: all title matches outrank content hits while id hits stay first.

These tests drive a real state.db through the real route handler (no fake
DB) so the title lane is exercised end to end, including the SQLite
read-only connection the endpoint opens.

Lane precedence (see :func:`hermes_cli.web_routers.sessions.search_sessions`):
id hits, then exact/prefix/substring title hits, then bm25 content hits.
Rows matched only by id via the title helper retain tail precedence.
"""

import asyncio
import threading
from types import SimpleNamespace

import pytest

import hermes_cli.web_server_sessions as _web_server_sessions
import hermes_cli.web_routers.sessions as _rt_sessions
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


def test_search_partial_title_match_outranks_content_hit(db_path_for_profile):
    """A mid-title match outranks content, with deduplication by lineage root."""
    response = asyncio.run(_rt_sessions.search_sessions(q="modpack", limit=20))
    ids = [row["session_id"] for row in response["results"]]
    assert set(ids) == {"content_session", "titled_session"}
    assert ids[0] == "titled_session"  # title match precedes a message-only hit
    assert "other_session" not in ids


def test_search_title_lane_respects_limit(db_path_for_profile):
    """The merged result stays capped at limit across all lanes."""
    response = asyncio.run(_rt_sessions.search_sessions(q="modpack", limit=1))
    assert len(response["results"]) == 1


def test_search_title_lane_runs_off_event_loop(db_path_for_profile, monkeypatch):
    """The title backfill runs on the endpoint's worker thread, not the loop
    thread (#60747 discipline): the whole _search body already runs in
    asyncio.to_thread, so the real store calls must never land on the loop."""
    loop_thread = threading.get_ident()
    db_threads: list[int] = []
    real_open = _rt_sessions._open_session_db_for_profile

    def spy_open(profile, *, read_only):
        store = real_open(profile, read_only=read_only)

        def search_messages(*args, **kwargs):
            db_threads.append(threading.get_ident())
            return store.search.search_messages(*args, **kwargs)

        return SimpleNamespace(sessions=store.sessions, lineage=store.lineage,
                               search=SimpleNamespace(search_messages=search_messages), close=store.close)

    monkeypatch.setattr(_rt_sessions, "_open_session_db_for_profile", spy_open)
    asyncio.run(_rt_sessions.search_sessions(q="Modpack", limit=20))
    assert db_threads
    assert all(tid != loop_thread for tid in db_threads)


@pytest.fixture
def ranked_db(real_db, db_path_for_profile):
    """Title hits that rank exact and mid-title, each with a *different* session holding a real
    bm25 message-content hit for the same needle, so both lanes fire and only lane ORDER decides."""
    for sid, title, content in (
        ("doc_a", "Quetzalcoatl", "sidebar only"),
        ("doc_b", None, "the Quetzalcoatl expedition log"),
        ("doc_e", "Notes on the Wandering Albatross", "sidebar only"),
        ("doc_f", None, "wandering route over the ridge"),
    ):
        seed_session(real_db, sid, "cli", model="m", **({"title": title} if title else {}))
        seed_messages(real_db, sid, {"role": "user", "content": content})
    return real_db


@pytest.mark.parametrize(("needle", "title_hit"), [("Quetzalcoatl", "doc_a"), ("Wandering", "doc_e")])
def test_search_title_match_wins_the_only_slot(ranked_db, needle, title_hit):
    """With one slot an exact or mid-title match wins it; the content lane used to fill `limit`
    first and starve the title lane entirely."""
    response = asyncio.run(_rt_sessions.search_sessions(q=needle, limit=1))
    assert [row["session_id"] for row in response["results"]] == [title_hit]


def test_search_exact_title_beats_newer_partial_titles_at_limit(real_db, db_path_for_profile):
    """The exact title is older than `limit` newer chats that merely contain the word; it still wins slot one."""
    seed_session(real_db, "exact_old", "cli", model="m", title="Zorblax")
    seed_messages(real_db, "exact_old", {"role": "user", "content": "hi"})
    for i in range(10):
        sid = f"partial_{i}"
        seed_session(real_db, sid, "cli", model="m", title=f"Notes on Zorblax {i}")
        seed_messages(real_db, sid, {"role": "user", "content": "hi"})
    response = asyncio.run(_rt_sessions.search_sessions(q="Zorblax", limit=1))
    assert [r["session_id"] for r in response["results"]] == ["exact_old"]
