"""The all-profiles session list reads a first-message preview only for the rows it returns, opening each store once."""

import sqlite3
import time

import pytest
from starlette.testclient import TestClient

from hermes_cli.web_routers import profiles as routes
from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app
from persistence.core.identity import SessionId
from persistence.sqlite._state import common, readpool
from persistence.sqlite.conversation._store import portability, sessions
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def listing(_isolate_hermes_home, monkeypatch, tmp_path):
    """``get(url)`` over two profiles, plus the previews SQL built and the stores opened and closed for it."""
    homes = [("default", tmp_path / "a"), ("worker", tmp_path / "b")]
    monkeypatch.setattr(routes, "_profile_targets", lambda label: homes)
    for n, (name, home) in enumerate(homes):
        home.mkdir()
        with open_persistence(profile_scope(home=home)) as store:
            for i in range(5):
                # The last chat is a fork whose own first message is newer than the fork.
                fork, at = i == 4, time.time() + 100 + n if i == 4 else 1000.0 + 10 * i + n
                seed_session(store, f"{name}-{i}", "cli", **({"model_config": {"_branched_from": f"{name}-0"}} if fork else {}))
                seed_messages(store, f"{name}-{i}", {"role": "user", "content": f"ask {name}-{i}", "timestamp": at})
    built, opened, closed = [], [], []
    shape, open_store = common._shape_preview, routes._open_session_db_at_path

    def spy(raw):
        if raw is not None:
            built.append(raw)
        return shape(raw)

    def counting_open(path, **kw):
        store = open_store(path, **kw)
        opened.append(path)
        close = store.close
        monkeypatch.setattr(store, "close", lambda: (closed.append(path), close())[1], raising=False)
        return store

    for module in (common, sessions, portability):
        monkeypatch.setattr(module, "_shape_preview", spy)
    monkeypatch.setattr(routes, "_open_session_db_at_path", counting_open)
    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    def get(query):
        for seen in (built, opened, closed):
            seen.clear()
        return client.get(f"/api/profiles/sessions?profile=all&{query}").json()

    return get, built, opened, closed


def _page(body):
    return [(row["id"], row["preview"], row.get("first_branch_message")) for row in body["sessions"]]


PAGE = [("worker-4", "ask worker-4", "ask worker-4"), ("default-4", "ask default-4", "ask default-4"),
        ("worker-3", "ask worker-3", None)]


def test_page_builds_its_own_previews_only_and_opens_each_store_once(listing):
    get, built, opened, closed = listing
    body = get("limit=3")
    assert not body["errors"]
    assert _page(body) == PAGE
    # Each returned row once, plus the two forks' first branch message.
    assert len(built) == 5
    assert len(opened) == 2 and sorted(closed) == sorted(opened)
    assert [row["id"] for row in get("limit=3&search=ask default-0")["sessions"]] == ["default-0"]


def test_scarce_descriptors_hold_no_store_open(listing, monkeypatch):
    get, _built, opened, closed = listing
    monkeypatch.setattr(readpool, "_open_fd_count", lambda: -1)
    monkeypatch.setattr(routes, "_add_previews", lambda *a: pytest.fail("a store was held open"))
    assert _page(get("limit=3")) == PAGE
    assert sorted(closed) == sorted(opened)


def _between_reads(monkeypatch, act):
    """Run ``act()`` once, after the rows of every profile were read and before the first preview read."""
    add, pending = routes._add_previews, [act]

    def hooked(store, rows):
        if pending:
            pending.pop()()
        return add(store, rows)

    monkeypatch.setattr(routes, "_add_previews", hooked)


def _edit(home, sid, text):
    with sqlite3.connect(home / "state.db") as conn:
        conn.execute("UPDATE sessions SET title = ? WHERE id = ?", (text, sid))
        conn.execute("UPDATE messages SET content = ? WHERE session_id = ?", (text, sid))
    conn.close()


@pytest.mark.parametrize("query", ["limit=3", "limit=3&max_messages=9"])
def test_a_write_between_the_reads_never_mixes_an_old_row_with_a_new_preview(listing, monkeypatch, tmp_path, query):
    get, _built, opened, closed = listing
    _between_reads(monkeypatch, lambda: _edit(tmp_path / "b", "worker-3", "edited"))
    body = get(query)
    assert not body["errors"]
    assert [(row["title"], row["preview"]) for row in body["sessions"] if row["id"] == "worker-3"] == [("edited", "edited")]
    # Only the profile that changed was opened again.
    assert sorted(path.parent.name for path in opened) == ["a", "b", "b"] and sorted(closed) == sorted(opened)
    assert body == get(query)


def test_a_chat_deleted_between_the_reads_brings_in_the_next_ones_with_previews(listing, monkeypatch, tmp_path):
    get, _built, opened, closed = listing

    def delete():
        with open_persistence(profile_scope(home=tmp_path / "b")) as store:
            for sid in ("worker-4", "worker-3"):
                assert store.sessions.delete(SessionId(sid), media_root=tmp_path)

    _between_reads(monkeypatch, delete)
    body = get("limit=3")
    assert not body["errors"]
    assert _page(body) == [("default-4", "ask default-4", "ask default-4"), ("default-3", "ask default-3", None),
                           ("worker-2", "ask worker-2", None)]
    assert body["profile_totals"] == {"default": 5, "worker": 3}
    assert sorted(closed) == sorted(opened)
    assert body == get("limit=3")


def test_a_failed_preview_read_falls_back_to_the_one_read_listing(listing, monkeypatch, tmp_path):
    get, _built, opened, closed = listing

    def broken(store, rows):
        raise sqlite3.OperationalError("disk I/O error")

    with monkeypatch.context() as failing:
        failing.setattr(routes, "_add_previews", broken)
        body = get("limit=3")
        assert not body["errors"] and _page(body) == PAGE
        assert len(opened) == 4 and sorted(closed) == sorted(opened)

    # A store that cannot be read any more loses its rows and is reported, as when its only read fails.
    def lose():
        with sqlite3.connect(tmp_path / "b" / "state.db") as conn:
            conn.execute("ALTER TABLE messages RENAME TO lost")
        conn.close()

    _between_reads(monkeypatch, lose)
    body = get("limit=3")
    assert [error["profile"] for error in body["errors"]] == ["worker"]
    assert [row["id"] for row in body["sessions"]] == ["default-4", "default-3", "default-2"]
    assert body["profile_totals"] == {"default": 5}
    assert sorted(closed) == sorted(opened)
    assert body == get("limit=3")
