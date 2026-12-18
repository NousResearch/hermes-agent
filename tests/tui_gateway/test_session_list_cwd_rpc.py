"""``session.list`` forwards each session's working directory so clients can scope imports."""

import pytest

import tui_gateway.server as srv
import tui_gateway.methods_session
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def db(tmp_path, monkeypatch):
    database = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr(srv, "_get_db", lambda: database)
    try:
        yield database
    finally:
        database.close()


def test_session_list_projects_cwd(db):
    holder = raw_holder(db)
    seed_session(db, "cwd1", "cli")
    holder._execute_write(lambda conn: conn.execute("UPDATE sessions SET cwd=? WHERE id=?", ("/tmp/project-a", "cwd1")))
    seed_messages(db, "cwd1", {"role": "user", "content": "hello"})
    rows = srv._methods["session.list"](1, {})["result"]["sessions"]
    by_id = {row["id"]: row for row in rows}
    assert by_id["cwd1"]["cwd"] == "/tmp/project-a"
