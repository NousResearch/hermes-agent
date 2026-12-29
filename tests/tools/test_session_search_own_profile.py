"""Naming one's own profile in ``session_search`` is the same recall as omitting it."""

import json
from pathlib import Path

import pytest

from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.session_search_tool import session_search


def _seed(home: Path) -> dict[str, int]:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "past", "cli")
        seed_messages(db, "past", {"role": "user", "content": "basalt relay decision: use copper"})
        seed_session(db, "me", "cli")
        seed_messages(db, "me", {"role": "user", "content": "archived basalt relay note"})
        db.messages.compact("me", [NewMessage.from_live({"role": "user", "content": "[CONTEXT COMPACTION] s"})])
        seed_messages(db, "me", {"role": "user", "content": "what was the basalt relay decision"})
        rows = db.messages.read_around("me", 2, window=20).window
    return {"archived": rows[0].id, "live": rows[-1].id}


@pytest.fixture
def ids(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root / "profiles" / "eva"))
    # The default profile holds the same session ids, as a cloned profile does.
    ids = _seed(root / "profiles" / "eva")
    assert _seed(root) == ids
    return ids


def _ask(**kwargs) -> dict:
    return json.loads(session_search(current_session_id="me", **kwargs))


@pytest.mark.parametrize("shape", [
    {}, {"query": "what was the basalt relay decision"}, {"query": "basalt relay", "session_id": "me"},
    {"session_id": "me", "around_message_id": "live"}, {"session_id": "me", "around_message_id": "archived"},
    {"session_id": "me"}], ids=["browse", "discover", "in-session", "scroll-live", "scroll-archived", "read"])
def test_own_profile_named_explicitly_matches_implicit(ids, shape):
    if "around_message_id" in shape:
        shape = {**shape, "around_message_id": ids[shape["around_message_id"]]}
    implicit = _ask(**shape)
    assert _ask(**shape, profile="eva") == implicit
    if "session_id" in shape:
        assert _ask(**{**shape, "session_id": "eva/me"}) == implicit


def test_own_link_scroll_rejects_live_rows_but_serves_archived_ones(ids):
    live = _ask(session_id="eva/me", around_message_id=ids["live"])
    assert live["success"] is False and "active context" in live["error"]
    assert _ask(session_id="eva/me", around_message_id=ids["archived"])["success"] is True


def test_another_profile_with_the_same_session_id_is_not_the_callers_context(ids):
    result = _ask(session_id="default/me", around_message_id=ids["live"])
    assert result["success"] is True
    assert "me" in [r["session_id"] for r in _ask(profile="default")["results"]]
