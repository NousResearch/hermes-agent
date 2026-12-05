"""Cross-process story of the shared fence — the convoy fix's other half (w3-03).

``SessionStore.fence_retired_routes`` is the verb the retire flow calls BEFORE deleting a
session row, precisely because a row deleted while a route still points at it re-arms the
convoy: the next ``SessionStore`` boot would import the route from the mirror (or reload it
from the DB, un-fenced) and the young-row age gate would protect the ghost for a whole
horizon. Until now the fence's cross-process behaviour was asserted only by inspection of
the load path — nothing seeded a launch-home routing row, ran the verb, and let a FRESH
process prove the skip. That is this test: memory, DB and mirror after the import, read
across a process boundary (the D7 form)."""
from __future__ import annotations

from gateway.config import Platform
from gateway.session import SessionSource
from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.helpers.durable import (
    add_to_mirror,
    fresh_process_read_back,
    make_store as _make_store,
    seed_route as _seed_route,
)


def _source() -> SessionSource:
    return SessionSource(platform=Platform.LOCAL, chat_id="cli", chat_name="CLI",
                         chat_type="dm", user_id="user-1")


def test_fencing_a_retired_session_skips_its_routes_in_a_fresh_store(
        tmp_path, monkeypatch):
    """Seed a launch-home routing row for a session that lives in a SECONDARY profile
    store, retire it the way the flow does — fence first (the add site's namespace plus
    ``main``, the two slots the session can be addressed by), then delete the row — and
    let a fresh interpreter boot the store. The legacy import must refuse the ghost:
    memory never publishes it, the DB row is gone, and the mirror loses it to the rewrite
    that the refusal itself triggers. Without the fence there is nothing to distinguish
    this route from a live one, and the fresh store would happily route to a deleted
    session."""
    store = _make_store(tmp_path, monkeypatch)
    entry = store.get_or_create_session(_source())
    proto = entry.to_dict()

    # A real sibling profile store that owns the doomed row: local, not main-named —
    # exactly the cross-profile multiplexed shape the convoy shipped for.
    (tmp_path / "profiles" / "other").mkdir(parents=True)
    other = open_persistence(profile_scope(home=tmp_path / "profiles" / "other"))
    other.sessions.create(NewSession(session_id=SessionId("x"), source="local"))

    store.close_all_db_handles()
    secondary = "agent:other:local:dm:x"
    main_slot = "agent:main:local:dm:x"
    _seed_route(store, secondary, "x", updated_at=1.0, proto=proto)
    _seed_route(store, main_slot, "x", updated_at=1.0, proto=proto)
    add_to_mirror(tmp_path / "sessions", secondary, "x", proto)
    add_to_mirror(tmp_path / "sessions", main_slot, "x", proto)

    store.fence_retired_routes(["x"], namespace="other")
    other.sessions.delete(SessionId("x"), media_root=str(tmp_path / "media"))
    other.close()
    store.close_all_db_handles()

    out = fresh_process_read_back(tmp_path, tmp_path / "sessions", gc_passes=1,
                                  horizon_s=3600, routing_scope=store._routing_scope())
    expected = {entry.session_key: entry.session_id}
    assert out["memory_after_load"] == expected  # the import skips both fenced slots
    assert out["db"] == expected
    assert out["mirror"] == expected
    assert out["gc_passes"] == [0]  # the fence already took the rows: the GC has nothing left
