"""A local (tui) session whose row stayed open (``ended_at`` NULL) after its viewer vanished is
listed as resumable by the stored picker.

An unclean viewer exit (a killed terminal, a dropped socket, a stop before the orphan sweep stamped
the row) leaves the row open with no live runtime: it is in neither feed — not live, and the stored
picker's ``_stored_closed`` required ``ended_at IS NOT NULL`` — so the switcher stopped offering it.
"""

import pytest

from gateway.session_contract import SessionActor
from gateway.session_persistence import authority_persistence
from tests.fixtures.storage_read import session_row

_CAPS = frozenset({"session:create", "session:submit", "session:read", "session:control"})


async def _owner(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from persistence_assembly import open_persistence, profile_scope

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions"))
    db = open_persistence(profile_scope(home=tmp_path))
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner", persistence=db)
    return runner, authority, db


def _viewer():
    return SessionActor("test-owner", "default", _CAPS, "viewer")


def _create(authority, request_id="r"):
    from gateway.session_local import create_local_session
    return create_local_session(authority, _viewer(),
                                dict(request_id=request_id, source="tui", model="fixture", toolsets=[]))


def _store_records(authority, session_id):
    store = authority_persistence(authority)
    return store.sessions.get(session_id), store.sessions.list_row(session_id)


@pytest.mark.asyncio
async def test_open_local_row_without_a_live_runtime_is_resumable_in_the_stored_picker(tmp_path, monkeypatch):
    _runner, authority, db = await _owner(tmp_path, monkeypatch)
    try:
        ref = _create(authority)
        assert session_row(db, ref.session_id)["ended_at"] is None
        # The viewer vanished without its session.detach: the runtime is gone, the row was never stamped.
        authority.sessions.pop(ref.session_id, None)

        from gateway.session_listing import _stored_closed
        assert _stored_closed(authority, _viewer(), ref.session_id) is True

        from gateway.session_listing import _closed_local_session
        tip, row = _store_records(authority, ref.session_id)
        picked = _closed_local_session(authority, _viewer(), row, tip)
        assert picked is not None and picked["id"] == ref.session_id
    finally:
        db.close()


@pytest.mark.asyncio
async def test_open_local_row_with_a_live_viewer_stays_out_of_the_stored_picker(tmp_path, monkeypatch):
    """The stored feed only lists what has no viewer: a still-live session is the live feed's."""
    _runner, authority, db = await _owner(tmp_path, monkeypatch)
    try:
        ref = _create(authority)
        from gateway.session_listing import _closed_local_session
        tip, row = _store_records(authority, ref.session_id)
        assert _closed_local_session(authority, _viewer(), row, tip) is None
    finally:
        db.close()
