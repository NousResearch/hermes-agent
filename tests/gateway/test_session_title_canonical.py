"""Regression for #169154: ``session.title`` must be registered in ``GatewaySessionControls.handlers()``.

Before the fix, any RPC client that called ``session.title`` against the canonical gateway path
received ``-32601 unknown method: session.title`` regardless of capabilities.  Hermes Desktop
avoided hitting this only via a client-side shim that rewrote the call to ``session.mutate rename``;
other clients (Hermes HQ iOS, direct JSON-RPC callers) always failed.
"""
import asyncio
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


# ---------------------------------------------------------------------------
# Shared fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def owner(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        seed_session(db, 's', 'test')
        epoch = db.runtime.begin_epoch(instance_id='current')
        authority = SessionAuthority(
            SimpleNamespace(_draining=False), profile_id='owned',
            instance_id='current', epoch=epoch, persistence=db)
        authority.sessions['s'] = LiveSession(None, 'route')
        yield AuthorityConnection(authority, object(), {'user_id': 'owner'}), db


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def test_session_title_is_registered_in_handlers(owner):
    """``session.title`` must appear in ``GatewaySessionControls.handlers()``."""
    connection, _ = owner
    assert 'session.title' in connection.handlers()


# ---------------------------------------------------------------------------
# Read path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_session_title_read_returns_empty_when_unset(owner):
    """Reading a title that has never been set returns an empty string, not an error."""
    connection, _ = owner
    try:
        response = await connection.dispatch(
            {'id': 1, 'method': 'session.title', 'params': {'session_id': 's'}})
        assert 'error' not in response, response
        assert response['result']['title'] == ''
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_session_title_read_returns_set_title(owner):
    """Read reflects a title previously written to the persistence layer."""
    connection, db = owner
    db.sessions.set_title('s', 'My Session')
    try:
        response = await connection.dispatch(
            {'id': 1, 'method': 'session.title', 'params': {'session_id': 's'}})
        assert 'error' not in response, response
        assert response['result']['title'] == 'My Session'
    finally:
        await connection.close()


# ---------------------------------------------------------------------------
# Write path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_session_title_write_persists_to_db(owner):
    """Setting a title via ``session.title`` writes through to the session row."""
    connection, db = owner
    try:
        response = await connection.dispatch(
            {'id': 1, 'method': 'session.title',
             'params': {'session_id': 's', 'title': 'Renamed'}})
        assert 'error' not in response, response
        assert response['result']['title'] == 'Renamed'
        assert db.sessions.get('s').title == 'Renamed'
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_session_title_write_round_trip(owner):
    """Write then read returns the same title."""
    connection, db = owner
    try:
        await connection.dispatch(
            {'id': 1, 'method': 'session.title',
             'params': {'session_id': 's', 'title': 'Round-trip'}})
        read = await connection.dispatch(
            {'id': 2, 'method': 'session.title', 'params': {'session_id': 's'}})
        assert read['result']['title'] == 'Round-trip'
    finally:
        await connection.close()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_session_title_empty_string_refused(owner):
    """An empty (or whitespace-only) title is ``invalid_params``."""
    connection, _ = owner
    try:
        for bad in ('', '   '):
            response = await connection.dispatch(
                {'id': 1, 'method': 'session.title',
                 'params': {'session_id': 's', 'title': bad}})
            assert response.get('error', {}).get('code') == 4001, (bad, response)
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_session_title_unknown_param_refused(owner):
    """An unrecognised parameter key is ``invalid_params``."""
    connection, _ = owner
    try:
        response = await connection.dispatch(
            {'id': 1, 'method': 'session.title',
             'params': {'session_id': 's', 'bogus': True}})
        assert response.get('error', {}).get('code') in (4000, 4001), response
    finally:
        await connection.close()
