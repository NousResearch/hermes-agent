"""The Desktop's profile-routing envelope must survive to the bot-relay verbs.

``ProfileParams`` declares ``profile`` legal on ``bot_relay.roster.sync``/``outbox.drain``/
``reply`` (its own docstring: "requestGatewayForProfile adds ``profile``"), and every Desktop
route that rides the shared primary socket DOES add it
(``requestOnPrimaryGateway(method, {...params, profile: key})``). ``relay_operation``'s payload
whitelist must not count that envelope as a foreign payload key: refusing it failed EVERY
roster sync from a profile-routed Desktop (card 8939: ~800 ``status_class=error`` results per
4 h on the hermes_perf histogram, 93% of the op) while the Desktop's catch-all skipped the
connection as "older backend", so cross-connection rosters silently never arrived.

Handler-level (the whitelist is the defect site); the writer-side file layout follows the
tui-side twin ``tests/tui_gateway/test_bot_relay_methods.py`` (hermetic ``HERMES_HOME``).
"""
from types import SimpleNamespace

import pytest

from gateway import session_bot
from gateway.session_contract import SessionActor
from persistence.core.errors import AuthorityRefusal
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.gateway.test_profile_retire_stops_turns import _Agent, _authority

# A Desktop relay caller: control-capable, bound to the served authority ('owned').
RELAY = SessionActor('desktop-relay', 'owned', frozenset({'session:submit', 'session:control'}),
                     'primary-shared-socket')
ROW = {'profile': 'remote', 'handle': 'remote', 'connection_id': 'peer'}


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Hermetic default-profile home: the relay writers create ``bot_relay/`` under it, which
    ``mkdir_under_hermes_home`` only allows inside the live HERMES_HOME."""
    h = tmp_path / ".hermes"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    return h


def _call(authority, operation, params):
    return session_bot.relay_operation(SimpleNamespace(authority=authority, actor=RELAY),
                                       operation, params)


def test_roster_sync_accepts_the_routed_profile_envelope(home):
    """The failing production call: a roster.sync routed by ``profile`` must WRITE, not refuse.

    RED on main: the whitelist saw the envelope key and answered ``invalid_params``; the
    histogram counted every such answer as an error result (~800/4 h, nobody paged).
    """
    db, authority, _execute, _returned = _authority(home, _Agent())
    try:
        assert _call(authority, 'roster', {'agents': [ROW], 'profile': 'default'}) == {'count': 1}
        from tools.bot_relay import read_remote_roster
        assert [r['connection_id'] for r in read_remote_roster(home)] == ['peer']
    finally:
        db.close()


def test_roster_sync_treats_a_null_envelope_as_absent(home):
    """``ProfileParams.profile`` is nullable: an explicit null means this home, like an omitted key."""
    db, authority, _execute, _returned = _authority(home, _Agent())
    try:
        assert _call(authority, 'roster', {'agents': [ROW], 'profile': None}) == {'count': 1}
    finally:
        db.close()


def test_roster_sync_without_the_envelope_still_writes(home):
    """Dedicated-socket callers (no injected ``profile``) keep today's accepted path."""
    db, authority, _execute, _returned = _authority(home, _Agent())
    try:
        assert _call(authority, 'roster', {'agents': []}) == {'count': 0}
    finally:
        db.close()


def test_roster_sync_refuses_a_foreign_profile_as_profile_mismatch(home):
    """Accepting the envelope must not mean accepting ANY profile: a name that is not this
    authority's home is the family's ``profile_mismatch`` (``bot_relay.deliver`` precedent),
    never a silent write into this home."""
    db, authority, _execute, _returned = _authority(home, _Agent())
    try:
        with pytest.raises(AuthorityRefusal) as exc_info:
            _call(authority, 'roster', {'agents': [], 'profile': 'someone-else'})
        assert exc_info.value.reason == 'profile_mismatch'
    finally:
        db.close()


def test_outbox_drain_accepts_the_envelope(home):
    db, authority, _execute, _returned = _authority(home, _Agent())
    try:
        assert _call(authority, 'outbox', {'profile': 'default'}) == {'envelopes': []}
    finally:
        db.close()


def test_reply_accepts_the_envelope(home):
    db, authority, _execute, _returned = _authority(home, _Agent())
    try:
        assert _call(authority, 'reply', {'id': 'e' * 32, 'reply': 'ACK', 'profile': 'default'}) \
            == {'ok': True}
        written = (home / 'bot_relay' / 'replies' / f'{"e" * 32}.json').read_text()
        assert 'ACK' in written
    finally:
        db.close()


def test_relay_operations_still_refuse_unknown_payload_keys(home):
    """The envelope is exempt; every other unknown key stays ``invalid_params`` (the whitelist's
    original purpose — mutation guard against widening it away entirely)."""
    db, authority, _execute, _returned = _authority(home, _Agent())
    try:
        for params in ({'agents': [], 'bogus': True}, {'bogus': True},
                       {'id': 'e' * 32, 'bogus': ''}):
            operation = 'reply' if 'id' in params else 'roster'
            with pytest.raises(AuthorityRefusal) as exc_info:
                _call(authority, operation, params)
            assert exc_info.value.reason == 'invalid_params'
    finally:
        db.close()
