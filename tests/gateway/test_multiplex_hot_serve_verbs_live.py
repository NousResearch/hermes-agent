"""Live ``serve-profile`` and ``unserve-profile`` verb contracts on a real multiplexer."""
import asyncio
import json

import pytest

from tests.gateway import test_multiplex_hot_serve_live as _base

pytestmark = [pytest.mark.platforms("linux"), pytest.mark.spawns_gateway_lookalike]

peer = _base.peer
mux = _base.mux


def test_serve_and_unserve_profile_verbs_add_and_retire_its_session_owner(mux):
    """``serve-profile <name>`` builds the profile's authority (it mints, admits and commits that
    profile's sessions); ``unserve-profile <name>`` retires it: discovery drops it, a ticket for it
    is refused (an earlier-minted one no longer redeems), and the other profiles keep serving."""
    root, boot = mux['root'], mux['boot']
    proc, desc = _base.start_daemon(mux)
    try:
        hot = _base.hot_profile(mux, 'hot')
        assert hot.resolve() not in _base.served_homes(_base.control(root, 'identify'))
        with pytest.raises(AssertionError, match='bootstrap binding rejected'):
            _base.mint(root, hot, desc)

        assert 'is parked' in _base.control(root, 'serve-profile', {'name': 'hot'}).get('error', '')
        _base.serve_hot(root, hot)
        desc = _base.control(root, 'identify')
        assert _base.served_homes(desc) == {root.resolve(), boot.resolve(), hot.resolve()}, desc
        _base.wait_recorded(root, lambda r: r == ['default', 'boot', 'hot'], 'hot recorded')
        # A second serve of a served profile is refused, not rebuilt.
        assert 'already served' in _base.control(root, 'serve-profile', {'name': 'hot'}).get('error', '')

        sid, terminal = asyncio.run(_base.submit_turn(desc, _base.mint(root, hot, desc)))
        assert 'LOCAL_ACK_WS_SHARED' in json.dumps(terminal), terminal
        assert _base.owned_session(hot, desc, sid), _base.tail(mux)
        assert not _base.owned_session(root, desc, sid)

        stale = _base.mint(root, hot, desc)  # minted while served, redeemed after the unserve
        unserved = _base.unserve_hot(root, hot)
        assert unserved.get('unserved') == 'hot', (unserved, _base.tail(mux))
        desc = _base.control(root, 'identify')
        assert _base.served_homes(desc) == {root.resolve(), boot.resolve()}, desc
        _base.wait_recorded(root, lambda r: r == ['default', 'boot'], 'hot withdrawn from the recorded set')
        assert 'is not served' in _base.control(root, 'unserve-profile', {'name': 'hot'}).get('error', '')
        with pytest.raises(AssertionError, match='bootstrap binding rejected'):
            _base.mint(root, hot, desc)
        from websockets.exceptions import InvalidStatus
        with pytest.raises(InvalidStatus):
            asyncio.run(_base.submit_turn(desc, stale))

        # Control: the launch profile and the boot-time secondary still admit and answer turns.
        for home in (boot, root):
            sid, terminal = asyncio.run(_base.submit_turn(desc, _base.mint(root, home, desc)))
            assert 'LOCAL_ACK_WS_SHARED' in json.dumps(terminal), (home, terminal)
            assert _base.owned_session(home, desc, sid), (home, _base.tail(mux))
        assert proc.poll() is None
    finally:
        _base.stop(proc, expect=None)


def test_unserve_profile_during_a_running_turn_stops_it_before_retiring(mux, peer):
    """Retirement Stops the profile's executing turn and joins it before answering ``unserved``:
    the turn ends interrupted while its model call is still blocked, and the host keeps running."""
    import threading

    class Gate(threading.Event):
        """``ModelPeer`` fails the blocked call itself once its 15s wait times out; record that."""
        timed_out = False

        def wait(self, timeout=None):
            released = super().wait(timeout)
            self.timed_out |= not released
            return released

    peer.blocked, peer.release = threading.Event(), Gate()
    root = mux['root']
    proc, desc = _base.start_daemon(mux)
    hot = _base.hot_profile(mux, 'hot')

    async def unserve_mid_turn():
        assert await asyncio.to_thread(peer.blocked.wait, 10), 'hot turn never reached the model'
        unserved = await asyncio.to_thread(_base.unserve_hot, root, hot)
        assert unserved.get('unserved') == 'hot', (unserved, _base.tail(mux))

    try:
        _base.serve_hot(root, hot)
        desc = _base.control(root, 'identify')
        _, terminal = asyncio.run(_base.submit_turn(desc, _base.mint(root, hot, desc), during_turn=unserve_mid_turn))
        payload = terminal['params'].get('payload', {})
        assert (payload.get('status'), payload.get('outcome')) == ('interrupted', 'cancelled'), terminal
        # Ended by the Stop while the model call was still blocked, not after the gate gave up on it.
        assert not peer.release.timed_out, (terminal, _base.tail(mux))
        assert hot.resolve() not in _base.served_homes(_base.control(root, 'identify'))
        assert proc.poll() is None, _base.tail(mux)
    finally:
        peer.release.set()
        _base.stop(proc, expect=None)
