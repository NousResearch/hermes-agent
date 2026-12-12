"""The stuck-Stop park class is re-driven by the periodic profile watcher (card t_4dfe2c3b).

When a serve's Stop outlives ``TURN_SETTLE_SECONDS``, the authority is retired-but-retained
(``ProfileOwnershipRetained``) and the profile is parked as
``"stopping after a failed serve; ownership retained: ..."``. That park used to be permanent:
the 30s watcher skipped every parked name, so only an out-of-band control-socket rescan (which
nothing internal fires) could ever recover it — profile ``ops`` stayed parked for over an hour
(Dec 9 18:15Z, host hermes) until a full gateway restart. These tests pin the recovery contract:

1. the watcher re-offers the stuck-Stop class and serves the profile once the wedged writer
   settles (``test_watcher_serves_a_stuck_stop_park_once_its_writer_settles`` — RED pre-fix);
2. terminal config parks (``MultiplexConfigError``) stay control-socket-only — this one is
   green pre-fix (the watcher skipped ALL parked names); its teeth are that it reddens the
   moment the fix whitelists parked names wholesale (mutation-proved, receipt on the card);
3. a re-drive whose writer is still live keeps the reservation and the park — never a second
   authority on one profile store (``test_redrive_with_a_live_writer_keeps_reservation_and_park``
   — its ``parked`` assertion is RED pre-fix, pre-fix nothing re-offered it at all).
"""
import asyncio
from pathlib import Path

import pytest

from gateway.config import GatewayConfig
from gateway.run import MultiplexConfigError
from gateway.run_runtime import STUCK_STOP_PARK_REASON, initialize_gateway_runtime, parked_profile_map
from gateway.runtime_ownership import process_ownership


@pytest.fixture
def multiplexed(tmp_path, monkeypatch):
    """``(runner, root, beta)``: a multiplexed runner whose runtime serves the launch profile and
    ``beta`` (the boot bookkeeping of ``tests/gateway/test_parked_profile_rescan.py``)."""
    from gateway import run
    from gateway.run import GatewayRunner

    monkeypatch.setattr(run, '_load_gateway_config', lambda *a: {
        'platform_toolsets': {'cli': [], 'tui': []},
        'model': {'provider': 'custom', 'base_url': 'http://127.0.0.1:9/v1', 'api_key': 'test-key'}})
    root = tmp_path / '.hermes'
    root.mkdir(mode=0o700)
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setenv('HERMES_HOME', str(root))
    beta = root / 'profiles' / 'beta'
    beta.mkdir(parents=True, mode=0o700)
    (beta / 'config.yaml').write_text('{}')
    homes = [('default', root), ('beta', beta)]
    config = GatewayConfig()
    config.multiplex_profiles = True
    config._runtime_profile_homes = tuple(homes)
    runner = GatewayRunner(config)
    process_ownership.reserve([home for _, home in homes])
    yield runner, root, beta.resolve()
    for authority in list(getattr(runner, 'session_authorities', None) or []):
        if authority is not None:
            from persistence_assembly import close_stores_under
            close_stores_under(authority.persistence.scope.profile_dir)
    for _, home in homes:
        process_ownership.release(home)


def _ready_for_rescan(runner, root, beta):
    """Leave the runner as ``run_bootstrap`` leaves it after boot: running, with the served set
    recorded so ``reconcile_served_profiles`` has something to diff against."""
    runner._running = True
    runner._primary_profile_name = 'default'
    runner._note_served_profiles([('default', root), ('beta', beta)])


def _stub_connects(runner, monkeypatch):
    """Adapters connect without a network and post-add discovery is skipped (the stubs the
    parked-profile rescan suite uses)."""
    async def start_adapters(name, home, claimed):
        return 0

    async def nothing(*_a, **_k):
        return None

    monkeypatch.setattr(runner, '_start_one_profile_adapters', start_adapters)
    monkeypatch.setattr(runner, '_after_profiles_added', nothing)


def _wedge_writer(authority, released):
    """Track one in-flight write on *authority*: the production shape of a turn whose writer
    outlives its Stop deadline (``join_authority_work`` joins exactly these tasks). ``released``
    lets it finish, the way a wedged turn eventually does."""
    from gateway.session_runtime_workers import track_mutation

    async def wedged_write():
        await released.wait()

    return track_mutation(authority, wedged_write())


async def _park_beta_with_stuck_stop(runner, root, beta, monkeypatch):
    """Drive the production chain to a stuck-Stop park: wedge beta's writer, fail the removal
    path's retirement (profile leaves the served set, reservation kept), then an explicit
    rescan that re-offers it, fails its re-drive, and publishes the park. Returns ``first``."""
    from gateway import run_runtime

    monkeypatch.setattr(run_runtime, 'TURN_SETTLE_SECONDS', 0.25)
    await initialize_gateway_runtime(runner)
    first = runner.session_authorities.for_home(beta)
    _ready_for_rescan(runner, root, beta)
    _stub_connects(runner, monkeypatch)
    released = asyncio.Event()
    wedge = _wedge_writer(first, released)

    # The removal path retires beta: the wedged turn misses the settle deadline, so the authority
    # stays registered, beta leaves the served set, and the reservation is kept.
    await runner._unserve_profile('beta', beta)
    assert first.retiring and runner.session_authorities.for_home(beta) is first
    assert process_ownership.owns(beta)

    # An explicit (control-socket) rescan re-offers beta and re-drives its retirement; the writer
    # is still live, so the stuck-Stop park is published.
    result = await runner.reconcile_served_profiles(reason='control-socket')
    assert result['parked'] == ['beta'], result
    assert parked_profile_map(runner)['beta'].startswith(STUCK_STOP_PARK_REASON)
    return first, wedge, released


@pytest.mark.asyncio
async def test_watcher_serves_a_stuck_stop_park_once_its_writer_settles(multiplexed, monkeypatch):
    """Leg 1 (RED pre-fix: the watcher skipped every parked name, so this park was permanent)."""
    runner, root, beta = multiplexed
    first, wedge, released = await _park_beta_with_stuck_stop(runner, root, beta, monkeypatch)

    # The wedged turn finishes after the first deadline. The periodic watcher — no control-socket
    # command involved — must serve beta again.
    released.set()
    await asyncio.wait_for(wedge, 5)
    result = await runner.reconcile_served_profiles(reason='watcher')
    assert result['added'] == ['beta'], result
    assert 'beta' not in parked_profile_map(runner)
    served = runner.session_authorities.for_home(beta)
    assert served is not None and served is not first
    assert not getattr(served, 'retiring', False)


@pytest.mark.asyncio
async def test_redrive_with_a_live_writer_keeps_reservation_and_park(multiplexed, monkeypatch):
    """A re-drive that finds the writer still live must keep ownership: never two authorities
    writing one profile store. (The watcher-pass ``parked`` assertion is RED pre-fix.)"""
    runner, root, beta = multiplexed
    first, wedge, released = await _park_beta_with_stuck_stop(runner, root, beta, monkeypatch)
    try:
        # The watcher re-offers this park class, but the writer is still live: the re-drive misses
        # its grace and the park stands — same authority, same reservation, parked map intact.
        result = await runner.reconcile_served_profiles(reason='watcher')
        assert result['parked'] == ['beta'], result
        assert result['added'] == []
        assert runner.session_authorities.for_home(beta) is first
        assert not getattr(first, 'retired', False)
        assert process_ownership.owns(beta)
        assert 'beta' in parked_profile_map(runner)
    finally:
        released.set()
        await asyncio.wait_for(wedge, 5)


@pytest.mark.asyncio
async def test_watcher_holds_a_terminal_config_park(tmp_path, monkeypatch):
    """Green pre-fix by construction (the watcher skipped ALL parked names). It reddens the
    instant a fix whitelists parked names wholesale instead of only the stuck-Stop class."""
    from unittest.mock import patch

    from tests.gateway.test_multiplex_hot_serve import _mkprofile, _runner

    runner, home = _runner(tmp_path, monkeypatch)
    _mkprofile(home, 'alpha', 'DISCORD_BOT_TOKEN=alpha-token\n')
    with patch('hermes_cli.profiles.get_active_profile_name', return_value='default'):
        await runner._start_secondary_profile_adapters()
        _mkprofile(home, 'delta', 'DISCORD_BOT_TOKEN=delta-token\n')
        attempts = []

        async def park(name, profile_home, claimed):
            attempts.append(name)
            raise MultiplexConfigError("duplicate bot token: 'delta' reuses a credential")

        runner._start_one_profile_adapters = park
        result = await runner.reconcile_served_profiles(reason='control-socket')
        assert result['parked'] == ['delta'], result
        assert attempts == ['delta']
        assert 'duplicate bot token' in runner.session_runtime_descriptor['parked_profiles']['delta']

        # The periodic watcher must not re-offer it: a terminal verdict waits for the config to
        # change or for an explicit control-socket rescan.
        result = await runner.reconcile_served_profiles(reason='watcher')
        assert result['added'] == [] and result['parked'] == [], result
        assert attempts == ['delta'], 'the watcher re-offered a terminal config park'
        assert 'delta' in runner.session_runtime_descriptor['parked_profiles']
