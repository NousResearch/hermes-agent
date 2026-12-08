"""Served-profile signatures must not be hashed on the event loop (#153063).

``profile_serve_signature`` digests each served profile's ``config.yaml``/``.env``
(``always_digest``): at startup, on every reconcile-watcher cycle and after a connect. A stall dump
in ``logs/gateway-shutdown-watchdog.log`` caught the loop thread there; three missed 30 s liveness
probes and the watchdog hard-exits the gateway with code 75.
"""
import threading
from unittest.mock import patch

import pytest



@pytest.mark.asyncio
async def test_startup_and_watcher_hash_signatures_off_the_event_loop(tmp_path, monkeypatch):
    from gateway import run_profile_reconcile as reconcile_mod
    from tests.gateway.test_multiplex_hot_serve import _mkprofile, _runner

    runner, home = _runner(tmp_path, monkeypatch)
    _mkprofile(home, 'alpha', 'DISCORD_BOT_TOKEN=alpha-token\n')
    loop_thread = threading.get_ident()
    seen = []
    real = reconcile_mod.profile_serve_signature

    def spy(profile_home):
        seen.append(threading.get_ident())
        return real(profile_home)

    monkeypatch.setattr(reconcile_mod, 'profile_serve_signature', spy)
    with patch('hermes_cli.profiles.get_active_profile_name', return_value='default'):
        await runner._start_secondary_profile_adapters()
        at_startup = len(seen)
        await runner.reconcile_served_profiles(reason='watcher')
        at_watch = len(seen)
        # A credential edit: the watcher sees the change and re-hashes before reconnecting.
        (home / 'profiles' / 'alpha' / '.env').write_text('DISCORD_BOT_TOKEN=alpha-token-2\n', encoding='utf-8')
        result = await runner.reconcile_served_profiles(reason='watcher')

    assert result['rescanned'] == ['alpha'], result
    assert 0 < at_startup < at_watch < len(seen) - 1, 'startup, the watcher and the reconnect all hash'
    assert loop_thread not in seen, 'a served-profile signature was hashed on the event loop thread'


@pytest.mark.asyncio
async def test_reconcile_and_serve_verbs_list_profiles_off_the_event_loop(tmp_path, monkeypatch):
    """Listing ``profiles/`` stats each profile's ``config.yaml`` and parked marker: under host memory
    starvation one stat outlasted three liveness probes and the watchdog exited 75 (#165417)."""
    import asyncio

    from gateway import run_profile_reconcile as verbs
    from hermes_cli import profiles
    from tests.gateway.test_multiplex_hot_serve import _boot, _mkprofile, _runner

    runner, home = _runner(tmp_path, monkeypatch)
    _boot(runner, home)  # served-set readers use the reservation, as in production
    loop_thread = threading.get_ident()
    seen = []
    for name in ('profile_is_standalone', 'profile_is_parked'):
        real = getattr(profiles, name)
        monkeypatch.setattr(profiles, name, lambda h, real=real: seen.append(threading.get_ident()) or real(h))
    with patch('hermes_cli.profiles.get_active_profile_name', return_value='default'):
        await runner._start_secondary_profile_adapters()
        seen.clear()
        _mkprofile(home, 'beta', 'DISCORD_BOT_TOKEN=beta-token\n')
        assert (await runner.reconcile_served_profiles(reason='watcher'))['added'] == ['beta']
        assert (await asyncio.to_thread(verbs.unserve_profile_verb(runner), {'name': 'beta'}))['unserved'] == 'beta'
        assert (await asyncio.to_thread(verbs.serve_profile_verb(runner), {'name': 'beta'}))['served'] == 'beta'

    assert seen, 'profiles/ was listed'
    assert loop_thread not in seen, 'profiles/ was listed on the event loop thread'


@pytest.mark.asyncio
async def test_startup_ledger_replay_runs_off_the_event_loop(tmp_path, monkeypatch):
    """Each secondary's ledger replay enters that profile's real secret scope, which can fetch its
    secret sources (vault, command helper): that wait must never hold the event loop."""
    from agent.subagents import background
    from tests.gateway.test_multiplex_hot_serve import _mkprofile, _runner

    runner, home = _runner(tmp_path, monkeypatch)
    _mkprofile(home, 'alpha', 'DISCORD_BOT_TOKEN=alpha-token\n')
    loop_thread = threading.get_ident()
    seen = []
    monkeypatch.setattr(background, 'restore_undelivered_completions', lambda _q: seen.append(threading.get_ident()) or 0)
    with patch('hermes_cli.profiles.get_active_profile_name', return_value='default'):
        await runner._start_secondary_profile_adapters()

    assert seen, 'the secondary ledger was replayed'
    assert loop_thread not in seen, 'a secondary ledger was replayed on the event loop thread'
