"""A launch profile whose authority fails to build reports that failure, not the slot cleanup.

``_build_profile_authority`` drops the reserved slot when the build raises, but the registry
refuses to drop the launch slot. On the launch profile that refusal replaced the real error
(a corrupt ``state.db``), so the gateway crash-looped on "the launch session authority cannot
be removed" (#169128).
"""
from types import SimpleNamespace

import pytest

from gateway import run_runtime
from gateway.session_authorities import SessionAuthorities
from persistence.sqlite._state.errors import StateDbCorruptError


def _runner(home):
    from persistence_assembly import open_persistence, profile_scope
    return SimpleNamespace(
        persistence=open_persistence(profile_scope(home=home), eager=True),
        session_authorities=SessionAuthorities(home),
        session_runtime_descriptor={'instance_id': 'owner'},
    )


def _failing_init(monkeypatch):
    async def init(*args, **kwargs):
        raise StateDbCorruptError('state.db reported structural corruption')
    monkeypatch.setattr('gateway.session_authority.initialize_session_authority', init)


@pytest.mark.asyncio
async def test_launch_build_failure_raises_the_original_error(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    monkeypatch.setenv('HERMES_HOME', str(home))
    _failing_init(monkeypatch)
    runner = _runner(home)
    try:
        with pytest.raises(StateDbCorruptError, match='structural corruption'):
            await run_runtime._build_profile_authority(runner, 'default', home, register=True)
    finally:
        runner.persistence.close()


@pytest.mark.asyncio
async def test_secondary_build_failure_still_drops_its_slot(tmp_path, monkeypatch):
    launch = tmp_path.resolve()
    worker = launch / 'profiles' / 'worker'
    worker.mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(launch))
    _failing_init(monkeypatch)
    runner = _runner(worker)
    runner.session_authorities = SessionAuthorities(launch, multiplexed=True)
    try:
        with pytest.raises(StateDbCorruptError):
            await run_runtime._build_profile_authority(runner, 'worker', worker, register=False)
        assert worker not in runner.session_authorities
    finally:
        runner.persistence.close()
