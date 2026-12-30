"""A profile's ``state.db`` may be a link to another disk (#145075), but one database file serves one profile."""
from types import SimpleNamespace

import pytest

from gateway import run_runtime
from gateway.session_authorities import SessionAuthorities


@pytest.mark.asyncio
async def test_a_store_linked_to_another_disk_is_served_but_never_by_two_profiles(tmp_path, monkeypatch):
    from persistence_assembly import close_stores_under, open_persistence, profile_scope
    launch = (tmp_path / "hermes").resolve()
    disk = tmp_path / "disk"
    disk.mkdir()
    (disk / "worker.db").touch()
    homes = {name: launch / "profiles" / name for name in ("worker", "copy")}
    for home in homes.values():
        home.mkdir(parents=True)
        (home / "state.db").symlink_to(disk / "worker.db")
    monkeypatch.setenv("HERMES_HOME", str(launch))

    async def built(runner, *, persistence, profile_id, **_kwargs):
        return SimpleNamespace(persistence=persistence, profile_id=profile_id)
    monkeypatch.setattr("gateway.session_authority.initialize_session_authority", built)
    monkeypatch.setattr(run_runtime, "open_profile_store",
                        lambda _runner, home: open_persistence(profile_scope(home=home), eager=True))
    runner = SimpleNamespace(session_authorities=SessionAuthorities(launch, multiplexed=True),
                             session_runtime_descriptor={"instance_id": "owner"})
    try:
        worker = await run_runtime._build_profile_authority(runner, "worker", homes["worker"], register=False)
        assert runner.session_authorities.for_home(homes["worker"]) is worker
        with pytest.raises(RuntimeError, match="same file as .*worker.*another profile already uses"):
            await run_runtime._build_profile_authority(runner, "copy", homes["copy"], register=False)
        assert homes["copy"] not in runner.session_authorities
    finally:
        close_stores_under(launch)
