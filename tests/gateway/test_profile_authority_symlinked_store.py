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
    homes = {name: launch / "profiles" / name for name in ("worker", "copy", "peek")}
    for name, target in (("worker", disk / "worker.db"), ("copy", disk / "worker.db"), ("peek", homes["worker"] / "state.db")):
        homes[name].mkdir(parents=True)
        (homes[name] / "state.db").symlink_to(target)
    monkeypatch.setenv("HERMES_HOME", str(launch))

    async def built(runner, *, persistence, profile_id, **_kwargs):
        return SimpleNamespace(persistence=persistence, profile_id=profile_id)
    monkeypatch.setattr("gateway.session_authority.initialize_session_authority", built)
    opened = []

    def open_store(_runner, home):
        opened.append(home.name)
        return open_persistence(profile_scope(home=home), eager=True)
    monkeypatch.setattr(run_runtime, "open_profile_store", open_store)
    runner = SimpleNamespace(session_authorities=SessionAuthorities(launch, multiplexed=True),
                             session_runtime_descriptor={"instance_id": "owner"})
    try:
        # Refused even before the owner is served: the link names another profile's folder.
        with pytest.raises(RuntimeError, match="the database of another profile"):
            await run_runtime._build_profile_authority(runner, "peek", homes["peek"], register=False)
        worker = await run_runtime._build_profile_authority(runner, "worker", homes["worker"], register=False)
        assert runner.session_authorities.for_home(homes["worker"]) is worker
        with pytest.raises(RuntimeError, match="same file as .*worker.*another profile already uses"):
            await run_runtime._build_profile_authority(runner, "copy", homes["copy"], register=False)
        assert homes["copy"] not in runner.session_authorities and opened == ["worker"]
    finally:
        close_stores_under(launch)


def test_a_linked_store_still_belongs_to_the_profile_that_links_it(tmp_path, monkeypatch):
    """Its rows carry the profile's name; owned by nobody, its older chats would not open."""
    from persistence_assembly import close_stores_under, open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session
    root, disk = (tmp_path / "hermes").resolve(), tmp_path / "disk"
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    disk.mkdir()
    try:
        for owner, home in (("default", root), ("worker", root / "profiles" / "worker")):
            home.mkdir(parents=True, exist_ok=True)
            (disk / f"{owner}.db").touch()
            (home / "state.db").symlink_to(disk / f"{owner}.db")
            if owner == "worker":  # refused at startup, and it must not blur whose database this is
                (root / "profiles" / "peek").mkdir()
                (root / "profiles" / "peek" / "state.db").symlink_to(home / "state.db")
            store = open_persistence(profile_scope(home=home), eager=True)
            assert store.sessions.store_owner() == owner
            seed_session(store, "new", "cli")
            assert store.sessions.get("new").profile_name == owner and store.sessions.owns_session("new")
            store.close()
    finally:
        close_stores_under(root)
