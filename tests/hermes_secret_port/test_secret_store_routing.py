"""Profile reads, dotenv publication and child environments with an in-memory store."""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent import secret_scope as scopes
from hermes_cli import config, config_backend, env_loader, profile_env, profiles_run_elsewhere
from hermes_secret_port import SecretStoreProvider
from tui_gateway import launch_profile_policy as launch


class MemoryStore(SecretStoreProvider):
    name = "memory"

    def __init__(self):
        from hermes_secret_port import SecretSnapshotCell
        self.cell = SecretSnapshotCell()
        self.writes = []
        self.booted = []

    def assert_isolating(self):
        pass

    def open(self, home=None):
        raise NotImplementedError

    def boot(self, home):
        self.booted.append(home)

    def bootstrap_env_names(self):
        return frozenset({"STORE_ADDRESS"})

    def deployment_env_names(self):
        return self.bootstrap_env_names()

    def bootstrap_auth_records(self):
        return frozenset({"bootstrap"})

    def current_snapshot(self, home):
        return self.cell.current

    def subscribe_snapshot(self, home, listener):
        return self.cell.subscribe(listener)

    def env_view(self, home):
        return dict(self.cell.current.env)

    def auth_view(self, home):
        from hermes_secret_port import thaw_secret
        return thaw_secret(self.cell.current.auth)

    def write_view(self, home, *, env_set=None, env_unset=(), auth=None):
        from hermes_secret_port import SecretSnapshot
        env = self.env_view(home) | (env_set or {})
        records = self.auth_view(home)
        for key in env_unset:
            env.pop(key, None)
        for name, value in (auth or {}).items():
            if value is None:
                records.pop(name, None)
            else:
                records[name] = value
        self.writes.append((home, auth))
        self.cell.install(SecretSnapshot(self.cell.current.version + 1, env, records))


@pytest.fixture
def memory(monkeypatch, tmp_path):
    from hermes_secret_port import base, routing
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv(base.SECRET_STORE_ENV, "memory")
    for key in ("STORE_ADDRESS", "TEST_STORE_KEY", "PROJECT_ONLY", "PROJECT_REF"):
        monkeypatch.setenv(key, "")
        monkeypatch.delenv(key)
    store = MemoryStore()
    monkeypatch.setattr(base, "resolve_secret_store", lambda name: store)
    routing.reset_for_tests()
    return store


def test_selection_sticks_only_after_bootstrap(monkeypatch, caplog):
    from hermes_secret_port import routing
    routing.reset_selection_for_tests()
    monkeypatch.setattr(config_backend, "_BOOTSTRAPPED", False)
    monkeypatch.delenv("HERMES_SECRET_STORE", raising=False)
    assert routing.selected_store_name() == "local"
    monkeypatch.setenv("HERMES_SECRET_STORE", "missing")
    monkeypatch.setattr(config_backend, "_BOOTSTRAPPED", True)
    with pytest.raises(routing.SecretStoreUnavailable):
        routing.routed_provider()
    monkeypatch.setenv("HERMES_SECRET_STORE", "local")
    for _ in range(2):
        assert routing.selected_store_name() == "missing"
    assert caplog.text.count("restart") == 1


def test_recursive_resolution_fails_closed(monkeypatch):
    from hermes_secret_port import base, routing
    monkeypatch.setenv(base.SECRET_STORE_ENV, "recursive")
    monkeypatch.setattr(base, "resolve_secret_store", lambda name: routing.routed_provider())
    with pytest.raises(routing.SecretStoreUnavailable, match="recursive"):
        routing.routed_provider()


def test_selector_and_store_address_can_bootstrap_from_file(tmp_path, monkeypatch, memory):
    from hermes_secret_port import routing
    monkeypatch.delenv("HERMES_SECRET_STORE")
    (tmp_path / ".env").write_text("HERMES_SECRET_STORE=memory\nSTORE_ADDRESS=local\nTEST_STORE_KEY=old\n")
    config_backend.bootstrap_deployment(tmp_path)
    assert os.environ["STORE_ADDRESS"] == "local"
    assert routing.routed_provider() is memory
    assert "TEST_STORE_KEY" not in os.environ


def test_snapshot_is_detached_and_late_updates_are_ignored(memory):
    from hermes_secret_port import SecretSnapshot, thaw_secret
    data = {"p": {"rows": [{"id": 1}]}}
    snapshot = SecretSnapshot(3, {"A": "private-fixture"}, data)
    data["p"]["rows"].clear()
    assert memory.cell.install(snapshot)
    assert not memory.cell.install(SecretSnapshot(2, {}, {}))
    assert thaw_secret(memory.cell.current.auth)["p"]["rows"] == [{"id": 1}]
    assert "private-fixture" not in repr(snapshot)


def test_profile_funnel_and_writes(tmp_path, memory):
    from hermes_secret_port import routing
    path = tmp_path / ".env"
    path.write_text("TEST_STORE_KEY=ignored\nSTORE_ADDRESS=local\n")
    memory.write_view(tmp_path, env_set={"STORE_ADDRESS": "ignored", "HERMES_SECRET_STORE": "ignored"})
    assert config.load_env() == {"STORE_ADDRESS": "local"}
    assert profile_env.load_env_file(path, for_overwrite_check=True)["TEST_STORE_KEY"] == "ignored"
    scope = scopes.live_profile_secret_scope(tmp_path)
    token = scopes.set_secret_scope(scope)
    try:
        config.save_env_value("TEST_STORE_KEY", "saved")
        assert config.load_env()["TEST_STORE_KEY"] == os.environ["TEST_STORE_KEY"] == "saved"
        assert "saved" not in path.read_text()
        assert config.remove_env_value("TEST_STORE_KEY")
        assert "TEST_STORE_KEY" not in config.load_env()
        config.save_env_value("STORE_ADDRESS", "changed")
        config.save_env_value("HERMES_SECRET_STORE", "memory")
        assert scope["STORE_ADDRESS"] == "changed"
        assert "HERMES_SECRET_STORE=memory" in path.read_text()
        assert routing.stays_local(memory, "hermes_secret_store")
        assert config_backend.deployment_env_names() >= {"HERMES_SECRET_STORE", "STORE_ADDRESS"}
    finally:
        scopes.reset_secret_scope(token)


def test_project_is_a_separate_layer_and_revocations_reach_launch(tmp_path, monkeypatch, memory):
    from hermes_secret_port import routing
    project = tmp_path / "checkout" / ".env"
    project.parent.mkdir()
    text = "  PROJECT_ONLY=project  \nPROJECT_REF=${TEST_STORE_KEY}\n"
    project.write_text(text)
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "one"})
    kwargs = dict(hermes_home=tmp_path, project_env=project, load_external_secrets=False)
    assert env_loader.load_hermes_dotenv(**kwargs) == [tmp_path / ".env", project]
    assert memory.booted == [tmp_path]
    assert os.environ["PROJECT_ONLY"] == "project" and os.environ["PROJECT_REF"] == "one"
    assert project.read_text() == text
    monkeypatch.setattr(launch, "_launch_env", dict(os.environ).copy)
    live = scopes.live_profile_secret_scope(tmp_path, launch.launch_secret_scope)
    assert live["TEST_STORE_KEY"] == "one"
    token = scopes.set_secret_scope(live)
    try:
        memory.write_view(tmp_path, env_unset=("TEST_STORE_KEY",))
        assert os.environ["TEST_STORE_KEY"] == "one"
        assert scopes.get_secret("TEST_STORE_KEY") is None
        assert "TEST_STORE_KEY" not in launch.launch_secret_scope(tmp_path)
        assert routing.publish(memory.cell.current, home=tmp_path, consumer=lambda s: s.version) == 2
        env_loader.load_hermes_dotenv(**kwargs)
        assert "TEST_STORE_KEY" not in os.environ
    finally:
        scopes.reset_secret_scope(token)


def test_unbound_secret_respects_managed_and_external_overrides(tmp_path, memory, monkeypatch):
    from gateway.platforms._shared import get_scoped_secret
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / ".env").write_text("TEST_STORE_KEY=admin\n")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "store", "PROJECT_ONLY": "store"})
    env_loader.load_hermes_dotenv(hermes_home=tmp_path, load_external_secrets=False)
    assert os.environ["TEST_STORE_KEY"] == "admin"
    external = {"TEST_STORE_KEY": "external", "PROJECT_ONLY": "external"}
    monkeypatch.setattr(env_loader, "get_secret_source_values", lambda home: external)
    bound = scopes.build_profile_secret_scope(tmp_path)
    assert scopes.get_secret("TEST_STORE_KEY") == bound["TEST_STORE_KEY"] == "admin"
    assert get_scoped_secret("TEST_STORE_KEY") == "admin"
    assert scopes.get_secret("PROJECT_ONLY") == bound["PROJECT_ONLY"] == "external"


def test_unbound_reader_does_not_use_a_revoked_mirror(tmp_path, memory):
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "first"})
    env_loader.load_hermes_dotenv(hermes_home=tmp_path, load_external_secrets=False)
    assert scopes.get_secret("TEST_STORE_KEY") == "first"
    memory.write_view(tmp_path, env_unset=("TEST_STORE_KEY",))
    assert scopes.get_secret("TEST_STORE_KEY") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("launch_home", [False, True])
async def test_prepared_scope_is_an_eager_worker_snapshot(tmp_path, memory, monkeypatch, launch_home):
    from gateway.profile_scope_prefetch import prepare_profile_scope
    home = tmp_path if launch_home else tmp_path / "secondary"
    home.mkdir(exist_ok=True)
    memory.write_view(home, env_set={"TEST_STORE_KEY": "before"})
    prepared, _, _ = await prepare_profile_scope(home, fresh=True)
    reads = []
    monkeypatch.setattr(profile_env, "_load_env_file_raw", lambda path: reads.append(path) or {})
    monkeypatch.setattr(env_loader, "get_secret_source_values", lambda path: reads.append(path) or {})
    first = prepared.get("TEST_STORE_KEY")
    memory.write_view(home, env_set={"TEST_STORE_KEY": "after"})
    second = prepared.get("TEST_STORE_KEY")
    assert not reads
    assert first == second == "before"


@pytest.mark.asyncio
async def test_live_platform_fallback_is_published_by_its_own_worker(tmp_path, memory, monkeypatch):
    from gateway.platforms import _shared
    from hermes_secret_port import SecretSnapshot, SecretSnapshotCell
    other = SecretSnapshotCell()
    monkeypatch.setattr(_shared, "_UNSCOPED_PROFILE_SECRETS", None)

    def select(home):
        # A provider may consult another home while selecting this one.
        return (other.current, memory.cell.current)[1]

    monkeypatch.setattr(memory, "current_snapshot", select)
    live = await asyncio.to_thread(_shared._unscoped_profile_secrets)
    await asyncio.to_thread(memory.write_view, tmp_path, env_set={"TEST_STORE_KEY": "ours"})
    await asyncio.to_thread(other.install, SecretSnapshot(9, {"TEST_STORE_KEY": "other"}, {}))
    monkeypatch.setattr(profile_env, "_load_env_file_raw", lambda path: pytest.fail("read on loop"))
    assert live["TEST_STORE_KEY"] == "ours"


@pytest.mark.asyncio
async def test_reload_counts_a_changed_external_source(tmp_path, memory, monkeypatch):
    from gateway import session_tui_ops as ops
    sources = {"TEST_STORE_KEY": "before"}
    monkeypatch.setattr(ops, "_live_ref", lambda *args: None)
    monkeypatch.setattr(ops, "_multiplexed", lambda authority: True)
    monkeypatch.setattr(env_loader, "get_secret_source_values", lambda home: sources.copy())
    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", lambda home: sources.update(TEST_STORE_KEY="after"))
    connection = SimpleNamespace(authority=SimpleNamespace(profile_id=tmp_path))
    assert await ops.reload_env(connection, None, {}) == {"updated": 1}


def test_unbound_reader_finds_new_store_names_before_process_fallback(tmp_path, memory, monkeypatch):
    monkeypatch.setenv("PROJECT_ONLY", "systemd")
    env_loader.load_hermes_dotenv(hermes_home=tmp_path, load_external_secrets=False)
    assert scopes.get_secret("TEST_STORE_KEY") is None
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "added"})
    assert scopes.get_secret("TEST_STORE_KEY") == "added"
    assert scopes.get_secret("PROJECT_ONLY") == "systemd"
    memory.write_view(tmp_path, env_set={"PROJECT_ONLY": "store"})
    assert scopes.get_secret("PROJECT_ONLY") == "store"


def test_launch_worker_cannot_mix_store_generations(tmp_path, memory, monkeypatch):
    from gateway import session_managed_worker as worker
    monkeypatch.setattr(launch, "_launch_env", lambda: {"FIRECRAWL_API_KEY": "systemd"})
    memory.write_view(tmp_path, env_set={"GH_TOKEN": "first"})
    launch_only = worker._launch_env_only_credentials

    def rotate(home, env):
        memory.write_view(home, env_unset=("GH_TOKEN",), env_set={"GITHUB_TOKEN": "second"})
        return launch_only(home, env)

    monkeypatch.setattr(worker, "_launch_env_only_credentials", rotate)
    scopes.set_multiplex_active(True)
    try:
        env = worker._worker_env(SimpleNamespace(profile_id=tmp_path))
    finally:
        scopes.set_multiplex_active(False)
    assert env["FIRECRAWL_API_KEY"] == "systemd"
    assert env["GH_TOKEN"] == "first" and "GITHUB_TOKEN" not in env
    assert memory.cell.current.version == 2


def test_project_alias_cannot_restore_stale_file(tmp_path, memory):
    path = tmp_path / ".env"
    path.write_text("TEST_STORE_KEY=ignored\nHERMES_SECRET_STORE=memory\nSTORE_ADDRESS=local\n")
    env_loader.load_hermes_dotenv(hermes_home=tmp_path, project_env=path, load_external_secrets=False)
    assert "TEST_STORE_KEY" not in os.environ
    assert not env_loader.resolve_project_dotenv(path, tmp_path)
    assert os.environ["STORE_ADDRESS"] == "local"


def test_live_subscription_follows_copied_snapshots(tmp_path, memory, monkeypatch):
    from dataclasses import replace
    monkeypatch.setattr(memory, "current_snapshot", lambda home: replace(memory.cell.current))
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "old"})
    live = scopes.live_profile_secret_scope(tmp_path)
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "new"})
    assert live["TEST_STORE_KEY"] == "new"
    memory.write_view(tmp_path, env_unset=("TEST_STORE_KEY",))
    assert "TEST_STORE_KEY" not in live


def test_live_overlay_tracks_rotation_and_home_ownership(tmp_path, memory, monkeypatch):
    base = scopes.live_profile_secret_scope(tmp_path)
    overlay = scopes.overlay_secret_scope(base, {"FIXED": "caller"})
    memory.write_view(tmp_path, env_set={"TEST_STORE_KEY": "new", "FIXED": "store"})
    assert overlay["FIXED"] == "caller" and overlay["TEST_STORE_KEY"] == "new"
    monkeypatch.setattr(profiles_run_elsewhere, "home_runs_elsewhere", lambda home: True)
    base.refresh()  # ownership is checked by the publisher; lookups never stat a marker
    assert "TEST_STORE_KEY" not in base
    assert not profile_env.load_env_file(tmp_path / ".env")
    assert not isinstance(scopes.build_profile_secret_scope(tmp_path), scopes.LiveSecretScope)


@pytest.mark.parametrize("method", ["copy", "items", "values", "child", "worker", "gh"])
def test_one_generation_per_materialization(tmp_path, memory, monkeypatch, method):
    from gateway.session_managed_worker import _worker_env
    from hermes_cli.kanban_pr_acceptance import _gh_env
    from terminal_backends import local
    home = tmp_path / "other"
    home.mkdir()
    memory.write_view(home, env_set={"GH_TOKEN": "first", "GITHUB_TOKEN": "second"})
    live = scopes.live_profile_secret_scope(home)
    monkeypatch.setattr(scopes, "build_profile_secret_scope", lambda *a, **kw: live)
    calls = []

    read = live._read

    def revoke_after_read():
        prior = read()
        calls.append(memory.cell.current.version)
        # Force a real concurrent revocation between acquiring and consuming the snapshot.
        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(memory.write_view, home, env_unset=("GH_TOKEN", "GITHUB_TOKEN")).result(timeout=5)
        return prior

    monkeypatch.setattr(live, "_read", revoke_after_read)
    readers = {"copy": live.copy, "items": lambda: dict(live.items()),
               "values": lambda: dict(enumerate(live.values())),
               "child": lambda: local._materialize_secret_scope(live),
               "worker": lambda: _worker_env(SimpleNamespace(profile_id=home)), "gh": lambda: _gh_env(str(home))}
    assert {"first", "second"} <= set(readers[method]().values())
    assert calls == [1]
