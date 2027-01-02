"""Sandbox teardown runs in the owning profile's HERMES_HOME scope.

Teardown runs on the inactive-env reaper thread, at exit, or on eviction after an
infrastructure failure, none of which carry the owning profile's scope. Unscoped, the
persistent snapshot stores (``modal_snapshots.json``, ``vercel_sandbox_snapshots.json``, and
those of catalog-plugin backends) resolve the launch profile's home, so a secondary
profile's next session finds no snapshot to restore and starts from a fresh filesystem.
"""

import asyncio
import json
import threading
import types
from pathlib import Path

from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from terminal_backends.environment import BaseEnvironment
from terminal_backends.file_sync import SyncEntry
from terminal_backends.modal import ModalEnvironment
from terminal_backends.vercel_sandbox import VercelSandboxEnvironment
from terminal_backends.lifecycle import _cleanup_env, _evict_environment_for_task, _teardown_env


class _RecordingEnv(BaseEnvironment):
    """Minimal backend whose cleanup() records the home it resolves."""

    def __init__(self):
        super().__init__(cwd="/", timeout=1)
        self.seen: list[Path] = []

    def cleanup(self):
        self.seen.append(get_hermes_home())


def _in_owner(home: Path, build):
    """Construct under *home*'s scope, as the terminal tool does for the owning profile."""
    token = set_hermes_home_override(home)
    try:
        return build()
    finally:
        reset_hermes_home_override(token)


def _in_fresh_thread(fn):
    """Run *fn* on a new thread, as the reaper does: no ContextVar is inherited."""
    errors = []

    def run():
        try:
            fn()
        except BaseException as exc:  # surfaced to the test below, SystemExit included
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=30)
    assert not t.is_alive(), "the call did not finish"
    assert not errors, errors


def _profile_home(tmp_path: Path) -> Path:
    home = tmp_path / "profiles" / "reviewer"
    home.mkdir(parents=True)
    return home


def test_reaper_teardown_resolves_owning_profile(tmp_path):
    owner = _profile_home(tmp_path)
    env = _in_owner(owner, _RecordingEnv)

    _in_fresh_thread(lambda: _cleanup_env(env))

    assert env.seen == [owner]


def test_eviction_teardown_resolves_owning_profile(tmp_path, monkeypatch):
    from tools import terminal_tool

    owner = _profile_home(tmp_path)
    env = _in_owner(owner, _RecordingEnv)
    monkeypatch.setitem(terminal_tool._active_environments, "evict-me", env)

    _in_fresh_thread(lambda: _evict_environment_for_task("evict-me"))

    assert env.seen == [owner]


class _SuspendingEnv(_RecordingEnv):
    """A backend the idle reaper suspends (``stop_idle``) instead of destroying."""

    def stop_idle(self):
        self.seen.append(get_hermes_home())


def test_idle_suspend_resolves_owning_profile(tmp_path):
    owner = _profile_home(tmp_path)
    env = _in_owner(owner, _SuspendingEnv)

    _in_fresh_thread(lambda: _teardown_env(env, "idle-1", stop_idle=True))

    assert env.seen == [owner]


def test_teardown_inside_a_hosted_scope_leaves_the_hosted_scope_bound(tmp_path):
    """A hosted sandbox's operations carry their own scope, and a hosted activity may not switch
    profiles: the owner bind steps aside rather than raise ScopeSwitchRefused."""
    from agent.runtime_scope import bind_state
    from hermes_scope import current_scope
    from terminal_backends.conformance import hosted_scope_for

    owner = _profile_home(tmp_path)
    env = _in_owner(owner, _RecordingEnv)
    hosted = hosted_scope_for("agent-1")
    seen_scopes = []
    env.cleanup = lambda: seen_scopes.append(current_scope())

    with bind_state(hosted):
        _cleanup_env(env)

    assert seen_scopes == [hosted]


def test_teardown_scope_does_not_leak_into_the_calling_thread(tmp_path):
    owner = _profile_home(tmp_path)
    before = get_hermes_home()
    env = _in_owner(owner, _RecordingEnv)

    _cleanup_env(env)

    assert env.seen == [owner]
    assert get_hermes_home() == before


def test_env_without_owner_home_is_torn_down_unchanged():
    calls = []
    _cleanup_env(types.SimpleNamespace(cleanup=lambda: calls.append(get_hermes_home())))
    assert calls == [get_hermes_home()]


def _assert_store_in_owner(owner: Path, name: str, task_id: str, value: str):
    assert json.loads((owner / name).read_text(encoding="utf-8-sig")) == {task_id: value}
    assert not (get_hermes_home() / name).exists()


class _PluginBackendEnv(BaseEnvironment):
    """Stand-in for a catalog-plugin backend (e.g. singularity): it subclasses
    BaseEnvironment and records its snapshot in a per-call get_hermes_home() store."""

    def __init__(self, task_id: str):
        super().__init__(cwd="/", timeout=1)
        self.task_id = task_id

    def cleanup(self):
        store = get_hermes_home() / "plugin_snapshots.json"
        store.write_text(json.dumps({self.task_id: "snap-1"}), encoding="utf-8")


def test_plugin_backend_snapshot_store_lands_in_owning_profile(tmp_path):
    owner = _profile_home(tmp_path)
    env = _in_owner(owner, lambda: _PluginBackendEnv("task-1"))

    _in_fresh_thread(lambda: _cleanup_env(env))

    _assert_store_in_owner(owner, "plugin_snapshots.json", "task-1", "snap-1")


def _bare(cls, owner: Path, **attrs):
    """An instance of *cls* without its SDK bring-up: only BaseEnvironment's
    constructor runs (under the owner's scope) plus the attributes cleanup() reads."""
    env = cls.__new__(cls)
    _in_owner(owner, lambda: BaseEnvironment.__init__(env, cwd="/", timeout=1))
    for name, value in attrs.items():
        setattr(env, name, value)
    return env


def test_modal_snapshot_store_lands_in_owning_profile(tmp_path):
    async def snapshot(**_kw):
        return types.SimpleNamespace(object_id="im-reviewer")

    async def terminate():
        return None

    owner = _profile_home(tmp_path)
    env = _bare(
        ModalEnvironment, owner, _task_id="task-1", _persistent=True, _sync_manager=None,
        _sandbox=types.SimpleNamespace(
            snapshot_filesystem=types.SimpleNamespace(aio=snapshot),
            terminate=types.SimpleNamespace(aio=terminate)),
        _worker=types.SimpleNamespace(run_coroutine=lambda coro, timeout: asyncio.run(coro), stop=lambda: None))

    _in_fresh_thread(lambda: _cleanup_env(env))

    store = json.loads((owner / "modal_snapshots.json").read_text(encoding="utf-8-sig"))
    assert store["direct:task-1"] == "im-reviewer"
    assert not (get_hermes_home() / "modal_snapshots.json").exists()


def test_vercel_snapshot_store_lands_in_owning_profile(tmp_path):
    owner = _profile_home(tmp_path)
    env = _bare(
        VercelSandboxEnvironment, owner, _task_id="task-1", _persistent=True, _lock=threading.Lock(),
        _sync_manager=types.SimpleNamespace(sync_back=lambda: None),
        _sandbox=types.SimpleNamespace(
            snapshot=lambda: {"snapshot_id": "snap-reviewer"}, stop=lambda *a, **kw: None,
            client=types.SimpleNamespace(close=lambda: None)))

    _in_fresh_thread(lambda: _cleanup_env(env))

    _assert_store_in_owner(owner, "vercel_sandbox_snapshots.json", "task-1", "snap-reviewer")


def _config_unavailable(monkeypatch):
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from terminal_backends import teardown_scope

    def unavailable(home, **_kw):
        raise ConfigBackendUnavailable("remote config is unreachable")

    monkeypatch.setattr(teardown_scope, "bind_profile_scope", unavailable)


def test_an_unbindable_owner_is_still_torn_down_in_the_profile_in_effect(tmp_path, monkeypatch, caplog):
    """A config-backend outage raises ``ConfigBackendUnavailable`` (a ``SystemExit``) while the owner
    is bound: the sandbox is still torn down, in the profile in effect (as before owner binding),
    and the reaper thread keeps running."""
    _config_unavailable(monkeypatch)
    owner = _profile_home(tmp_path)
    env = _in_owner(owner, _RecordingEnv)

    _in_fresh_thread(lambda: _teardown_env(env, "task-1"))

    assert env.seen == [get_hermes_home()]
    assert "running its teardown in" in caplog.text


def _skill_sync_manager(owner: Path, launch: Path):
    """A real FileSyncManager built in *owner*: its files resolve lazily against the home in effect,
    and the remote returns one new skill file."""
    import io
    import tarfile

    from terminal_backends.file_sync import FileSyncManager

    for home in (owner, launch):
        (home / "skills" / "s").mkdir(parents=True, exist_ok=True)
        (home / "skills" / "s" / "SKILL.md").write_text("pushed", encoding="utf-8")

    def files():
        skills = get_hermes_home() / "skills"
        return [SyncEntry(str(p), f"/root/.hermes/skills/{rel}", rel)
                for p in sorted(skills.rglob("*.md")) for rel in (p.relative_to(skills).as_posix(),)]

    def download(dest):
        with tarfile.open(dest, "w") as tar:
            for name, body in {"root/.hermes/skills/s/SKILL.md": b"pushed",
                               "root/.hermes/skills/s/new.md": b"from the remote"}.items():
                info = tarfile.TarInfo(name)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))

    uploads = []
    mgr = _in_owner(owner, lambda: FileSyncManager(
        get_files_fn=files, upload_fn=lambda *a: uploads.append(a), delete_fn=lambda *a: None,
        bulk_download_fn=download))
    mgr._pushed_hashes = {"/root/.hermes/skills/s/SKILL.md": "0"}
    return mgr, uploads


def test_sync_back_under_an_unbindable_owner_writes_and_locks_one_home(tmp_path, monkeypatch):
    launch = get_hermes_home()
    owner = _profile_home(tmp_path)
    mgr, _ = _skill_sync_manager(owner, launch)
    _config_unavailable(monkeypatch)

    _in_fresh_thread(mgr.sync_back)

    assert (launch / "skills" / "s" / "new.md").read_bytes() == b"from the remote"
    assert (launch / ".sync.lock").exists()
    assert not (owner / "skills" / "s" / "new.md").exists()
    assert not (owner / ".sync.lock").exists()


def test_a_teardown_that_fell_back_keeps_its_nested_sync_back_in_the_same_profile(tmp_path, monkeypatch):
    """The config comes back between the teardown's bind and its sync-back's: the sync-back stays
    in the fallback profile, so one teardown never splits its files across two profiles."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from terminal_backends import teardown_scope

    launch = get_hermes_home()
    owner = _profile_home(tmp_path)
    mgr, _ = _skill_sync_manager(owner, launch)
    real_bind, calls = teardown_scope.bind_profile_scope, []

    def flapping(home, **kw):
        calls.append(home)
        if len(calls) == 1:
            raise ConfigBackendUnavailable("remote config is unreachable")
        return real_bind(home, **kw)

    monkeypatch.setattr(teardown_scope, "bind_profile_scope", flapping)

    class _SyncingEnv(_RecordingEnv):
        def cleanup(self):
            mgr.sync_back()

    env = _in_owner(owner, _SyncingEnv)
    _in_fresh_thread(lambda: _teardown_env(env, "task-1"))

    assert calls == [owner]
    assert (launch / "skills" / "s" / "new.md").exists()
    assert not (owner / "skills" / "s" / "new.md").exists()


def test_sync_under_an_unbindable_owner_uploads_nothing_and_warns_once(tmp_path, monkeypatch, caplog):
    launch = get_hermes_home()
    owner = _profile_home(tmp_path)
    mgr, uploads = _skill_sync_manager(owner, launch)
    _config_unavailable(monkeypatch)

    _in_fresh_thread(lambda: (mgr.sync(force=True), mgr.sync(force=True)))

    assert uploads == []
    assert caplog.text.count("skipping sync for profile") == 1


def test_a_launch_profile_env_collected_in_another_profile_binds_the_launch_scope(tmp_path, monkeypatch):
    """Multiplexed: a launch-profile env collected during another profile's turn goes to an empty
    worker, which must bind the launch scope rather than run with nothing bound."""
    from hermes_scope import current_scope
    from terminal_backends import teardown_scope

    monkeypatch.setattr(teardown_scope, "is_multiplex_active", lambda: True)
    launch = get_hermes_home()
    seen = []

    class _LaunchEnv(_RecordingEnv):
        def cleanup(self):
            scope = current_scope()
            seen.append(None if scope is None else Path(scope.agent).resolve())

    holder = [_LaunchEnv()]

    def drop_during_another_profiles_turn():
        token = set_hermes_home_override(_profile_home(tmp_path))
        try:
            holder.clear()  # the last reference: __del__ runs on this thread, under the other profile
        finally:
            reset_hermes_home_override(token)

    _in_fresh_thread(drop_during_another_profiles_turn)
    assert teardown_scope.wait_for_finalizers(timeout=10)

    assert seen == [launch.resolve()]


def test_modal_still_terminates_when_its_sync_back_fails(tmp_path):
    events = []

    async def terminate():
        events.append("terminate")

    def failing_sync_back():
        raise RuntimeError("download failed")

    owner = _profile_home(tmp_path)
    env = _bare(
        ModalEnvironment, owner, _task_id="task-1", _persistent=False,
        _sync_manager=types.SimpleNamespace(sync_back=failing_sync_back),
        _sandbox=types.SimpleNamespace(terminate=types.SimpleNamespace(aio=terminate)),
        _worker=types.SimpleNamespace(run_coroutine=lambda coro, timeout: asyncio.run(coro),
                                      stop=lambda: events.append("stop")))

    _in_fresh_thread(lambda: _cleanup_env(env))

    assert events == ["terminate", "stop"]


def test_handed_off_cleanup_of_a_same_profile_env_keeps_the_collecting_context():
    """Collected on a loop thread, a same-profile env's cleanup moves to a worker but still sees the
    context it would have seen inline (the profile's secrets and terminal policy)."""
    import contextvars

    from terminal_backends import teardown_scope

    marker = contextvars.ContextVar("marker")
    seen = []

    class _LoopCollected(_RecordingEnv):
        def cleanup(self):
            seen.append((threading.current_thread() is threading.main_thread(), marker.get(None)))

    async def drop():
        marker.set("collector")
        env = _LoopCollected()
        del env  # collected on the loop thread: handed to a finalizer worker

    asyncio.run(drop())
    assert teardown_scope.wait_for_finalizers(timeout=10)

    assert seen == [(False, "collector")]
