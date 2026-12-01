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
from tools.environments.base import BaseEnvironment
from tools.environments.modal import ModalEnvironment
from tools.environments.vercel_sandbox import VercelSandboxEnvironment
from tools.terminal_tool_lifecycle import _cleanup_env, _evict_environment_for_task, _teardown_env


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
        except Exception as exc:  # surfaced to the test below
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    t.join(timeout=30)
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
    from tools.environments.sandbox_conformance import hosted_scope_for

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


def test_an_unbindable_owner_fails_the_teardown_without_ending_the_reaper(tmp_path, monkeypatch, caplog):
    """A config-backend outage raises ``ConfigBackendUnavailable`` (a ``SystemExit``) while the owner
    is bound. The teardown fails like any other cleanup error: the reaper thread keeps running, and
    nothing runs against the launch profile's files in the owner's place."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from tools.environments import teardown_scope

    def unavailable(home, **_kw):
        raise ConfigBackendUnavailable("remote config is unreachable")

    monkeypatch.setattr(teardown_scope, "bind_profile_scope", unavailable)
    owner = _profile_home(tmp_path)
    env = _in_owner(owner, _RecordingEnv)

    _in_fresh_thread(lambda: _teardown_env(env, "task-1"))

    assert env.seen == []
    assert "Error cleaning up environment for task task-1" in caplog.text


def test_handed_off_cleanup_of_a_same_profile_env_keeps_the_collecting_context():
    """Collected on a loop thread, a same-profile env's cleanup moves to a worker but still sees the
    context it would have seen inline (the profile's secrets and terminal policy)."""
    import contextvars

    from tools.environments import teardown_scope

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
