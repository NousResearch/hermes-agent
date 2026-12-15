"""A backend that confines execution keeps the file tools inside it.

The file tools answer reads, writes, patches and searches on the host when the terminal backend runs
on the host. A backend that subclasses ``LocalEnvironment`` but confines its commands (a bubblewrap
sandbox: bind mounts, read-only paths, its own ``$TMPDIR``) sets ``uses_host_filesystem = False``, and
then every file tool goes through ``env.execute`` and sees what the sandbox sees.

The test backend exposes a real directory under a second path, the way a bind mount does: the view
path exists only for commands it runs, so a tool result that names it came through ``execute``.
"""

import json
import shlex
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest

from agent import terminal_env_registry as reg
from agent.checkpoints.manager import CheckpointManager
from agent.terminal_env_provider import TerminalEnvironmentProvider
from agent.tool_executor import _ensure_file_checkpoint
from terminal_backends.local import LocalEnvironment
from terminal_backends.workspace_paths import _resolve_path_for_task
from tools import terminal_tool
from tools.builtin.files.tool import clear_file_ops_cache
from tools.registry import registry

# The host fast path is POSIX-only (``_native_read_enabled``); Windows always takes the shell path.
pytestmark = pytest.mark.platforms("posix")


class _MountedViewEnv(LocalEnvironment):
    """Commands see ``real`` at ``view``; the host sees only ``real``."""

    def __init__(self, view: str, real: str, *, remote_home: str | None = None):
        super().__init__(cwd=real, timeout=30, persistent=False)
        self._view, self._real, self._remote_home = view, real, remote_home

    def execute(self, command, cwd="", **kwargs):
        cmd = command.replace(self._view, self._real)
        if self._remote_home is not None:
            cmd = f"export HOME={shlex.quote(self._remote_home)}; {cmd}"
        result = super().execute(cmd, cwd=cwd.replace(self._view, self._real), **kwargs)
        result["output"] = result.get("output", "").replace(self._real, self._view)
        return result


class _ConfinedEnv(_MountedViewEnv):
    """Host-local sandbox (bubblewrap model): ``uses_host_filesystem = False``, ``is_local = True``."""

    uses_host_filesystem = False


class _RemoteMountedEnv(_ConfinedEnv):
    """Remote plugin environment (``is_local = False``, ``uses_host_filesystem = False``)."""

    is_local = False
    _hermes_backend_name = "remote_box"


class _FakePluginProvider(TerminalEnvironmentProvider):
    """Test plugin provider with configurable ``is_remote`` / ``is_container`` flags."""

    def __init__(self, name: str, *, is_remote: bool, is_container: bool = False,
                 factory=None, default_cwd: str | None = None):
        self._name = name
        self.is_remote = is_remote
        self.is_container = is_container
        self._factory = factory
        self._default_cwd = default_cwd

    @property
    def name(self) -> str:
        return self._name

    @property
    def display_name(self) -> str:
        return self._name

    @property
    def default_cwd(self):
        return self._default_cwd

    def is_available(self) -> bool:
        return True

    def create_environment(self, *, cwd, timeout, task_id="default", image=None, container_config=None, **kwargs):
        assert self._factory is not None
        return self._factory(cwd=cwd, task_id=task_id)


def _dispatch(name, task_id, **arguments):
    return json.loads(registry.dispatch(name, arguments, task_id=task_id))


@pytest.fixture
def mounted(tmp_path, monkeypatch, request):
    """``(env, view, real, task_id)`` with the env active for the task; ``a.txt`` holds two lines."""
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)  # the fast path at its default: on
    view, real = tmp_path / "view", tmp_path / "real"
    real.mkdir()
    (real / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    env = request.param(str(view), str(real))
    task_id = f"confined-{request.node.name}"
    monkeypatch.setitem(terminal_tool._active_environments, terminal_tool._resolve_container_task_id(task_id), env)
    yield env, view, real, task_id
    clear_file_ops_cache()
    env.cleanup()


@pytest.mark.parametrize("mounted", [_ConfinedEnv], indirect=True)
def test_confined_backend_runs_every_file_tool_through_execute(mounted):
    _env, view, real, task = mounted

    read = _dispatch("read_file", task, path=str(view / "a.txt"))
    assert "alpha" in read.get("content", ""), read

    written = _dispatch("write_file", task, path=str(view / "b.txt"), content="gamma\n")
    assert "error" not in written, written
    assert (real / "b.txt").read_text(encoding="utf-8") == "gamma\n"

    patched = _dispatch("patch", task, path=str(view / "a.txt"), old_string="beta", new_string="delta")
    assert "error" not in patched, patched
    assert (real / "a.txt").read_text(encoding="utf-8") == "alpha\ndelta\n"

    found = _dispatch("search_files", task, pattern="delta", path=str(view))
    assert [m["path"] for m in found.get("matches", [])] == [str(view / "a.txt")], found

    assert not view.exists(), "a file tool touched the host path instead of the sandbox"


@pytest.mark.parametrize("mounted", [_ConfinedEnv], indirect=True)
def test_file_tools_follow_an_environment_replaced_under_their_key(mounted, monkeypatch):
    """An eviction (degraded backend, sandbox image switch) drops the env without the file tools'
    cache; the env created next under the same key must serve the file tools, not the dead one."""
    env, view, real, task = mounted
    key = terminal_tool._resolve_container_task_id(task)
    previous = LocalEnvironment(cwd=str(real), timeout=30, persistent=False)
    monkeypatch.setitem(terminal_tool._active_environments, key, previous)
    assert "alpha" in _dispatch("read_file", task, path=str(real / "a.txt")).get("content", "")

    monkeypatch.setitem(terminal_tool._active_environments, key, env)
    read = _dispatch("read_file", task, path=str(view / "a.txt"))
    previous.cleanup()
    assert "alpha" in read.get("content", ""), read


@pytest.fixture
def symlinked(tmp_path, monkeypatch, request):
    """``(env, view, real, host_target, remote_home, task_id)``: on the HOST ``view`` is a symlink to
    ``host_target``, while the env's commands see ``view`` as ``real`` — the shape of a remote backend
    where a host symlink is a real directory on the other machine. Registers a matching plugin provider."""
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    env_cls, backend_name, is_remote = request.param
    real, host_target, remote_home = tmp_path / "real", tmp_path / "host_target", tmp_path / "remote_home"
    real.mkdir()
    host_target.mkdir()
    remote_home.mkdir()
    (real / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    view = tmp_path / "view"
    view.symlink_to(host_target, target_is_directory=True)
    reg._reset_for_tests()
    reg.register_provider(_FakePluginProvider(backend_name, is_remote=is_remote, is_container=False))
    env = env_cls(str(view), str(real), remote_home=str(remote_home))
    env._hermes_backend_name = backend_name
    env.env_type = backend_name
    monkeypatch.setenv("TERMINAL_ENV", backend_name)
    task_id = f"symlinked-{request.node.name}"
    monkeypatch.setitem(terminal_tool._active_environments, terminal_tool._resolve_container_task_id(task_id), env)
    yield env, view, real, host_target, remote_home, task_id
    clear_file_ops_cache()
    env.cleanup()
    reg._reset_for_tests()


@pytest.mark.parametrize("symlinked", [(_RemoteMountedEnv, "remote_box", True)], indirect=True)
def test_remote_plugin_backend_host_symlink_does_not_redirect_writes_or_patches(symlinked):
    """For a remote plugin backend (``is_remote=True, is_container=False``), a host symlink at the
    target path must not rewrite writes or patches onto the host target, and host checkpoints are off."""
    _env, view, real, host_target, _remote_home, task = symlinked

    written = _dispatch("write_file", task, path=str(view / "new" / "TASK.md"), content="gamma\n")
    assert "error" not in written, written
    assert (real / "new" / "TASK.md").read_text(encoding="utf-8") == "gamma\n"

    patched = _dispatch("patch", task, path=str(view / "a.txt"), old_string="beta", new_string="delta")
    assert "error" not in patched, patched
    assert (real / "a.txt").read_text(encoding="utf-8") == "alpha\ndelta\n"

    assert not (host_target / "new").exists()
    assert not (host_target / "a.txt").exists()

    mgr = CheckpointManager(enabled=True)
    reason = mgr.unsupported_backend_reason(task)
    assert reason is not None and "remote_box" in reason
    assert "container" not in reason and "that backend, not this host" in reason
    _ensure_file_checkpoint(SimpleNamespace(_checkpoint_mgr=mgr), "write_file", {"path": str(real / "a.txt")}, task)
    assert mgr.list_checkpoints(str(real)) == []


@pytest.mark.parametrize("symlinked", [(_RemoteMountedEnv, "remote_box", True)], indirect=True)
def test_remote_plugin_backend_tilde_expands_in_backend_and_blocks_escape(symlinked, monkeypatch, tmp_path):
    """On a remote plugin backend, ``~`` stays literal through path resolution and is expanded by the
    backend's shell (``$HOME``) — never the host profile home or ``_hermes_sandbox_home``. Climbing
    above ``~`` is refused by the escape guard."""
    env, _view, _real, _host_target, remote_home, task = symlinked
    start_dir = tmp_path / "start_dir"
    host_home = tmp_path / "host_home"
    start_dir.mkdir()
    host_home.mkdir()
    env._hermes_sandbox_home = str(start_dir)  # simulates a provider default_cwd != remote $HOME
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda env=None: str(host_home))

    written = _dispatch("write_file", task, path="~/tilde.txt", content="gamma\n")
    assert "error" not in written, written
    assert written.get("resolved_path") == "~/tilde.txt"
    assert (remote_home / "tilde.txt").read_text(encoding="utf-8") == "gamma\n"
    assert not (host_home / "tilde.txt").exists()
    assert not (start_dir / "tilde.txt").exists()

    read = _dispatch("read_file", task, path="~/tilde.txt")
    assert "gamma" in read.get("content", ""), read

    patched = _dispatch("patch", task, path="~/tilde.txt", old_string="gamma", new_string="delta")
    assert "error" not in patched, patched
    assert (remote_home / "tilde.txt").read_text(encoding="utf-8") == "delta\n"

    escaped = _dispatch("write_file", task, path="~/../../etc/cron.d/evil", content="x\n")
    assert "climbs above" in escaped.get("error", ""), escaped


def test_remote_plugin_backend_uncached_env_resolves_without_bringup(tmp_path, monkeypatch):
    """With a registered remote plugin provider and NO cached environment, path resolution and
    checkpoint checks classify statically without starting the environment, and the subsequent
    dispatched file tool writes in the backend's namespace."""
    monkeypatch.delenv("HERMES_NATIVE_FILE_READ", raising=False)
    real, host_target, remote_home, host_home = (
        tmp_path / "real", tmp_path / "host_target", tmp_path / "remote_home", tmp_path / "host_home",
    )
    for d in (real, host_target, remote_home, host_home):
        d.mkdir()
    view = tmp_path / "view"
    view.symlink_to(host_target, target_is_directory=True)
    created: list[_RemoteMountedEnv] = []

    def _factory(*, cwd, task_id):
        env = _RemoteMountedEnv(str(view), str(real), remote_home=str(remote_home))
        created.append(env)
        return env

    reg._reset_for_tests()
    reg.register_provider(
        _FakePluginProvider("remote_uncached", is_remote=True, is_container=False,
                            factory=_factory, default_cwd=str(view)),
    )
    monkeypatch.setenv("TERMINAL_ENV", "remote_uncached")
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda env=None: str(host_home))
    task = "uncached-remote-plugin"
    key = terminal_tool._resolve_container_task_id(task)
    terminal_tool._active_environments.pop(key, None)
    try:
        # Static classification: no host symlink deref, no host ~ expansion, no env bring-up.
        assert _resolve_path_for_task(str(view / "new" / "TASK.md"), task) == PurePosixPath(
            str(view / "new" / "TASK.md")
        )
        assert _resolve_path_for_task("~/tilde.txt", task) == PurePosixPath("~/tilde.txt")
        reason = CheckpointManager(enabled=True).unsupported_backend_reason(task)
        assert reason is not None and "remote_uncached" in reason and "container" not in reason
        assert created == [], "path resolution and checkpoint check must not bring up the environment"

        # Now dispatch writes through the real plugin creation path.
        written = _dispatch("write_file", task, path=str(view / "new" / "TASK.md"), content="remote\n")
        assert "error" not in written, written
        assert len(created) == 1
        assert (real / "new" / "TASK.md").read_text(encoding="utf-8") == "remote\n"
        assert not (host_target / "new").exists()

        tilde_written = _dispatch("write_file", task, path="~/tilde.txt", content="home\n")
        assert "error" not in tilde_written, tilde_written
        assert tilde_written.get("resolved_path") == "~/tilde.txt"
        assert (remote_home / "tilde.txt").read_text(encoding="utf-8") == "home\n"
        assert not (host_home / "tilde.txt").exists()
    finally:
        clear_file_ops_cache()
        terminal_tool._active_environments.pop(key, None)
        for env in created:
            env.cleanup()
        reg._reset_for_tests()


@pytest.mark.parametrize("symlinked", [(_ConfinedEnv, "local_bwrap", False)], indirect=True)
def test_host_local_sandbox_plugin_keeps_host_semantics_tilde_and_checkpoints(symlinked, monkeypatch, tmp_path):
    """A host-local sandbox plugin (``is_remote=False, is_container=False``, e.g. bubblewrap)
    operates on THIS host's filesystem: it keeps host symlink resolution, host ``~``, and checkpoints."""
    _env, view, real, host_target, remote_home, task = symlinked
    host_home = tmp_path / "host_home"
    host_home.mkdir()
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda env=None: str(host_home))

    written_link = _dispatch("write_file", task, path=str(view / "via_link.txt"), content="host\n")
    assert "error" not in written_link, written_link
    assert (host_target / "via_link.txt").read_text(encoding="utf-8") == "host\n"
    assert not (real / "via_link.txt").exists()

    written_tilde = _dispatch("write_file", task, path="~/confined.txt", content="home\n")
    assert "error" not in written_tilde, written_tilde
    assert (host_home / "confined.txt").read_text(encoding="utf-8") == "home\n"
    assert not (remote_home / "confined.txt").exists()

    mgr = CheckpointManager(enabled=True)
    assert mgr.unsupported_backend_reason(task) is None
    _ensure_file_checkpoint(SimpleNamespace(_checkpoint_mgr=mgr), "write_file", {"path": str(real / "a.txt")}, task)
    assert len(mgr.list_checkpoints(str(real))) == 1


def test_local_backend_keeps_host_tilde_and_checkpoints(tmp_path, monkeypatch):
    """The plain local backend still expands ``~`` to the host profile home and takes host checkpoints."""
    workspace = tmp_path / "workspace"
    host_home = tmp_path / "host_home"
    workspace.mkdir()
    host_home.mkdir()
    target = workspace / "a.txt"
    target.write_text("before\n", encoding="utf-8")
    env = LocalEnvironment(cwd=str(workspace), timeout=30, persistent=False)
    task = "local-regression-check"
    monkeypatch.setitem(terminal_tool._active_environments, terminal_tool._resolve_container_task_id(task), env)
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda env=None: str(host_home))
    try:
        written = _dispatch("write_file", task, path="~/local.txt", content="ok\n")
        assert "error" not in written, written
        assert (host_home / "local.txt").read_text(encoding="utf-8") == "ok\n"
        assert written.get("resolved_path") == str((host_home / "local.txt").resolve())

        mgr = CheckpointManager(enabled=True)
        assert mgr.unsupported_backend_reason(task) is None
        _ensure_file_checkpoint(SimpleNamespace(_checkpoint_mgr=mgr), "write_file", {"path": str(target)}, task)
        assert len(mgr.list_checkpoints(str(workspace))) == 1
    finally:
        clear_file_ops_cache()
        env.cleanup()


@pytest.mark.parametrize("mounted", [_MountedViewEnv], indirect=True)
def test_host_backend_keeps_the_host_fast_path(mounted):
    _env, view, real, task = mounted

    read = _dispatch("read_file", task, path=str(view / "a.txt"))
    assert "alpha" not in json.dumps(read), read

    written = _dispatch("write_file", task, path=str(view / "b.txt"), content="gamma\n")
    assert "error" not in written, written
    assert (view / "b.txt").read_text(encoding="utf-8") == "gamma\n"
    assert not (real / "b.txt").exists()
