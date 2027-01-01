"""Disappearing named assignee: boundary scrub, real client owner refusal, and recovery."""
import asyncio
from contextlib import asynccontextmanager, closing
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def isolated_managed_loader(monkeypatch):
    from hermes_cli import env_loader, managed_scope
    monkeypatch.setattr(env_loader, "_MANAGED_DOTENV_KEYS", set())
    managed_scope.invalidate_managed_cache()
    yield
    managed_scope.invalidate_managed_cache()


@pytest.mark.parametrize("managed_mode", [None, "real"])
@pytest.mark.parametrize("runtime", [None, 900])
def test_disappearing_named_assignee_refuses_inherited_owner_then_selects_real_owner(
    tmp_path, monkeypatch, runtime, managed_mode, capsys
):
    from gateway import systemd_scope
    from hermes_cli import (
        env_loader,
        gateway_client,
        kanban_db as kb,
        kanban_db_dispatch as dispatch,
        kanban_worker_client,
    )
    from hermes_cli.kanban_db_connect import connect
    import hermes_constants

    real_home = tmp_path / "real"
    real_home.mkdir()
    root = tmp_path / ".hermes"
    dispatcher = root / "profiles" / "dispatcher"
    assignee = root / "profiles" / "worker"
    (dispatcher / "home").mkdir(parents=True)
    assignee.mkdir(parents=True)
    (root / "config.yaml").write_text("terminal:\n  backend: local\n")
    (dispatcher / "config.yaml").write_text(
        "terminal:\n  backend: docker\n" + ("  home_mode: profile\n" if not managed_mode else "")
    )
    (dispatcher / ".env").write_text("DISPATCHER_ONLY_SETTING=leak\nOPENAI_API_KEY=sk-dispatcher-secret\n")
    (assignee / "config.yaml").write_text("terminal:\n  backend: local\n")
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(hermes_constants, "_PINNED_PROCESS_HERMES_HOME", str(dispatcher))
    for key, value in {
        "HOME": str(dispatcher / "home"),
        "HERMES_REAL_HOME": str(real_home),
        "HERMES_HOME": str(dispatcher),
        "HERMES_KANBAN_HOME": str(root),
        "DISPATCHER_ONLY_SETTING": "leak",
        "OPENAI_API_KEY": "sk-dispatcher-secret",
        "TERMINAL_ENV": "docker",
        "TERMINAL_DOCKER_IMAGE": "stale",
        "terminal_home_mode": "profile",
        "TERMINAL_HOME_MODE": "profile",
        "TERMINAL_DOCKER_FORWARD_ENV": '["SECRET"]',
        "terminal_docker_image": "stale-lower",
        "TERMINAL_TIMEOUT": "17",
        "TERMINAL_MAX_FOREGROUND_TIMEOUT": "19",
        "TERMINAL_UNRELATED": "keep",
    }.items():
        monkeypatch.setenv(key, value)
    if managed_mode:
        managed = tmp_path / "managed"
        managed.mkdir()
        (managed / ".env").write_text(f"TERMINAL_HOME_MODE={managed_mode}\n")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
        env_loader.load_hermes_dotenv(hermes_home=dispatcher, load_external_secrets=False)

    before = dict(os.environ)
    captured = {}

    def popen(argv, **kwargs):
        captured.update(argv=list(argv), env=dict(kwargs["env"]), cwd=kwargs["cwd"])
        return SimpleNamespace(pid=424242)

    monkeypatch.setattr(dispatch, "_restart_safe_worker_argv", lambda task, argv: argv)
    monkeypatch.setattr(systemd_scope, "systemd_user_bus_env", lambda env: env)
    monkeypatch.setattr(dispatch, "_open_worker_log", lambda task, board: open(os.devnull, "wb"))
    monkeypatch.setattr(dispatch.subprocess, "Popen", popen)

    parked = assignee.with_name("parked")

    def spawn_after_assignee_disappears(task, ws, board=None):
        assert assignee.exists()
        assignee.rename(parked)
        return dispatch._default_spawn(task, ws, board=board)

    kb.create_board("owned")
    with closing(connect(board="owned")) as conn:
        task_id = kb.create_task(
            conn,
            title="disappearing-worker",
            assignee="worker",
            workspace_kind="dir",
            workspace_path=str(workspace),
            max_runtime_seconds=runtime,
        )
        result = dispatch.dispatch_once(
            conn, spawn_fn=spawn_after_assignee_disappears, board="owned", reconcile_orphans=False
        )
    assert result.spawned and result.spawned[0][0] == task_id
    assert captured["argv"][-3:] == ["-P", "-m", "hermes_cli.kanban_worker_client"]

    env = captured["env"]
    canonical = {"TERMINAL_ENV", "TERMINAL_DOCKER_IMAGE", "TERMINAL_DOCKER_FORWARD_ENV", "TERMINAL_HOME_MODE"}
    if managed_mode:
        canonical.remove("TERMINAL_HOME_MODE")
        assert env["TERMINAL_HOME_MODE"] == managed_mode
    assert not {key for key in env if key.upper() in canonical}
    assert "HERMES_HOME" not in env
    assert "OPENAI_API_KEY" not in env
    assert "DISPATCHER_ONLY_SETTING" not in env
    for scratch_key in ("TMPDIR", "TMP", "TEMP", "HERMES_SCRATCH_DIR"):
        if scratch_key in env:
            assert not Path(env[scratch_key]).resolve().is_relative_to(dispatcher.resolve())
    assert env["HOME"] == str(real_home)
    assert env["TERMINAL_CWD"] == captured["cwd"] == str(workspace)
    assert env["HERMES_PROFILE"] == "worker" and env["HERMES_KANBAN_TASK"] == task_id
    assert env["HERMES_SESSION_SOURCE"] == "kanban"
    assert env["TERMINAL_UNRELATED"] == "keep"
    if runtime is None:
        assert "TERMINAL_TIMEOUT" not in env
        assert env["TERMINAL_MAX_FOREGROUND_TIMEOUT"] == "19"
    else:
        assert env["TERMINAL_TIMEOUT"] == env["TERMINAL_MAX_FOREGROUND_TIMEOUT"] == "870"

    # Real kanban_worker_client handoff while the named assignee is missing: must fail closed
    # before dialing any gateway rather than submitting under the dispatcher's or default home.
    dialed_homes: list[Path] = []

    @asynccontextmanager
    async def spy_connect_gateway(*args, **kwargs):
        dialed_homes.append(hermes_constants.get_hermes_home())
        raise AssertionError("connect_gateway must not be called for a missing named assignee")
        yield  # pragma: no cover

    monkeypatch.setattr(gateway_client, "connect_gateway", spy_connect_gateway)
    monkeypatch.setattr(kanban_worker_client, "_register_worker", lambda params, board_db: True)
    with patch.dict(os.environ, env, clear=True):
        rc = kanban_worker_client._submit()
    assert rc == 1
    assert dialed_homes == []
    assert "worker" in capsys.readouterr().err

    # Once the named assignee exists again, kanban_worker_client selects that exact owner home.
    parked.rename(assignee)

    class _FakeClient:
        def __init__(self):
            self.events = asyncio.Queue()

        async def rpc(self, method, **kwargs):
            assert method == "kanban.run"
            return {"session_id": "s-1", "receipt": {"admission_id": "a-1", "status": "terminal"}}

    @asynccontextmanager
    async def recording_connect_gateway(*args, **kwargs):
        dialed_homes.append(hermes_constants.get_hermes_home())
        yield _FakeClient()

    monkeypatch.setattr(gateway_client, "connect_gateway", recording_connect_gateway)
    monkeypatch.setattr(kanban_worker_client, "_exit_code", lambda receipt, params, board_db: 0)
    with patch.dict(os.environ, env, clear=True):
        rc = kanban_worker_client._submit()
    assert rc == 0
    assert dialed_homes == [assignee]
    assert dict(os.environ) == before


@pytest.mark.parametrize("bad_profile", ["..", "../other", "/etc/passwd", "a/b"])
def test_resolve_profile_owner_home_rejects_traversal_and_abs_paths(tmp_path, monkeypatch, bad_profile):
    from hermes_cli import kanban_worker_client

    root = tmp_path / ".hermes"
    root.mkdir()
    (root / "config.yaml").write_text("{}\n")
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(root))
    monkeypatch.setenv("HERMES_HOME", "   ")
    monkeypatch.setenv("HERMES_PROFILE", bad_profile)
    with pytest.raises(ValueError):
        kanban_worker_client._resolve_profile_owner_home()
