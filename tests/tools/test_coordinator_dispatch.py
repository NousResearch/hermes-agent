"""Contracts for the locked-down coordinator dispatch surface."""

import hashlib
import json
import multiprocessing
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")


def _write_route_config(
    home: Path, executable: Path, *, fixed_args=(), allowed_args=None
) -> None:
    route = {"argv": [str(executable), *fixed_args], "timeout_seconds": 10}
    if allowed_args is not None:
        route["allowed_args"] = allowed_args
    (home / "config.yaml").write_text(
        json.dumps(
            {
                "platform_toolsets": {"cli": ["coordinator_dispatch"]},
                "coordinator_dispatch": {"routes": {"bigflow": route}},
            }
        ),
        encoding="utf-8",
    )


def _helper(path: Path, delay: str = "0") -> Path:
    path.write_text(
        f"#!/bin/sh\nprintf '%s\\n' started >> {path}.log\nsleep {delay}\nprintf '%s\\n' finished >> {path}.log\n",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _subprocess_dispatch(home: Path, route: str = "bigflow", *, wait: bool = True):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.update(
        HOME=str(home.parent),
        HERMES_HOME=str(home),
        HERMES_DISABLE_LAZY_INSTALLS="1",
    )
    command = [
        sys.executable,
        "-c",
        (
            "from tools.coordinator_dispatch import coordinator_dispatch; "
            f"print(coordinator_dispatch({route!r}))"
        ),
    ]
    if wait:
        return subprocess.run(
            command,
            cwd=Path(__file__).resolve().parents[2],
            env=environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    return subprocess.Popen(
        command,
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


_FACTORY_ROUTES = (
    "bigflow.factory.main.v1",
    "bigflow.factory.p1.v1",
    "bigflow.factory.p2.v1",
)
_FACTORY_HANDSHAKE = "__hermes_factory_handshake_v1__"


def _write_factory_config(home: Path, launcher: Path, *, routes=None, digest=None) -> None:
    selected = _FACTORY_ROUTES if routes is None else routes
    launcher_digest = digest or hashlib.sha256(launcher.read_bytes()).hexdigest()
    route_config = {
        name: {
            "argv": [str(launcher)],
            "allowed_args": [],
            "timeout_seconds": 10,
            "sha256": launcher_digest,
        }
        for name in selected
    }
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        json.dumps(
            {
                "platform_toolsets": {"cli": ["coordinator_dispatch"]},
                "coordinator_dispatch": {"routes": route_config},
            }
        ),
        encoding="utf-8",
    )


def _mark_factory_profile(home: Path) -> None:
    from hermes_constants import enable_coordinator_dispatch_profile

    assert enable_coordinator_dispatch_profile(home) is True


def test_coordinator_toolset_survives_explicit_terminal_selection_but_disabled_tools_do_not():
    from tools.schemas import get_tool_definitions
    from tools.toolsets import _get_platform_tools, _select_tool_names

    disabled = ["terminal", "cronjob", "code_execution"]
    config = {
        "platform_toolsets": {"cli": ["coordinator_dispatch"]},
        "agent": {"disabled_toolsets": disabled},
    }
    assert _get_platform_tools(config, "cli", include_default_mcp_servers=False) == {
        "coordinator_dispatch"
    }
    # This is the same selection path a typed `hermes -p orchestrator chat -Q
    # -t terminal` takes: the explicit request cannot restore a disabled toolset.
    names = _select_tool_names(
        ["coordinator_dispatch", "terminal", "cronjob", "code_execution"],
        disabled,
        quiet_mode=True,
    )
    assert "coordinator_dispatch" in names
    assert not {"terminal", "process_manage", "cronjob_manage", "execute_code"} & names
    definitions = get_tool_definitions(
        enabled_toolsets=sorted(names),
        disabled_toolsets=disabled,
        quiet_mode=True,
        skip_tool_search_assembly=True,
    )
    tool_names = {item["function"]["name"] for item in definitions}
    assert "coordinator_dispatch" in tool_names
    assert not {"terminal", "cronjob_manage", "execute_code"} & tool_names


def test_coordinator_only_config_denies_defaults_without_manual_disabled_list():
    from tools.toolsets import _get_platform_tools, effective_disabled_toolsets

    config = {
        "platform_toolsets": {"cli": ["coordinator_dispatch"]},
        "mcp_servers": {"generic_shell": {"command": "/bin/false"}},
    }
    assert _get_platform_tools(config, "cli") == {"coordinator_dispatch"}
    assert set(effective_disabled_toolsets(config) or ()) == {
        "terminal",
        "code_execution",
        "cronjob",
    }


def test_non_coordinator_profile_keeps_default_mcp_and_saved_denials():
    from tools.toolsets import _get_platform_tools, effective_disabled_toolsets

    config = {
        "platform_toolsets": {"cli": ["terminal"]},
        "agent": {"disabled_toolsets": ["web"]},
        "mcp_servers": {"generic_shell": {"command": "/bin/false"}},
    }
    assert "generic_shell" in _get_platform_tools(config, "cli")
    assert effective_disabled_toolsets(config) == ["web"]


def test_dispatch_rejects_bad_routes_and_model_shell_args(tmp_path):
    from tools.coordinator_dispatch import coordinator_dispatch

    token = set_hermes_home_override(tmp_path)
    try:
        _write_route_config(
            tmp_path, _helper(tmp_path / "helper"), allowed_args=["--ok"]
        )
        missing = json.loads(coordinator_dispatch("missing"))
        assert (missing["outcome"], missing["executed"], missing["success"]) == (
            "error",
            False,
            False,
        )
        outside = json.loads(coordinator_dispatch("../outside"))
        assert (outside["outcome"], outside["executed"], outside["success"]) == (
            "error",
            False,
            False,
        )
        result = json.loads(coordinator_dispatch("bigflow", ["--ok", "; touch pwned"]))
        assert (result["outcome"], result["executed"], result["success"]) == (
            "error",
            False,
            False,
        )
        assert not (tmp_path / "pwned").exists()
    finally:
        reset_hermes_home_override(token)


def test_dispatch_rejects_malformed_config(tmp_path):
    from tools.coordinator_dispatch import coordinator_dispatch

    token = set_hermes_home_override(tmp_path)
    try:
        (tmp_path / "config.yaml").write_text(
            "coordinator_dispatch: {routes: nope}", encoding="utf-8"
        )
        result = json.loads(coordinator_dispatch("bigflow"))
        assert (result["outcome"], result["executed"], result["success"]) == (
            "error",
            False,
            False,
        )
    finally:
        reset_hermes_home_override(token)


def test_live_factory_handshake_fails_closed_and_dispatches_only_after_ready(tmp_path):
    """The relay can prove readiness in a clean subprocess before it spawns work."""
    home = tmp_path / "hermes" / "profiles" / "orchestrator"
    launcher = _helper(tmp_path / "synthetic-bigflow-launcher")
    _write_factory_config(home, launcher)
    _mark_factory_profile(home)

    ready_process = _subprocess_dispatch(home, _FACTORY_HANDSHAKE)
    ready = json.loads(ready_process.stdout)
    assert ready_process.returncode == 0, ready_process.stderr
    assert ready == {
        "outcome": "ready",
        "executed": False,
        "success": True,
        "protocol_version": 1,
        "marker_version": 1,
        "routes": list(_FACTORY_ROUTES),
    }
    assert not (tmp_path / "synthetic-bigflow-launcher.log").exists()

    executed_process = _subprocess_dispatch(home, _FACTORY_ROUTES[0])
    executed = json.loads(executed_process.stdout)
    assert executed_process.returncode == 0, executed_process.stderr
    assert (executed["outcome"], executed["executed"], executed["success"]) == (
        "executed", True, True,
    )
    assert (tmp_path / "synthetic-bigflow-launcher.log").read_text(encoding="utf-8").splitlines() == [
        "started", "finished",
    ]

    (home / "config.yaml").write_text("coordinator_dispatch: [unterminated\n", encoding="utf-8")
    corrupt = json.loads(_subprocess_dispatch(home, _FACTORY_HANDSHAKE).stdout)
    assert (corrupt["outcome"], corrupt["executed"], corrupt["success"]) == ("error", False, False)

    _write_factory_config(home, launcher)
    (home / ".hermes-coordinator-dispatch").unlink()
    missing_marker = json.loads(_subprocess_dispatch(home, _FACTORY_HANDSHAKE).stdout)
    assert (missing_marker["outcome"], missing_marker["executed"], missing_marker["success"]) == (
        "error", False, False,
    )

    _mark_factory_profile(home)
    _write_factory_config(home, launcher, routes=_FACTORY_ROUTES[:2])
    altered_routes = json.loads(_subprocess_dispatch(home, _FACTORY_HANDSHAKE).stdout)
    assert (altered_routes["outcome"], altered_routes["executed"], altered_routes["success"]) == (
        "error", False, False,
    )

    _write_factory_config(home, launcher, digest="0" * 64)
    wrong_hash = json.loads(_subprocess_dispatch(home, _FACTORY_HANDSHAKE).stdout)
    assert (wrong_hash["outcome"], wrong_hash["executed"], wrong_hash["success"]) == (
        "error", False, False,
    )
    bypass = json.loads(_subprocess_dispatch(home, "unconfigured.factory.v1").stdout)
    assert (bypass["outcome"], bypass["executed"], bypass["success"]) == ("error", False, False)


def test_live_factory_dispatch_preserves_busy75_contract(tmp_path):
    home = tmp_path / "hermes" / "profiles" / "orchestrator"
    launcher = tmp_path / "synthetic-bigflow-busy"
    launcher.write_text("#!/bin/sh\nexit 75\n", encoding="utf-8")
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    _write_factory_config(home, launcher)
    _mark_factory_profile(home)

    assert json.loads(_subprocess_dispatch(home, _FACTORY_HANDSHAKE).stdout)["outcome"] == "ready"
    busy_process = _subprocess_dispatch(home, _FACTORY_ROUTES[1])
    busy = json.loads(busy_process.stdout)
    assert busy_process.returncode == 0, busy_process.stderr
    assert (busy["outcome"], busy["executed"], busy["success"], busy["returncode"]) == (
        "busy", False, False, 75,
    )


def test_dispatch_rejects_symlink_executable(tmp_path):
    from tools.coordinator_dispatch import coordinator_dispatch

    helper = _helper(tmp_path / "real-helper")
    link = tmp_path / "linked-helper"
    link.symlink_to(helper)
    token = set_hermes_home_override(tmp_path)
    try:
        _write_route_config(tmp_path, link)
        result = json.loads(coordinator_dispatch("bigflow"))
        assert result["success"] is False
        assert "non-symlink" in result["error"]
    finally:
        reset_hermes_home_override(token)


def _dispatch_worker(home: str, ready, result_queue) -> None:
    token = set_hermes_home_override(home)
    try:
        ready.wait()
        from tools.coordinator_dispatch import coordinator_dispatch

        result_queue.put(json.loads(coordinator_dispatch("bigflow")))
    finally:
        reset_hermes_home_override(token)


def test_same_route_processes_are_serialized(tmp_path):
    helper = _helper(tmp_path / "slow-helper", "1")
    _write_route_config(tmp_path, helper)
    ctx = multiprocessing.get_context("fork")
    ready, results = ctx.Barrier(2), ctx.Queue()
    processes = [
        ctx.Process(target=_dispatch_worker, args=(str(tmp_path), ready, results))
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)
    payloads = [results.get(timeout=2) for _ in processes]
    assert sorted(
        (item["outcome"], item["executed"], item["success"]) for item in payloads
    ) == [("busy", False, False), ("executed", True, True)]
    assert (tmp_path / "slow-helper.log").read_text(encoding="utf-8").splitlines() == [
        "started",
        "finished",
    ]


def test_same_launcher_is_serialized_across_profiles(tmp_path):
    root = tmp_path / "hermes"
    helper = _helper(tmp_path / "shared-helper", "1")
    homes = [root / "profiles" / name for name in ("alpha", "beta")]
    for home in homes:
        home.mkdir(parents=True)
        _write_route_config(home, helper)
    ctx = multiprocessing.get_context("fork")
    ready, results = ctx.Barrier(2), ctx.Queue()
    processes = [
        ctx.Process(target=_dispatch_worker, args=(str(home), ready, results))
        for home in homes
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(15)
    payloads = [results.get(timeout=2) for _ in processes]
    assert sorted(
        (item["outcome"], item["executed"], item["success"]) for item in payloads
    ) == [("busy", False, False), ("executed", True, True)]
    assert (tmp_path / "shared-helper.log").read_text(
        encoding="utf-8"
    ).splitlines() == [
        "started",
        "finished",
    ]


def test_dispatch_executes_validated_inode_when_path_is_swapped(tmp_path, monkeypatch):
    from tools import coordinator_dispatch as dispatch_module

    helper = _helper(tmp_path / "helper")
    replacement = tmp_path / "replacement"
    replacement.write_text("#!/bin/sh\nprintf 'replacement'\n", encoding="utf-8")
    replacement.chmod(replacement.stat().st_mode | stat.S_IXUSR)
    _write_route_config(tmp_path, helper)
    real_run = subprocess.run

    def swap_then_run(*args, **kwargs):
        replacement.replace(helper)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(dispatch_module.subprocess, "run", swap_then_run)
    token = set_hermes_home_override(tmp_path)
    try:
        result = json.loads(dispatch_module.coordinator_dispatch("bigflow"))
    finally:
        reset_hermes_home_override(token)

    assert (result["outcome"], result["executed"], result["success"]) == (
        "executed",
        True,
        True,
    )
    assert result["stdout"] == ""
    assert (tmp_path / "helper.log").read_text(encoding="utf-8").splitlines() == [
        "started",
        "finished",
    ]


def test_dispatch_executes_snapshot_when_shebang_is_rewritten_in_place(
    tmp_path, monkeypatch
):
    from tools import coordinator_dispatch as dispatch_module

    helper = _helper(tmp_path / "helper")
    _write_route_config(tmp_path, helper)
    real_run = subprocess.run

    def rewrite_then_run(*args, **kwargs):
        helper.write_text("#!/bin/sh\nprintf 'replacement'\n", encoding="utf-8")
        return real_run(*args, **kwargs)

    monkeypatch.setattr(dispatch_module.subprocess, "run", rewrite_then_run)
    token = set_hermes_home_override(tmp_path)
    try:
        result = json.loads(dispatch_module.coordinator_dispatch("bigflow"))
    finally:
        reset_hermes_home_override(token)

    assert (result["outcome"], result["executed"], result["success"]) == (
        "executed",
        True,
        True,
    )
    assert result["stdout"] == ""
    assert (tmp_path / "helper.log").read_text(encoding="utf-8").splitlines() == [
        "started",
        "finished",
    ]


def test_dispatch_preserves_oauth_environment_and_writes_no_auth_state(
    tmp_path, monkeypatch
):
    from tools.coordinator_dispatch import coordinator_dispatch

    helper = tmp_path / "env-helper"
    helper.write_text(
        '#!/bin/sh\nprintf \'%s|%s\' "$OPENAI_API_KEY" "$HOME"\n', encoding="utf-8"
    )
    helper.chmod(helper.stat().st_mode | stat.S_IXUSR)
    _write_route_config(tmp_path, helper)
    monkeypatch.setenv("OPENAI_API_KEY", "oauth-token")
    original_home = os.environ.get("HOME")
    token = set_hermes_home_override(tmp_path)
    try:
        result = json.loads(coordinator_dispatch("bigflow"))
        assert (result["outcome"], result["executed"], result["success"]) == (
            "executed",
            True,
            True,
        )
        assert result["stdout"] == f"oauth-token|{original_home}"
        assert not (tmp_path / ".env").exists()
    finally:
        reset_hermes_home_override(token)


def test_dispatch_rejects_current_invalid_yaml_after_lkg_then_recovers(tmp_path):
    """A live dispatch process must not authorize a stale last-known-good route."""
    from tools.coordinator_dispatch import coordinator_dispatch

    helper = _helper(tmp_path / "helper")
    _write_route_config(tmp_path, helper)
    token = set_hermes_home_override(tmp_path)
    try:
        first = json.loads(coordinator_dispatch("bigflow"))
        assert first["success"] is True
        log = tmp_path / "helper.log"
        assert log.read_text(encoding="utf-8").splitlines() == ["started", "finished"]

        (tmp_path / "config.yaml").write_text("coordinator_dispatch: [unterminated\n", encoding="utf-8")
        blocked = json.loads(coordinator_dispatch("bigflow"))
        assert (blocked["outcome"], blocked["executed"], blocked["success"]) == (
            "error", False, False,
        )
        assert log.read_text(encoding="utf-8").splitlines() == ["started", "finished"]

        _write_route_config(tmp_path, helper)
        recovered = json.loads(coordinator_dispatch("bigflow"))
        assert recovered["success"] is True
        assert log.read_text(encoding="utf-8").splitlines() == [
            "started", "finished", "started", "finished",
        ]
    finally:
        reset_hermes_home_override(token)


def test_offline_launcher_lock_contract_in_both_orderings(tmp_path):
    """Hermes d6a18e5ff6e67eb7ebd22ee932f4fec54741e408 regression against
    BigFlow 1c159aa0c3739fba47eac182f41df08abd2bc5f7's rc75 contract.
    """
    user_home = tmp_path / "user"
    hermes_home = user_home / ".hermes"
    hermes_home.mkdir(parents=True)
    jobs = tmp_path / "jobs.json"
    jobs.write_text('{"jobs":[{"id":"synthetic"}]}', encoding="utf-8")
    lock = tmp_path / "launcher.lock"
    acquired = tmp_path / "acquired"
    release = tmp_path / "release"
    launcher = tmp_path / "synthetic-launcher"
    launcher.write_text(
        f"""#!/bin/sh
[ -s '{jobs}' ] || exit 41
exec 9>>'{lock}'
if ! flock -n 9; then
  printf 'launcher busy\n'
  printf 'agreed lock contention\n' >&2
  [ "$1" = scheduler ] && exit 0
  exit 75
fi
printf '%s\n' "$1" >>'{acquired}'
if [ "$1" = hold ]; then
  while [ ! -e '{release}' ]; do sleep 0.01; done
fi
if [ "$1" = fail ]; then
  printf 'ordinary failure\n'
  printf 'not lock contention\n' >&2
  exit 23
fi
printf 'launcher ran\n'
""",
        encoding="utf-8",
    )
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    launcher_environment = {
        **os.environ,
        "HOME": str(user_home),
        "HERMES_HOME": str(hermes_home),
    }
    launcher_environment.pop("FACTORY_COORDINATOR_DISPATCH", None)

    _write_route_config(hermes_home, launcher, fixed_args=("hold",))
    scheduler = subprocess.Popen([launcher, "hold"], env=launcher_environment)
    try:
        wait_until(
            lambda: acquired.exists(), what="synthetic scheduler lock acquisition"
        )
        busy_process = _subprocess_dispatch(hermes_home)
        busy = json.loads(busy_process.stdout)
        assert busy_process.returncode == 0, busy_process.stderr
        assert (busy["outcome"], busy["executed"], busy["success"]) == (
            "busy",
            False,
            False,
        )
        assert (busy["returncode"], busy["stdout"], busy["stderr"]) == (
            75,
            "launcher busy\n",
            "agreed lock contention\n",
        )
    finally:
        release.touch()
        scheduler.wait(timeout=5)
    assert scheduler.returncode == 0

    acquired.unlink()
    release.unlink()
    dispatcher = _subprocess_dispatch(hermes_home, wait=False)
    try:
        wait_until(
            lambda: acquired.exists(), what="synthetic dispatcher lock acquisition"
        )
        scheduler_busy = subprocess.run(
            [launcher, "scheduler"],
            env=launcher_environment,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert scheduler_busy.returncode == 0
        assert scheduler_busy.stdout == "launcher busy\n"
    finally:
        release.touch()
    dispatcher_stdout, dispatcher_stderr = dispatcher.communicate(timeout=10)
    executed = json.loads(dispatcher_stdout)
    assert dispatcher.returncode == 0, dispatcher_stderr
    assert (executed["outcome"], executed["executed"], executed["success"]) == (
        "executed",
        True,
        True,
    )
    assert executed["returncode"] == 0

    _write_route_config(hermes_home, launcher, fixed_args=("fail",))
    failed_process = _subprocess_dispatch(hermes_home)
    failed = json.loads(failed_process.stdout)
    assert failed_process.returncode == 0, failed_process.stderr
    assert (failed["outcome"], failed["executed"], failed["success"]) == (
        "failed",
        True,
        False,
    )
    assert (failed["returncode"], failed["stdout"], failed["stderr"]) == (
        23,
        "ordinary failure\n",
        "not lock contention\n",
    )
