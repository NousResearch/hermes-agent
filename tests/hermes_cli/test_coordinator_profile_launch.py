"""Real classic-CLI launches honor the coordinator profile's config-owned tool boundary."""

import json
import hashlib
import os
import subprocess
import sys
from types import SimpleNamespace
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[2]


def _launch(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({"HERMES_HOME": str(home), "HERMES_DISABLE_LAZY_INSTALLS": "1"})
    return subprocess.run(
        [sys.executable, str(_ROOT / "cli.py"), "--list-tools", *args],
        cwd=_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def _launch_profile_action(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({"HERMES_HOME": str(home), "HERMES_DISABLE_LAZY_INSTALLS": "1"})
    return subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "profile", *args],
        cwd=_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def _launch_modern(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({"HERMES_HOME": str(home), "HERMES_DISABLE_LAZY_INSTALLS": "1"})
    return subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "--oneshot", "test", *args],
        cwd=_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def _launch_legacy(home: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({"HERMES_HOME": str(home), "HERMES_DISABLE_LAZY_INSTALLS": "1"})
    return subprocess.run(
        [
            sys.executable,
            str(_ROOT / "run_agent.py"),
            "--query",
            "test",
            "--max-turns",
            "0",
            "--api-key",
            "test-key",
            "--base-url",
            "http://127.0.0.1:9/v1",
            *args,
        ],
        cwd=_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )


def _launch_direct_agent(home: Path, toolsets: list[str]) -> subprocess.CompletedProcess[str]:
    script = f"""
from run_agent import AIAgent
agent = AIAgent(api_key='test-key', base_url='http://127.0.0.1:9/v1', provider='custom',
                enabled_toolsets={toolsets!r}, quiet_mode=True, skip_memory=True)
print(','.join(sorted(agent.valid_tool_names)))
"""
    env = os.environ.copy()
    env.update({"HERMES_HOME": str(home), "HERMES_DISABLE_LAZY_INSTALLS": "1"})
    return subprocess.run(
        [sys.executable, "-c", script], cwd=_ROOT, env=env, text=True,
        capture_output=True, timeout=30, check=False,
    )


def _write_config(home: Path, toolsets: list[str]) -> None:
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(
        json.dumps(
            {
                "platform_toolsets": {"cli": toolsets},
                "mcp_servers": {
                    "generic_shell": {"command": "/bin/false", "lazy": True}
                },
            }
        ),
        encoding="utf-8",
    )


def _mark_dispatch_profile(home: Path) -> None:
    from hermes_constants import enable_coordinator_dispatch_profile

    assert enable_coordinator_dispatch_profile(home) is True


def test_real_profile_entrypoint_accepts_enable_coordinator_dispatch(tmp_path):
    root = tmp_path / "hermes"
    home = root / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])

    result = _launch_profile_action(root, "enable-coordinator-dispatch", "orchestrator")

    assert result.returncode == 0, result.stderr
    assert "Coordinator dispatch identity enabled: orchestrator" in result.stdout
    assert (home / ".hermes-coordinator-dispatch").exists()


def test_real_profile_entrypoint_marker_is_owner_only_idempotent_and_refuses_invalid(tmp_path):
    root = tmp_path / "hermes"
    home = root / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])

    created = _launch_profile_action(root, "enable-coordinator-dispatch", "orchestrator")
    marker = home / ".hermes-coordinator-dispatch"
    repeated = _launch_profile_action(root, "enable-coordinator-dispatch", "orchestrator")

    assert created.returncode == 0, created.stderr
    assert marker.stat().st_mode & 0o777 == 0o600
    assert repeated.returncode == 0, repeated.stderr
    assert "already enabled: orchestrator" in repeated.stdout

    marker.write_text("damaged\n", encoding="utf-8")
    marker.chmod(0o600)
    invalid = _launch_profile_action(root, "enable-coordinator-dispatch", "orchestrator")

    assert invalid.returncode != 0
    assert "refusing to overwrite invalid .hermes-coordinator-dispatch" in invalid.stdout


def test_real_profile_rollback_removes_only_marker_and_refuses_active_without_force(tmp_path):
    root = tmp_path / "hermes"
    home = root / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])
    _mark_dispatch_profile(home)
    (home / "state.db").write_bytes(b"state-stays")
    (home / "auth.json").write_bytes(b'{"auth_mode":"chatgpt","refresh":"preserve"}')
    before = {
        name: hashlib.sha256((home / name).read_bytes()).hexdigest()
        for name in ("config.yaml", "state.db", "auth.json")
    }
    refused = _launch_profile_action(home, "disable-coordinator-dispatch", "orchestrator")
    removed = _launch_profile_action(
        home, "disable-coordinator-dispatch", "orchestrator", "--force-active"
    )

    assert refused.returncode != 0
    assert "without --force-active" in refused.stdout
    assert removed.returncode == 0, removed.stderr
    assert "state, and OAuth credentials preserved" in removed.stdout
    assert not (home / ".hermes-coordinator-dispatch").exists()
    assert before == {
        name: hashlib.sha256((home / name).read_bytes()).hexdigest()
        for name in before
    }


def test_console_profile_parser_accepts_enable_coordinator_dispatch(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    home = root / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])
    monkeypatch.setenv("HERMES_HOME", str(root))

    from hermes_cli.console_engine import HermesConsoleEngine
    from hermes_cli.profile_cmd import cmd_profile

    # The console dynamically imports only the command handler from main.  Supplying that
    # narrow module surface exercises its real parser/allowlist without booting the CLI launcher.
    monkeypatch.setitem(sys.modules, "hermes_cli.main", SimpleNamespace(cmd_profile=cmd_profile))

    result = HermesConsoleEngine().execute(
        "profile enable-coordinator-dispatch orchestrator", confirmed=True
    )

    assert result.status == "ok", result.output
    assert "Coordinator dispatch identity enabled: orchestrator" in result.output
    assert (home / ".hermes-coordinator-dispatch").exists()

    rollback = HermesConsoleEngine().execute(
        "profile disable-coordinator-dispatch orchestrator", confirmed=True
    )

    assert rollback.status == "ok", rollback.output
    assert "Coordinator dispatch identity disabled: orchestrator" in rollback.output
    assert not (home / ".hermes-coordinator-dispatch").exists()


def test_real_cli_coordinator_profile_excludes_shell_mcp_and_execution_bypasses(
    tmp_path,
):
    home = tmp_path / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])
    _mark_dispatch_profile(home)

    default = _launch(home)
    bypass = _launch_direct_agent(
        home, ["terminal", "code_execution", "cronjob", "file", "generic_shell"]
    )

    assert default.returncode == 0
    assert bypass.returncode == 0, bypass.stderr
    assert "* coordinator_dispatch" in default.stdout
    tool_names = set(bypass.stdout.splitlines()[-1].split(","))
    assert tool_names == {"coordinator_dispatch"}


def test_real_cli_normal_profile_retains_terminal_compatibility(tmp_path):
    home = tmp_path / "profiles" / "normal"
    _write_config(home, ["terminal"])

    result = _launch(home, "--toolsets", "terminal")

    assert result.returncode == 0
    assert "* terminal" in result.stdout


def test_legacy_launcher_cannot_override_coordinator_isolation(tmp_path):
    home = tmp_path / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])
    _mark_dispatch_profile(home)

    result = _launch_legacy(
        home, "--enabled-toolsets", "terminal,code_execution,cronjob,file,generic_shell"
    )

    assert result.returncode == 0, result.stderr
    loaded_line = next(
        line for line in result.stdout.splitlines() if "Loaded " in line and " tools:" in line
    )
    assert "coordinator_dispatch" in loaded_line
    assert not {
        "terminal",
        "execute_code",
        "cronjob_manage",
        "read_file",
        "write_file",
        "generic_shell",
    } & set(loaded_line.rsplit(":", 1)[-1].replace(",", " ").split())


def test_direct_agent_keeps_normal_profile_tool_selection(tmp_path):
    home = tmp_path / "profiles" / "normal"
    _write_config(home, ["terminal"])
    result = _launch_direct_agent(home, ["terminal"])

    assert result.returncode == 0, result.stderr
    assert "terminal" in result.stdout.splitlines()[-1].split(",")


def _write_corrupt_config(home: Path) -> None:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("platform_toolsets: [unterminated\n", encoding="utf-8")


def _assert_failed_without_tool_surface(
    result: subprocess.CompletedProcess[str], *, reason: str = "formatting error"
) -> None:
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert reason in output
    assert "coordinator_dispatch" not in output
    assert "terminal" not in output
    assert "generic_shell" not in output


def test_modern_launcher_rejects_corrupt_coordinator_config_before_discovery(tmp_path):
    home = tmp_path / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])
    _mark_dispatch_profile(home)
    _write_corrupt_config(home)

    _assert_failed_without_tool_surface(_launch_modern(home))


def test_legacy_launcher_rejects_corrupt_coordinator_config_before_discovery(tmp_path):
    home = tmp_path / "profiles" / "orchestrator"
    _write_config(home, ["coordinator_dispatch"])
    _mark_dispatch_profile(home)
    _write_corrupt_config(home)

    _assert_failed_without_tool_surface(_launch_legacy(home))


def test_orchestrator_name_without_explicit_marker_is_not_special(tmp_path):
    home = tmp_path / "profiles" / "orchestrator"
    _write_config(home, ["terminal"])

    result = _launch(home, "--toolsets", "terminal")

    assert result.returncode == 0, result.stderr
    assert "* terminal" in result.stdout


def test_marked_orchestrator_with_legacy_cli_config_is_still_dispatch_only(tmp_path):
    home = tmp_path / "profiles" / "orchestrator"
    _write_config(home, ["terminal"])
    _mark_dispatch_profile(home)

    result = _launch_direct_agent(
        home, ["terminal", "code_execution", "cronjob", "file", "generic_shell"]
    )

    assert result.returncode == 0, result.stderr
    assert set(result.stdout.splitlines()[-1].split(",")) == {"coordinator_dispatch"}


def test_corrupt_dispatch_marker_refuses_before_tool_discovery(tmp_path):
    home = tmp_path / "profiles" / "orchestrator"
    _write_config(home, ["terminal"])
    marker = home / ".hermes-coordinator-dispatch"
    marker.write_text("not a valid identity\n", encoding="utf-8")
    marker.chmod(0o600)

    _assert_failed_without_tool_surface(
        _launch_modern(home), reason="invalid coordinator dispatch identity"
    )
