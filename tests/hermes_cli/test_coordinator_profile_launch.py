"""Real classic-CLI launches honor the coordinator profile's config-owned tool boundary."""

import json
import os
import subprocess
import sys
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


def test_real_cli_coordinator_profile_excludes_shell_mcp_and_execution_bypasses(
    tmp_path,
):
    home = tmp_path / "profiles" / "coordinator"
    _write_config(home, ["coordinator_dispatch"])

    default = _launch(home)
    bypass = _launch(
        home, "--toolsets", "terminal,code_execution,cronjob,generic_shell"
    )

    assert default.returncode == bypass.returncode == 0
    assert "* coordinator_dispatch" in default.stdout
    for output in (default.stdout, bypass.stdout):
        assert "* generic_shell" not in output
        assert "execute_code" not in output
        assert "cronjob_manage" not in output
        assert "* terminal" not in output


def test_real_cli_normal_profile_retains_terminal_compatibility(tmp_path):
    home = tmp_path / "profiles" / "normal"
    _write_config(home, ["terminal"])

    result = _launch(home, "--toolsets", "terminal")

    assert result.returncode == 0
    assert "* terminal" in result.stdout


def test_legacy_launcher_cannot_override_coordinator_isolation(tmp_path):
    home = tmp_path / "profiles" / "coordinator"
    _write_config(home, ["coordinator_dispatch"])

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
    script = """
from run_agent import AIAgent
agent = AIAgent(api_key='test-key', base_url='http://127.0.0.1:9/v1', provider='custom',
                enabled_toolsets=['terminal'], quiet_mode=True, skip_memory=True)
print(','.join(sorted(agent.valid_tool_names)))
"""
    env = os.environ.copy()
    env.update({"HERMES_HOME": str(home), "HERMES_DISABLE_LAZY_INSTALLS": "1"})
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=_ROOT, env=env, text=True,
        capture_output=True, timeout=30, check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "terminal" in result.stdout.splitlines()[-1].split(",")


def _write_corrupt_config(home: Path) -> None:
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("platform_toolsets: [unterminated\n", encoding="utf-8")


def _assert_failed_without_tool_surface(result: subprocess.CompletedProcess[str]) -> None:
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "formatting error" in output
    assert "coordinator_dispatch" not in output
    assert "terminal" not in output
    assert "generic_shell" not in output


def test_modern_launcher_rejects_corrupt_coordinator_config_before_discovery(tmp_path):
    home = tmp_path / "profiles" / "coordinator"
    _write_corrupt_config(home)

    _assert_failed_without_tool_surface(_launch_modern(home))


def test_legacy_launcher_rejects_corrupt_coordinator_config_before_discovery(tmp_path):
    home = tmp_path / "profiles" / "coordinator"
    _write_corrupt_config(home)

    _assert_failed_without_tool_surface(_launch_legacy(home))
