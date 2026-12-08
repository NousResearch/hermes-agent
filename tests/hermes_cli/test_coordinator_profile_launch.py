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


def _write_config(home: Path, toolsets: list[str]) -> None:
    home.mkdir()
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
    home = tmp_path / "coordinator"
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
    home = tmp_path / "normal"
    _write_config(home, ["terminal"])

    result = _launch(home, "--toolsets", "terminal")

    assert result.returncode == 0
    assert "* terminal" in result.stdout
