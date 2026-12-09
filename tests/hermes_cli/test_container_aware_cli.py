"""Tests for container-aware CLI routing (NixOS container mode).

When container.enable = true in the NixOS module, the activation script
writes a .container-mode metadata file. The host CLI detects this and
execs into the container instead of running locally.
"""
import os
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.config import (
    get_container_exec_info,
)


# =============================================================================
# get_container_exec_info
# =============================================================================


@pytest.fixture
def container_env(tmp_path, monkeypatch):
    """Set up a fake HERMES_HOME with .container-mode file."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_DEV", raising=False)

    container_mode = hermes_home / ".container-mode"
    container_mode.write_text(
        "# Written by NixOS activation script. Do not edit manually.\n"
        "backend=podman\n"
        "container_name=hermes-agent\n"
        "exec_user=hermes\n"
        "hermes_bin=/data/current-package/bin/hermes\n"
    )
    return hermes_home


def test_get_container_exec_info_returns_metadata(container_env):
    """Reads .container-mode and returns all fields including exec_user."""
    with patch("hermes_constants.is_container", return_value=False):
        info = get_container_exec_info()

    assert info is not None
    assert info["backend"] == "podman"
    assert info["container_name"] == "hermes-agent"
    assert info["exec_user"] == "hermes"
    assert info["hermes_bin"] == "/data/current-package/bin/hermes"


# =============================================================================
# exec_in_container (hermes_cli/main_container.py)
# =============================================================================


@pytest.fixture
def docker_container_info():
    return {
        "backend": "docker",
        "container_name": "hermes-agent",
        "exec_user": "hermes",
        "hermes_bin": "/data/current-package/bin/hermes",
    }


def test_exec_in_container_calls_execvp(docker_container_info):
    """Verifies os.execvp is called with correct args: runtime, tty flags,
    user, env vars, container name, binary, and CLI args."""
    from hermes_cli.main_container import exec_in_container

    with patch("shutil.which", return_value="/usr/bin/docker"), \
         patch("subprocess.run") as mock_run, \
         patch("sys.stdin") as mock_stdin, \
         patch("os.execvp") as mock_execvp, \
         patch.dict(os.environ, {"TERM": "xterm-256color", "LANG": "en_US.UTF-8"},
                    clear=False):
        mock_stdin.isatty.return_value = True
        mock_run.return_value = MagicMock(returncode=0)

        exec_in_container(docker_container_info, ["chat", "-m", "opus"])

    mock_execvp.assert_called_once()
    cmd = mock_execvp.call_args[0][1]
    assert cmd[0] == "/usr/bin/docker"
    assert cmd[1] == "exec"
    assert "-it" in cmd
    idx_u = cmd.index("-u")
    assert cmd[idx_u + 1] == "hermes"
    e_indices = [i for i, v in enumerate(cmd) if v == "-e"]
    e_values = [cmd[i + 1] for i in e_indices]
    assert "TERM=xterm-256color" in e_values
    assert "LANG=en_US.UTF-8" in e_values
    assert "hermes-agent" in cmd
    assert "/data/current-package/bin/hermes" in cmd
    assert "chat" in cmd


# =============================================================================
# The `hermes` entry point with a .container-mode file
# =============================================================================


def _stand_in(folder, name: str):
    """An executable ``folder/name`` that appends its argv to ``folder/name.ran`` and exits 0."""
    folder.mkdir(exist_ok=True)
    program, ran = folder / name, folder / f"{name}.ran"
    program.write_text(f'#!/bin/sh\necho "$*" >> "{ran}"\n', encoding="utf-8")
    program.chmod(0o755)
    return program, ran


@pytest.fixture
def entry(tmp_path, monkeypatch):
    """Run ``hermes config path`` through the CLI entry point against a HERMES_HOME holding ``.container-mode``.

    ``os.execvp`` is recorded rather than replacing the test process; the runtime's inspect probe really runs.
    Returns ``run(mode_text) -> (exit_code, handed_over_argvs, stderr)``; ``tmp_path / "bin"`` is first on PATH.
    """
    import sys

    from hermes_cli import main as hermes_main
    from hermes_cli import main_container

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
    for name in ("HERMES_DEV", "HERMES_DISABLE_FAST_CHAT_LAUNCH", "HERMES_DISABLE_FAST_SERVE_LAUNCH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("hermes_constants.is_container", lambda: False)
    handed_over: list[list[str]] = []
    monkeypatch.setattr(main_container.os, "execvp", lambda file, argv: handed_over.append(list(argv)))

    def run(mode_text: str, capsys):
        (hermes_home / ".container-mode").write_text(mode_text, encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["hermes", "config", "path"])
        try:
            hermes_main.main()
            code = 0
        except SystemExit as exit_:
            code = 0 if exit_.code is None else exit_.code
        return code, handed_over, capsys.readouterr().err

    return run


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("backend", ["path", "bare name"])
def test_container_mode_backend_that_is_not_a_runtime_is_not_run(entry, tmp_path, capsys, backend):
    """``backend=`` naming any program other than docker/podman (by path, or a bare name found on PATH) is
    not started by the host CLI, neither for the inspect probe nor for the hand-over; the command stops with
    an error naming the file instead."""
    program, ran = _stand_in(tmp_path / "bin", "stand-in")
    value = str(program) if backend == "path" else "stand-in"
    code, handed_over, err = entry(f"backend={value}\ncontainer_name=hermes-agent\n", capsys)
    assert not ran.exists()
    assert handed_over == []
    assert code == 1 and ".container-mode" in err and "backend=" in err


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("container_name", "--env-file=/etc/hostname"),
        ("exec_user", "--privileged"),
        ("hermes_bin", "--privileged"),
    ],
)
def test_container_mode_values_that_read_as_runtime_options_are_not_passed(entry, tmp_path, capsys, field, value):
    """The other ``.container-mode`` values land in the runtime's argv. A value without the shape the NixOS
    module writes (a name, a user, an absolute path), here one starting with ``-`` that the runtime could take
    as an option of its own, is not handed over: the runtime is not run and the command stops with an error."""
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    fields = {"backend": "docker", "container_name": "hermes-agent", "exec_user": "hermes",
              "hermes_bin": "/data/current-package/bin/hermes", field: value}
    code, handed_over, err = entry("".join(f"{k}={v}\n" for k, v in fields.items()), capsys)
    assert not ran.exists()
    assert handed_over == []
    assert code == 1 and f"{field}=" in err


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("runtime", ["docker", "podman"])
def test_container_mode_file_from_the_nixos_module_routes_into_the_container(entry, tmp_path, capsys, runtime):
    """The file as the NixOS module writes it still hands ``hermes <args>`` to the runtime found on PATH."""
    program, ran = _stand_in(tmp_path / "bin", runtime)
    _code, handed_over, _err = entry(
        "# Written by the NixOS activation script. Do not edit manually.\n"
        f"backend={runtime}\ncontainer_name=hermes-agent\nexec_user=hermes\n"
        "hermes_bin=/data/current-package/bin/hermes\n",
        capsys,
    )
    assert ran.read_text(encoding="utf-8").split() == ["inspect", "--format", "ok", "hermes-agent"]
    assert len(handed_over) == 1
    argv = handed_over[0]
    assert argv[0] == str(program) and argv[1] == "exec"
    assert argv[argv.index("-u") + 1] == "hermes"
    assert argv[-4:] == ["hermes-agent", "/data/current-package/bin/hermes", "config", "path"]
