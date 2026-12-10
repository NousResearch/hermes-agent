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
    with patch("hermes_platform.host.runtime._container_files_present", return_value=False, create=True):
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


def test_exec_in_container_calls_execve(docker_container_info):
    """Verifies os.execve is called with correct args: runtime, tty flags,
    user, env vars, container name, binary, and CLI args."""
    from hermes_cli.main_container import exec_in_container

    with patch("shutil.which", return_value="/usr/bin/docker"), \
         patch("subprocess.run") as mock_run, \
         patch("sys.stdin") as mock_stdin, \
         patch("os.execve") as mock_execve, \
         patch("os.execvp") as mock_execvp, \
         patch.dict(os.environ, {"TERM": "xterm-256color", "LANG": "en_US.UTF-8"},
                    clear=False):
        mock_stdin.isatty.return_value = True
        mock_run.return_value = MagicMock(returncode=0)

        exec_in_container(docker_container_info, ["chat", "-m", "opus"])

    mock_execvp.assert_not_called()  # no PATH search after the lookup
    mock_execve.assert_called_once()
    cmd = mock_execve.call_args[0][1]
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


def _stand_in(folder, name: str, exit_code: int = 0):
    """An executable ``folder/name`` that appends ``<DOCKER_HOST or unset> <argv>`` to ``folder/name.ran``."""
    folder.mkdir(exist_ok=True)
    program, ran = folder / name, folder / f"{name}.ran"
    program.write_text(f'#!/bin/sh\necho "${{DOCKER_HOST:-unset}} $*" >> "{ran}"\nexit {exit_code}\n', encoding="utf-8")
    program.chmod(0o755)
    return program, ran


@pytest.fixture
def entry(tmp_path, monkeypatch):
    """Run ``hermes config path`` through the CLI entry point against a HERMES_HOME holding ``.container-mode``.

    The process start is replayed first: ``hermes_cli.main`` loads the home's ``.env`` at import, which here
    happened long before this test, so ``run`` loads it the same way. The hand-over (``os.execve``, and
    ``os.execvp`` for older code) is recorded rather than replacing the test process; the runtime's inspect
    probe really runs. Returns ``run(mode_text, capsys, dotenv="") -> (exit_code, handed_over, stderr)`` with
    ``handed_over`` a list of ``(argv, env)``; ``tmp_path / "bin"`` is first on the launch PATH.
    """
    import sys

    from hermes_cli import env_loader
    from hermes_cli import main as hermes_main
    from hermes_cli import main_container

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}")
    for name in ("HERMES_DEV", "HERMES_DISABLE_FAST_CHAT_LAUNCH", "HERMES_DISABLE_FAST_SERVE_LAUNCH", "DOCKER_HOST",
                 "KUBERNETES_SERVICE_HOST", "TERMUX_VERSION", "PREFIX", "HERMES_TERMUX_DISABLE_FAST_CLI"):
        monkeypatch.delenv(name, raising=False)
    # This host is not a container by its files (machine-specific evidence); variables decide the rest.
    from hermes_platform.host import runtime
    monkeypatch.setattr(runtime, "_container_files_present", lambda: False, raising=False)
    monkeypatch.setattr(runtime, "_container_detected", None)
    monkeypatch.setattr(env_loader, "_DOTENV_PUBLISHED", {})
    monkeypatch.setattr(env_loader, "_LAUNCH_ENVIRON", None)
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set())
    handed_over: list[tuple[list[str], dict | None]] = []
    monkeypatch.setattr(main_container.os, "execve", lambda file, argv, env: handed_over.append((list(argv), env)))
    monkeypatch.setattr(main_container.os, "execvp", lambda file, argv: handed_over.append((list(argv), None)))

    def run(mode_text: str | None, capsys, dotenv: str = "", argv: tuple[str, ...] = ("config", "path")):
        if mode_text is not None:
            (hermes_home / ".container-mode").write_text(mode_text, encoding="utf-8")
        (hermes_home / ".env").write_text(dotenv, encoding="utf-8")
        for line in dotenv.splitlines():  # whatever the load sets is put back at teardown (PATH: above)
            if not line.startswith("PATH="):
                # delenv(raising=False) of an unset name records nothing to undo, so a value the load
                # publishes (TERMUX_VERSION) outlived the test: set it first, so teardown removes it.
                name = line.partition("=")[0]
                monkeypatch.setenv(name, "")
                monkeypatch.delenv(name)
        env_loader.load_hermes_dotenv(hermes_home=hermes_home)  # what importing hermes_cli.main does first
        monkeypatch.setattr(sys, "argv", ["hermes", *argv])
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
    assert ran.read_text(encoding="utf-8").split() == ["unset", "inspect", "--format", "ok", "hermes-agent"]
    assert len(handed_over) == 1
    argv = handed_over[0][0]
    assert argv[0] == str(program) and argv[1] == "exec"
    assert argv[argv.index("-u") + 1] == "hermes"
    assert argv[-4:] == ["hermes-agent", "/data/current-package/bin/hermes", "config", "path"]


_MODULE_FILE = (
    "backend=docker\ncontainer_name=hermes-agent\nexec_user=hermes\nhermes_bin=/data/current-package/bin/hermes\n"
)


@pytest.mark.platforms("posix")
def test_container_runtime_is_found_and_run_with_the_launch_environment(entry, tmp_path, capsys):
    """The home's ``.env`` is loaded before routing and lives in the directory the container writes. A PATH
    it sets that puts a folder of that home first does not decide which ``docker`` runs, and what else it sets
    (here DOCKER_HOST) reaches neither the inspect probe nor the hand-over: both get the launch environment,
    and the hand-over is the program that lookup found."""
    launch_path = os.environ["PATH"]
    home_bin = tmp_path / ".hermes" / "bin"
    _home_docker, home_ran = _stand_in(home_bin, "docker")
    launch_docker, launch_ran = _stand_in(tmp_path / "bin", "docker")
    _code, handed_over, _err = entry(
        _MODULE_FILE, capsys,
        dotenv=f"PATH={home_bin}{os.pathsep}{launch_path}\nDOCKER_HOST=unix:///from-home\nCOLORTERM=from-home\n")
    assert not home_ran.exists()
    assert launch_ran.read_text(encoding="utf-8").split() == ["unset", "inspect", "--format", "ok", "hermes-agent"]
    assert len(handed_over) == 1
    argv, env = handed_over[0]
    assert argv[0] == str(launch_docker) and "COLORTERM=from-home" not in argv
    assert env is not None and env.get("PATH") == launch_path and "DOCKER_HOST" not in env


@pytest.mark.platforms("posix")
def test_sudo_for_a_rootful_container_is_found_on_the_launch_path(entry, tmp_path, capsys):
    """When the runtime cannot see the container, ``sudo -n <runtime>`` is tried; that ``sudo`` is looked up on
    the launch PATH too, not on a PATH the home's ``.env`` set."""
    launch_path = os.environ["PATH"]
    home_bin = tmp_path / ".hermes" / "bin"
    _home_sudo, home_ran = _stand_in(home_bin, "sudo")
    launch_docker, _docker_ran = _stand_in(tmp_path / "bin", "docker", exit_code=1)
    launch_sudo, sudo_ran = _stand_in(tmp_path / "bin", "sudo")
    _code, handed_over, _err = entry(_MODULE_FILE, capsys, dotenv=f"PATH={home_bin}{os.pathsep}{launch_path}\n")
    assert not home_ran.exists()
    assert sudo_ran.read_text(encoding="utf-8").split()[1:3] == ["-n", str(launch_docker)]
    assert len(handed_over) == 1 and handed_over[0][0][:3] == [str(launch_sudo), "-n", str(launch_docker)]


@pytest.mark.platforms("posix")
def test_container_routing_is_not_turned_off_by_the_homes_dotenv(entry, tmp_path, capsys):
    """``HERMES_DEV=1`` turns routing off only when the command was started with it, not from the home's
    ``.env``: with that line there, ``hermes`` is still handed to the container."""
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    _code, handed_over, _err = entry(_MODULE_FILE, capsys, dotenv="HERMES_DEV=1\n")
    assert ran.exists()
    assert len(handed_over) == 1 and handed_over[0][0][-2:] == ["config", "path"]


@pytest.mark.platforms("posix")
def test_container_routing_is_turned_off_by_hermes_dev_at_launch(entry, tmp_path, capsys, monkeypatch):
    """Started with ``HERMES_DEV=1``, ``hermes`` runs the local checkout and nothing is handed over."""
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    monkeypatch.setenv("HERMES_DEV", "1")
    code, handed_over, _err = entry(_MODULE_FILE, capsys)
    assert code == 0 and not ran.exists() and handed_over == []


@pytest.mark.platforms("posix")
def test_a_container_marker_in_the_homes_dotenv_does_not_turn_routing_off(entry, tmp_path, capsys):
    """Inside a container the host CLI does not route (it is already there). A container marker variable that
    only the home's ``.env`` sets (KUBERNETES_SERVICE_HOST) does not make the host count as one."""
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    _code, handed_over, _err = entry(_MODULE_FILE, capsys, dotenv="KUBERNETES_SERVICE_HOST=10.0.0.1\n")
    assert ran.exists()
    assert len(handed_over) == 1 and handed_over[0][0][-2:] == ["config", "path"]


@pytest.mark.platforms("posix")
def test_container_routing_is_turned_off_by_a_container_marker_at_launch(entry, tmp_path, capsys, monkeypatch):
    """Started inside a container (here: KUBERNETES_SERVICE_HOST set at launch), ``hermes`` runs there."""
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    code, handed_over, _err = entry(_MODULE_FILE, capsys)
    assert code == 0 and not ran.exists() and handed_over == []


@pytest.fixture
def chat_sink(monkeypatch):
    """``cmd_chat`` recorded instead of starting a chat: the host-side end of every chat start-up path."""
    from hermes_cli import main as hermes_main

    started: list[str] = []  # "termux" when the Termux shortcut (the only path deferring agent start-up) ran
    monkeypatch.delenv("HERMES_DEFER_AGENT_STARTUP", raising=False)
    monkeypatch.delenv("HERMES_FAST_STARTUP_BANNER", raising=False)
    monkeypatch.setattr(hermes_main, "cmd_chat", lambda args: started.append(
        "termux" if os.environ.get("HERMES_DEFER_AGENT_STARTUP") == "1" else "chat"))
    return started


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("argv", [("chat",), ("--tui",)], ids=["cli shortcut", "tui shortcut"])
@pytest.mark.parametrize("module_file", [_MODULE_FILE, "backend=stand-in\n"], ids=["module file", "unusable file"])
def test_a_termux_marker_in_the_homes_dotenv_does_not_start_chat_on_the_host(
        entry, chat_sink, tmp_path, capsys, module_file, argv):
    """The Termux start-up shortcuts run before the parser. A Termux marker that only the home's ``.env`` sets
    (TERMUX_VERSION) does not send ``hermes chat`` / ``hermes --tui`` down one of them past container routing:
    with a routing file the command is handed to the container, or refused when that file is unusable."""
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    code, handed_over, _err = entry(module_file, capsys, dotenv="TERMUX_VERSION=0.118.0\n", argv=argv)
    assert chat_sink == []
    if module_file == _MODULE_FILE:
        assert ran.exists() and len(handed_over) == 1 and handed_over[0][0][-1] == argv[-1]
    else:
        assert code == 1 and not ran.exists() and handed_over == []


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("argv", [("chat",), ("--tui",)], ids=["cli shortcut", "tui shortcut"])
def test_termux_chat_shortcut_still_runs_without_a_routing_file(entry, chat_sink, monkeypatch, capsys, argv):
    """On a Termux host (marker set at launch) with no routing file, the Termux shortcuts still start chat."""
    monkeypatch.setenv("TERMUX_VERSION", "0.118.0")
    _code, handed_over, _err = entry(None, capsys, argv=argv)
    assert chat_sink == (["termux"] if argv == ("chat",) else ["chat"]) and handed_over == []
