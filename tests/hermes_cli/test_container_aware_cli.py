"""Tests for container-aware CLI routing (NixOS container mode).

When container.enable = true in the NixOS module, the activation script
writes a .container-mode metadata file. The host CLI detects this and
execs into the container instead of running locally.
"""
import os
from pathlib import Path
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
    from hermes_cli import _startup_fast
    monkeypatch.setattr(_startup_fast, "ROOT_CONTAINER_MODE", str(tmp_path / "no-root-copy"), raising=False)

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


def test_a_home_spelled_through_a_file_has_no_container_mode(tmp_path, monkeypatch):
    """HERMES_HOME as <root>/profiles/f/../w with f a regular file: no ``.container-mode`` can be there, so the
    command is not routed and reaches the CLI's own error for that home, instead of a NotADirectoryError
    traceback at entry for every command."""
    from hermes_cli import _startup_fast, main_container

    profiles = tmp_path / "profiles"
    (profiles / "w").mkdir(parents=True)
    (profiles / "f").write_text("x", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", os.path.join(str(profiles), "f", "..", "w"))
    monkeypatch.delenv("HERMES_DEV", raising=False)
    monkeypatch.setattr(_startup_fast, "ROOT_CONTAINER_MODE", str(tmp_path / "no-root-copy"), raising=False)
    with patch("hermes_platform.host.runtime._container_files_present", return_value=False, create=True):
        assert get_container_exec_info() is None
        assert main_container.container_exec_info() is None


def test_a_container_mode_that_cannot_be_read_still_raises(container_env):
    """Only a missing file means "not routed": a ``.container-mode`` that is there but cannot be read is not."""
    (container_env / ".container-mode").unlink()
    (container_env / ".container-mode").mkdir()
    with patch("hermes_platform.host.runtime._container_files_present", return_value=False, create=True):
        with pytest.raises(OSError) as raised:
            get_container_exec_info()
    assert not isinstance(raised.value, (FileNotFoundError, NotADirectoryError))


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
    # The NixOS module's root copy (/etc/hermes/container-mode) is the host's own file: none here unless a test
    # writes one at this path.
    from hermes_cli import _startup_fast
    monkeypatch.setattr(_startup_fast, "ROOT_CONTAINER_MODE", str(tmp_path / "etc" / "hermes" / "container-mode"),
                        raising=False)
    handed_over: list[tuple[list[str], dict | None]] = []
    monkeypatch.setattr(main_container.os, "execve", lambda file, argv, env: handed_over.append((list(argv), env)))
    monkeypatch.setattr(main_container.os, "execvp", lambda file, argv: handed_over.append((list(argv), None)))

    def run(mode_text: str | None, capsys, dotenv: str = "", argv: tuple[str, ...] = ("config", "path"),
            *, apply_profile: bool = False):
        if mode_text is not None:
            (hermes_home / ".container-mode").write_text(mode_text, encoding="utf-8")
        (hermes_home / ".env").write_text(dotenv, encoding="utf-8")
        for line in dotenv.splitlines():  # whatever the load sets is put back at teardown (PATH: above)
            name = line.partition("=")[0]
            if name != "PATH":
                # Register restoration even if the key was unset, without changing the launch
                # value of a set key (e.g. HOME) before the loader snapshots it.
                current = os.environ.get(name)
                monkeypatch.setenv(name, "" if current is None else current)
                if current is None:
                    monkeypatch.delenv(name)
        monkeypatch.setattr(sys, "argv", ["hermes", *argv])
        dotenv_home = hermes_home
        if apply_profile:
            monkeypatch.setattr(hermes_main, "_explicit_cli_profile", None)
            monkeypatch.setenv("HERMES_HOME", os.environ["HERMES_HOME"])
            hermes_main._apply_profile_override()
            dotenv_home = Path(os.environ["HERMES_HOME"])
        env_loader.load_hermes_dotenv(hermes_home=dotenv_home)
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


# =============================================================================
# The NixOS module's root-owned copy of the routing file
# =============================================================================


def _as_owned_by(monkeypatch, target: Path, uid: int) -> None:
    """Set the owner reported by ``fstat`` for *target*, regardless of the account running the test."""
    real_fstat = os.fstat
    target_stat = target.lstat()
    identity = (target_stat.st_dev, target_stat.st_ino)

    def fstat(fd):
        st = real_fstat(fd)
        if (st.st_dev, st.st_ino) != identity:
            return st
        return os.stat_result((*st[:4], uid, *st[5:]))

    monkeypatch.setattr(os, "fstat", fstat)


_UNSET = object()


def _root_copy(tmp_path, monkeypatch, *, module_home=_UNSET, owned_by_root: bool = True, mode: int = 0o644,
               link: bool = False):
    """Write the root copy at the path the entry fixture points the CLI at (*link*: a symlink to it there).
    It names *module_home* (default: the entry fixture's home; None: no ``hermes_home=`` line)."""
    from hermes_cli import _startup_fast

    home = tmp_path / ".hermes" if module_home is _UNSET else module_home
    path = Path(_startup_fast.ROOT_CONTAINER_MODE)
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_name("container-mode.real") if link else path
    target.write_text(_MODULE_FILE + ("" if home is None else f"hermes_home={home}\n"), encoding="utf-8")
    target.chmod(mode)
    if link:
        path.symlink_to(target)
    _as_owned_by(monkeypatch, target, 0 if owned_by_root else 1000)
    return path


def _routed_to_the_module_container(handed_over, launch_docker):
    assert len(handed_over) == 1
    argv = handed_over[0][0]
    assert argv[0] == str(launch_docker) and argv[argv.index("-u") + 1] == "hermes"
    assert argv[-4:] == ["hermes-agent", "/data/current-package/bin/hermes", "config", "path"]


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("home_copy", [None, "backend=stand-in\ncontainer_name=another-container\n",
                                       "backend=docker\ncontainer_name=another-container\nexec_user=root\n"],
                         ids=["home copy removed", "home copy naming another program", "home copy retargeted"])
def test_in_the_module_home_the_home_copy_does_not_decide_routing(entry, tmp_path, monkeypatch, capsys, home_copy):
    """With the module's root-owned copy naming this home, ``hermes`` is handed to the module's container
    whether the home's ``.container-mode`` is gone or says something else: the home copy is not read."""
    _root_copy(tmp_path, monkeypatch)
    _stand_in(tmp_path / "bin", "stand-in")
    launch_docker, ran = _stand_in(tmp_path / "bin", "docker")
    _code, handed_over, _err = entry(home_copy, capsys)
    assert not (tmp_path / "bin" / "stand-in.ran").exists()
    assert ran.read_text(encoding="utf-8").split() == ["unset", "inspect", "--format", "ok", "hermes-agent"]
    _routed_to_the_module_container(handed_over, launch_docker)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("home", ["a profile in it", "a profile left as a link elsewhere", "a link to it",
                                  "a path through a linked folder"])
def test_the_module_home_includes_its_profiles_and_links_to_it(entry, tmp_path, monkeypatch, capsys, home):
    """The root copy covers the module's home reached through a link (``container.hostUsers`` makes
    ``~/.hermes`` one) and every ``<home>/profiles/<name>``, also when that name is a link the container
    left pointing elsewhere: these commands are handed to the module's container with no home copy at all."""
    module_home = tmp_path / ".hermes"
    if home == "a link to it":
        command_home = tmp_path / "user-home" / ".hermes"
        command_home.parent.mkdir()
        command_home.symlink_to(module_home)
    elif home == "a path through a linked folder":
        (tmp_path / "alias").symlink_to(tmp_path)
        command_home = tmp_path / "alias" / ".hermes"
    else:
        command_home = module_home / "profiles" / "ops"
        command_home.parent.mkdir(parents=True)
        if home == "a profile left as a link elsewhere":
            (tmp_path / "elsewhere").mkdir()
            command_home.symlink_to(tmp_path / "elsewhere")
        else:
            command_home.mkdir()
    _root_copy(tmp_path, monkeypatch, module_home=module_home)
    launch_docker, _ran = _stand_in(tmp_path / "bin", "docker")
    monkeypatch.setenv("HERMES_HOME", str(command_home))
    _code, handed_over, _err = entry(None, capsys)
    _routed_to_the_module_container(handed_over, launch_docker)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("selection", ["flag", "environment", "explicit default"])
def test_container_handoff_keeps_the_selected_profile(entry, tmp_path, monkeypatch, capsys, selection):
    from hermes_cli import main as hermes_main

    module_home = tmp_path / ".hermes"
    ops = module_home / "profiles" / "ops"
    ops.mkdir(parents=True)
    (ops / "config.yaml").write_text("{}\n", encoding="utf-8")
    (module_home / "active_profile").write_text("ops\n" if selection == "explicit default" else "default\n",
                                                encoding="utf-8")
    _root_copy(tmp_path, monkeypatch)
    _stand_in(tmp_path / "bin", "docker")
    argv = ("config", "path")
    if selection == "flag":
        argv = ("-p", "ops", *argv)
    elif selection == "explicit default":
        argv = ("-p", "default", *argv)
    else:
        monkeypatch.setenv("HERMES_HOME", str(ops))
    _code, handed_over, _err = entry(None, capsys, argv=argv, apply_profile=True)
    assert len(handed_over) == 1
    command, _env = handed_over[0]
    # Replay the child startup with the NixOS module's default env and shared data
    # tree (represented here by module_home), plus the actual exec's overrides.
    monkeypatch.setenv("HERMES_HOME", str(module_home))
    for i, arg in enumerate(command):
        if arg == "-e" and command[i + 1].startswith("HERMES_HOME=/data/.hermes/"):
            monkeypatch.setenv("HERMES_HOME", str(module_home / command[i + 1].split("/data/.hermes/", 1)[1]))
    monkeypatch.setattr("sys.argv", ["hermes", *command[command.index("/data/current-package/bin/hermes") + 1:]])
    hermes_main._apply_profile_override()
    assert Path(os.environ["HERMES_HOME"]) == (module_home if selection == "explicit default" else ops)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("dotenv", ["HOME={other}\n", "HERMES_DATA_DIR_SUFFIX=-x\n"], ids=["HOME", "HERMES_DATA_DIR_SUFFIX"])
def test_the_homes_dotenv_does_not_move_a_linked_home_out_of_the_module_home(entry, tmp_path, monkeypatch, capsys,
                                                                             dotenv):
    """Started without ``HERMES_HOME`` (``container.hostUsers``' ``~/.hermes`` link to the module's home, or
    ``sudo``), the home is the default the launch ``HOME`` names. A ``HOME=`` or ``HERMES_DATA_DIR_SUFFIX=``
    line in that home's ``.env`` re-homes the process once loaded; the command is still handed to the
    module's container rather than run here in the home the ``.env`` names."""
    user_home = tmp_path / "user"
    user_home.mkdir()
    (user_home / ".hermes").symlink_to(tmp_path / ".hermes")
    (tmp_path / "other").mkdir()
    _root_copy(tmp_path, monkeypatch)
    launch_docker, _ran = _stand_in(tmp_path / "bin", "docker")
    monkeypatch.delenv("HERMES_HOME")
    monkeypatch.delenv("HERMES_DATA_DIR_SUFFIX", raising=False)
    monkeypatch.setenv("HOME", str(user_home))
    _code, handed_over, _err = entry(None, capsys, dotenv=dotenv.format(other=tmp_path / "other"))
    _routed_to_the_module_container(handed_over, launch_docker)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("suffix", ["", "-x"], ids=["no suffix", "a launch suffix"])
def test_started_without_home_a_dotenv_home_line_does_not_move_the_account_home_out(entry, tmp_path, monkeypatch,
                                                                                   suffix):
    """Started with no ``HOME`` and no ``HERMES_HOME`` (``env -i``, a unit without ``HOME``), the home is the
    account's ``~/.hermes`` from the password database (plus any launch ``HERMES_DATA_DIR_SUFFIX``). A ``HOME=``
    line in the module home's ``.env`` moves the live default elsewhere; the module's copy still applies."""
    from hermes_cli import main_container

    account = tmp_path / "account"
    account.mkdir()
    (account / f".hermes{suffix}").symlink_to(tmp_path / ".hermes")
    _root_copy(tmp_path, monkeypatch)
    launch_env = {"PATH": os.environ["PATH"], **({"HERMES_DATA_DIR_SUFFIX": suffix} if suffix else {})}
    monkeypatch.setattr(main_container, "environ_before_dotenv_all", lambda: dict(launch_env))
    monkeypatch.setattr(main_container, "_account_home", lambda: account, raising=False)
    monkeypatch.delenv("HERMES_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "other"))  # what the .env line published
    monkeypatch.setenv("HERMES_DATA_DIR_SUFFIX", suffix)
    info = main_container.read_root_copy()
    assert info is not None and info["container_name"] == "hermes-agent"


@pytest.mark.platforms("posix")
def test_started_without_home_a_launch_dollar_home_is_judged_as_spelled(entry, tmp_path, monkeypatch):
    """Started without ``HOME``, a launch ``HERMES_HOME`` of ``$HOME/.hermes`` keeps ``$HOME`` literal, as
    ``expandvars`` does for the live home before the ``.env`` loads: the launch value is judged as spelled, not
    as the account home that only a leading ``~`` stands for."""
    from hermes_cli import main_container

    account = tmp_path / "account"
    account.mkdir()
    (account / ".hermes").symlink_to(tmp_path / ".hermes")
    _root_copy(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    launch_env = {"PATH": os.environ["PATH"], "HERMES_HOME": "$HOME/.hermes"}
    monkeypatch.setattr(main_container, "environ_before_dotenv_all", lambda: dict(launch_env))
    monkeypatch.setattr(main_container, "_account_home", lambda: account, raising=False)
    monkeypatch.setenv("HERMES_HOME", "$HOME/.hermes")
    monkeypatch.setenv("HOME", str(tmp_path / "other"))  # what a .env line published
    assert main_container.read_root_copy() is None


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("home", ["the module home", "a link to it"])
def test_a_swap_between_lookups_does_not_move_the_module_home_out_of_scope(entry, tmp_path, monkeypatch, capsys, home):
    """The container can replace ``<stateDir>/.hermes`` with a link at any moment, so two lookups through it may
    disagree. A home that names the module's home, or a link whose target names it, is in scope by name. Here
    the swap really happens on disk right after the first real-path lookup made while the scope is judged,
    and the command is still handed to the module's container."""
    from hermes_cli import main_container

    module_home = tmp_path / ".hermes"
    if home == "a link to it":
        (tmp_path / "user").mkdir()
        (tmp_path / "user" / ".hermes").symlink_to(module_home)
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "user" / ".hermes"))
    _root_copy(tmp_path, monkeypatch)
    launch_docker, _ran = _stand_in(tmp_path / "bin", "docker")
    (tmp_path / "elsewhere").mkdir()
    real_realpath, judging, depth = os.path.realpath, [], []

    def swapping(path, *args, **kwargs):
        depth.append(None)
        try:
            return real_realpath(path, *args, **kwargs)
        finally:
            depth.pop()
            if judging and not depth and not module_home.is_symlink():  # the outermost lookup is done
                module_home.rename(tmp_path / "moved")
                module_home.symlink_to(tmp_path / "elsewhere")

    def judged(*args):
        judging.append(True)
        try:
            return module_profile(*args)
        finally:
            judging.clear()
            if module_home.is_symlink():  # and back, ready for the next judgement (the container loops it)
                module_home.unlink()
                (tmp_path / "moved").rename(module_home)

    module_profile = main_container._module_profile
    monkeypatch.setattr(main_container, "_module_profile", judged)
    monkeypatch.setattr(os.path, "realpath", swapping)
    _code, handed_over, _err = entry(None, capsys)
    _routed_to_the_module_container(handed_over, launch_docker)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("home", ["a sibling sharing its name as a prefix", "an unrelated home"])
def test_outside_the_module_home_the_root_copy_does_not_apply(entry, tmp_path, monkeypatch, capsys, home):
    """A home outside the module's home (``<home>2`` next to it is outside too) is routed as before the root
    copy existed: with no ``.container-mode`` of its own the command runs here."""
    module_home = tmp_path / "var" / ".hermes"
    module_home.mkdir(parents=True)
    if home == "a sibling sharing its name as a prefix":
        command_home = tmp_path / "var" / ".hermes2"
        command_home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(command_home))
    _root_copy(tmp_path, monkeypatch, module_home=module_home)
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    code, handed_over, _err = entry(None, capsys)
    assert code == 0 and handed_over == [] and not ran.exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("home", ["the other home", "a profile of the other home"])
def test_a_link_left_at_the_module_home_does_not_pull_another_home_into_scope(entry, tmp_path, monkeypatch, capsys,
                                                                              home):
    """The container can replace ``<stateDir>/.hermes`` with a link. A link naming another Hermes home (root's,
    another user's) does not put that home in the root copy's scope: with no ``.container-mode`` of its own,
    its commands still run here, as before the root copy existed."""
    module_home = tmp_path / "var" / "lib" / "hermes" / ".hermes"
    module_home.parent.mkdir(parents=True)
    other = tmp_path / "root" / ".hermes"
    other.mkdir(parents=True)
    module_home.symlink_to(other)  # left there by the container, which writes <stateDir>
    command_home = other if home == "the other home" else other / "profiles" / "ops"
    command_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(command_home))
    _root_copy(tmp_path, monkeypatch, module_home=module_home)
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    code, handed_over, _err = entry(None, capsys)
    assert code == 0 and handed_over == [] and not ran.exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("home", ["a path through a linked folder", "a chain of links", "a link ending in a slash",
                                  "a link ending in /.", "a chain of 40 links"])
def test_a_link_left_at_the_module_home_keeps_its_aliases_in_scope(entry, tmp_path, monkeypatch, capsys, home):
    """A home naming ``<stateDir>/.hermes`` through a linked folder or a chain of links stays in scope while the
    container leaves a link there: every link up to that entry is followed, the entry itself is not."""
    module_home = tmp_path / ".hermes"
    (tmp_path / "elsewhere").mkdir()
    module_home.rename(tmp_path / "moved")
    module_home.symlink_to(tmp_path / "elsewhere")
    if home == "a path through a linked folder":
        (tmp_path / "alias").symlink_to(tmp_path)
        command_home = tmp_path / "alias" / ".hermes"
    else:  # e.g. links to the container.hostUsers ~/.hermes link
        (tmp_path / "user").mkdir()
        (tmp_path / "user" / ".hermes").symlink_to(module_home)
        command_home = tmp_path / "user" / ".hermes"
        ending = {"a link ending in a slash": "/", "a link ending in /.": "/."}.get(home, "")
        for hop in range(39 if home == "a chain of 40 links" else 1):
            link = tmp_path / "user" / f"hermes-home-{hop}"
            os.symlink(f"{command_home}{ending}", link)
            command_home = link
    monkeypatch.setenv("HERMES_HOME", str(command_home))
    _root_copy(tmp_path, monkeypatch)
    launch_docker, _ran = _stand_in(tmp_path / "bin", "docker")
    _code, handed_over, _err = entry(None, capsys)
    _routed_to_the_module_container(handed_over, launch_docker)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("spelling", ["~/.hermes", "$HOME/.hermes", "${HOME}/.hermes", "~/.hermes/profiles/ops",
                                      "~svc/.hermes${HERMES_DATA_DIR_SUFFIX}"])
def test_a_launch_hermes_home_spelled_from_home_is_not_moved_out_by_the_dotenv(entry, tmp_path, monkeypatch, capsys,
                                                                               spelling):
    """A launch ``HERMES_HOME`` spelled with ``~`` or ``$NAME`` is expanded again on every read, after the home's
    ``.env`` is loaded. A ``HOME=`` or ``HERMES_DATA_DIR_SUFFIX=`` line there must not move a home that names the
    module's home out of scope."""
    import pwd
    from types import SimpleNamespace

    user_home = tmp_path / "user "  # A trailing space is part of the POSIX directory name.
    user_home.mkdir()
    (user_home / ".hermes").symlink_to(tmp_path / ".hermes")
    (tmp_path / ".hermes" / "profiles" / "ops").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    _root_copy(tmp_path, monkeypatch)
    launch_docker, _ran = _stand_in(tmp_path / "bin", "docker")
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("HERMES_HOME", spelling)
    monkeypatch.setenv("HERMES_DATA_DIR_SUFFIX", "")
    real_getpwnam = pwd.getpwnam
    monkeypatch.setattr(pwd, "getpwnam", lambda name: SimpleNamespace(pw_dir=str(user_home)) if name == "svc"
                        else real_getpwnam(name))
    dotenv = "HERMES_DATA_DIR_SUFFIX=-x\n" if spelling.startswith("~svc") else f"HOME={tmp_path / 'other'}\n"
    _code, handed_over, _err = entry(None, capsys, dotenv=dotenv)
    _routed_to_the_module_container(handed_over, launch_docker)
    profile_home = [arg for arg in handed_over[0][0] if arg.startswith("HERMES_HOME=")]
    assert profile_home == (["HERMES_HOME=/data/.hermes/profiles/ops"] if "profiles" in spelling else [])


@pytest.mark.platforms("posix")
def test_outside_the_module_home_its_own_copy_and_markers_decide_as_before(entry, tmp_path, monkeypatch, capsys):
    """Outside the module's home the home's own ``.container-mode`` decides (it routes here) and a
    run-elsewhere marker keeps the command on the host, as before the root copy existed."""
    from hermes_cli import profiles_run_elsewhere

    (tmp_path / "module-home").mkdir()
    _root_copy(tmp_path, monkeypatch, module_home=tmp_path / "module-home")
    launch_docker, _ran = _stand_in(tmp_path / "bin", "docker")
    _code, handed_over, _err = entry(_MODULE_FILE, capsys)
    _routed_to_the_module_container(handed_over, launch_docker)
    handed_over.clear()
    monkeypatch.setattr(profiles_run_elsewhere, "run_elsewhere_refusal", lambda home=None: "runs elsewhere")
    code, handed_over, _err = entry(_MODULE_FILE, capsys)
    assert code == 0 and handed_over == []


@pytest.mark.platforms("posix")
def test_in_the_module_home_a_run_elsewhere_marker_does_not_keep_the_command_here(entry, tmp_path, monkeypatch, capsys):
    """Run-elsewhere markers live in the shared Hermes root, which the container can write. In the module's
    home a marker (here: the answer the marker lookup gives) does not make ``hermes`` a host command; it is
    still handed to the module's container."""
    from hermes_cli import profiles_run_elsewhere

    _root_copy(tmp_path, monkeypatch)
    launch_docker, _ran = _stand_in(tmp_path / "bin", "docker")
    monkeypatch.setattr(profiles_run_elsewhere, "run_elsewhere_refusal", lambda home=None: "runs elsewhere")
    _code, handed_over, _err = entry("backend=docker\ncontainer_name=another-container\n", capsys)
    _routed_to_the_module_container(handed_over, launch_docker)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("bad", ["owned by another user", "group-writable", "world-writable", "a symlink",
                                 "a root-owned folder", "a root-owned fifo", "no hermes_home line",
                                 "a relative hermes_home"])
def test_an_unusable_root_copy_stops_the_command(entry, tmp_path, monkeypatch, capsys, bad):
    """A root copy that is not a regular file owned by root and writable only by root, or that does not name
    the module's home as an absolute path, stops the command with an error naming it. It does not fall back to
    the home's copy (valid here) or run on the host."""
    from hermes_cli import _startup_fast

    path = Path(_startup_fast.ROOT_CONTAINER_MODE)
    if bad == "a root-owned folder":
        path.mkdir(parents=True)
        _as_owned_by(monkeypatch, path, 0)
    elif bad == "a root-owned fifo":
        path.parent.mkdir(parents=True)
        os.mkfifo(path, 0o644)
        _as_owned_by(monkeypatch, path, 0)
    else:
        module_home = {"no hermes_home line": None, "a relative hermes_home": "var/lib/hermes/.hermes"}.get(bad, _UNSET)
        _root_copy(tmp_path, monkeypatch, owned_by_root=bad != "owned by another user", link=bad == "a symlink",
                   mode={"group-writable": 0o664, "world-writable": 0o646}.get(bad, 0o644), module_home=module_home)
    _program, ran = _stand_in(tmp_path / "bin", "docker")
    code, handed_over, err = entry(_MODULE_FILE, capsys)
    assert code == 1 and handed_over == [] and not ran.exists()
    assert _startup_fast.ROOT_CONTAINER_MODE in err


@pytest.mark.platforms("posix")
def test_hermes_version_is_not_answered_on_the_host_when_only_the_root_copy_routes(tmp_path, monkeypatch):
    """``hermes --version`` is answered before the heavy imports unless routing may apply. The root copy alone
    (no home copy) is enough to send it down the routing path, which then judges the home's scope."""
    from hermes_cli import _startup_fast

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("HERMES_DEV", "KUBERNETES_SERVICE_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(_startup_fast, "is_container_startup_environment", lambda: False)
    monkeypatch.setattr(_startup_fast, "active_profile_may_override_home", lambda home: False)
    root_copy = tmp_path / "etc" / "hermes" / "container-mode"
    monkeypatch.setattr(_startup_fast, "ROOT_CONTAINER_MODE", str(root_copy), raising=False)
    assert _startup_fast.container_mode_may_be_active() is False
    root_copy.parent.mkdir(parents=True)
    root_copy.write_text(_MODULE_FILE + f"hermes_home={home}\n", encoding="utf-8")
    assert _startup_fast.container_mode_may_be_active() is True
