"""Read-only git pollers must not strand a killed update's lock."""

import os
import signal
import subprocess
from contextlib import suppress
from pathlib import Path

import pytest

from hermes_cli import _early_recovery as recovery
from tests.waiting import wait_until

_GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


@pytest.mark.parametrize(
    "command, holder",
    [
        ("git --no-optional-locks status", False),
        ("/usr/bin/git --no-optional-locks status --porcelain -uno", False),
        ("git -C . --no-optional-locks status -sb", False),
        ("git --no-pager --no-optional-locks status --short", False),
        ("git status", True),
        ("git status --no-optional-locks", True),
        ("git -c x=y status --no-optional-locks", True),
        ("git -c x=y --no-optional-locks status", True),
        ("git --no-optional-locks -c x=y status", True),
        ("git --config-env=x=y --no-optional-locks status", True),
        ("git -C --no-optional-locks status", True),
        ("git --no-optional-locks commit", True),
        ("git --no-optional-locks st", True),
        ("git --no-optional-locks", True),
        ("git-commit --no-optional-locks status", True),
        ("wrapper --no-optional-locks status", True),
        ("git cat-file --batch", True),
        ("git tag", False),
        ("git tag -l", False),
        ("git tag --list v*", False),
        ("git tag --merged HEAD --list v[0-9]*", False),
        ("git tag --merged HEAD", False),
        ("git tag --contains", False),
        ("git tag --points-at=HEAD", False),
        ("git tag --sort=refname", False),
        ("git tag --format %(refname)", False),
        ("git tag -l --sort=-version:refname v*", False),
        ("git tag --merged HEAD --sort=refname --format=%(refname)", False),
        ("git tag v1", True),
        ("git tag -d v1", True),
        ("git tag -l -d", True),
        ("git tag --list v1 -f", True),
        ("git tag -a v1", True),
        ("git tag -s v1", True),
        ("git tag -m --list v1", True),
        ("git tag -F -l v1", True),
        ("git tag --verify v1", True),
        ("git tag --sort=refname v1", True),
        ("git tag --sort refname v1", True),
        ("git tag --contains --list v1", True),
        ("git tag --format --list v1", True),
        ("git tag --format=%(refname) v1", True),
        ("git tag --merged HEAD v1", True),
        ("git tag --list --no-list v1", True),
        ("git tag --list --unknown", True),
        ("git tag --format", True),
        ("git tag --format --list", True),
        ("git tag --format=", True),
        ("git -c x=y tag --list", True),
        ("git-commit tag --list", True),
    ],
)
def test_killed_update_holder(command, holder):
    assert (
        recovery._counts_as_holder(command.split(), any_git=True, exact_argv=True)
        is holder
    )


def test_empty_format_must_not_hide_a_tag_name():
    # `git tag --format '' v1` creates v1; `git tag --format v1` lists.
    args = recovery._git_argv(b"git\0tag\0--format\0\0v1\0")
    assert recovery._counts_as_holder(args, any_git=True, exact_argv=True)


def test_empty_tag_pattern_is_conservatively_guarded():
    args = recovery._git_argv(b"git\0tag\0--list\0\0")
    assert recovery._counts_as_holder(args, any_git=True, exact_argv=True)


def test_ps_cannot_distinguish_a_list_flag_from_part_of_a_format(tmp_path, monkeypatch):
    # ps flattened `git tag --format '%(refname) --list' v1`, a tag creation.
    pid = str(os.getpid() + 1)

    def ps(argv, **kwargs):
        if "-ocomm=" in argv:
            output = f"{pid} 0 git"
        else:
            output = f"{pid} git tag --format %(refname) --list v1"
        return subprocess.CompletedProcess(argv, 0, output)

    monkeypatch.setattr(recovery.subprocess, "run", ps)
    monkeypatch.setattr("shutil.which", lambda name: name)
    monkeypatch.setattr(recovery, "_lsof_cwds", lambda *args: {pid: str(tmp_path)})
    assert recovery._ps_git_holder("lsof", tmp_path, tmp_path, any_git=True)


def _deny_paths(monkeypatch, obj, method, paths):
    original = getattr(obj, method)

    def read(path, *args, **kwargs):
        if path in paths:
            raise PermissionError
        return original(path, *args, **kwargs)

    monkeypatch.setattr(obj, method, read)


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(
    "options, open_lock, reclaim",
    [
        ([], False, False),
        (["--no-optional-locks"], False, True),
        (["--no-optional-locks"], True, False),
    ],
)
def test_status_with_hidden_cwd(tmp_path, monkeypatch, options, open_lock, reclaim):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=_GIT_ENV, check=True)
    # A group-writable .git (umask 0002) lets unrelated foreign gits make the scan inconclusive.
    os.chmod(tmp_path / ".git", 0o755)
    lock = tmp_path / ".git" / "index.lock"
    # Block the real status in its untracked scan. Only the child can have an
    # open fd on the lock during the scan, even in the inherited-fd control.
    os.mkfifo(tmp_path / ".gitignore")
    (tmp_path / "untracked").touch()
    argv = ["git", *options, "status", "--porcelain"]
    with lock.open("xb") as fd:
        child = subprocess.Popen(
            argv,
            cwd=tmp_path,
            env=_GIT_ENV,
            pass_fds=(fd.fileno(),) if open_lock else (),
        )
    try:
        pid = Path("/proc") / str(child.pid)
        expected = list(map(os.fsencode, argv))

        def cmdline():
            return (pid / "cmdline").read_bytes().split(b"\0")[:-1]

        # Popen can return before cmdline is populated. Require two sleeping
        # samples to distinguish the FIFO wait from a transient startup sleep.
        was_sleeping = False

        def blocked_on_fifo():
            nonlocal was_sleeping
            assert child.poll() is None, f"git status exited early: {child.returncode}"
            state = (pid / "stat").read_bytes().rsplit(b") ", 1)[1][:1]
            sleeping = state == b"S" and cmdline() == expected
            ready = was_sleeping and sleeping
            was_sleeping = sleeping
            return ready

        wait_until(
            blocked_on_fifo,
            what=f"pid {child.pid} running {argv!r} to block on the .gitignore FIFO",
        )
        assert cmdline() == expected
        assert (pid / "cwd").resolve() == tmp_path.resolve()
        _deny_paths(monkeypatch, os, "readlink", {pid / "cwd"})
        if open_lock:
            held = recovery._held_open_proc(lock, tmp_path, any_git=True)
            assert isinstance(held, recovery._Holder) and f"pid {child.pid} " in held
        else:
            if not reclaim:
                assert recovery._held_open_proc(lock, tmp_path, any_git=True) is None
            assert recovery._release_dead_lock(lock, tmp_path, any_git=True) is reclaim
        assert lock.exists() is not reclaim
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("owner_live", [True, False], ids=["live", "exited"])
def test_inherited_lock_with_hidden_fds(tmp_path, monkeypatch, owner_live):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, env=_GIT_ENV, check=True)
    # A group-writable .git (umask 0002) lets unrelated foreign gits make the scan inconclusive.
    os.chmod(tmp_path / ".git", 0o755)
    os.mkfifo(tmp_path / ".gitignore")
    (tmp_path / "untracked").touch()
    lock = tmp_path / ".git" / "index.lock"
    marker = lock.parent / "child"
    # Git normally opens index.lock close-on-exec. Model a leaked fd instead:
    # the launcher creates the lock and execs git in the same PID. Its shell
    # alias execs status, so both real gits hold fd 9, but pytest never does.
    alias = "alias.owner=!echo $$ > .git/child; exec git --no-optional-locks status"
    argv = ["git", "-c", alias, "owner"]
    owner = subprocess.Popen(
        ["sh", "-c", 'set -C; exec "$@" 9>.git/index.lock', "sh", *argv],
        cwd=tmp_path,
        env=_GIT_ENV,
        start_new_session=True,
    )
    try:
        parent = Path(f"/proc/{owner.pid}")
        expected = b"git\0--no-optional-locks\0status\0"

        def status_ready():
            assert owner.poll() is None, f"git owner exited: {owner.returncode}"
            if marker.exists() and (pid := marker.read_text().strip()):
                child = Path("/proc") / pid
                if (child / "cmdline").read_bytes() == expected:
                    return child

        child = wait_until(status_ready, what="git status to inherit the lock")
        assert (parent / "cmdline").read_bytes().split(b"\0")[:-1] == list(
            map(os.fsencode, argv)
        )
        assert (child / "stat").read_bytes().split()[3] == str(owner.pid).encode()
        assert (parent / "fd/9").samefile(lock)
        assert (child / "fd/9").samefile(lock)
        if not owner_live:
            owner.kill()
            owner.wait(timeout=3)
            assert (child / "fd/9").samefile(lock)

        pids = [parent, child] if owner_live else [child]
        _deny_paths(monkeypatch, os, "scandir", {p / "fd" for p in pids})
        _deny_paths(monkeypatch, os, "readlink", {p / "cwd" for p in pids})
        _deny_paths(monkeypatch, Path, "read_bytes", {p / "environ" for p in pids})
        if owner_live:
            assert recovery._held_open_proc(lock, tmp_path, any_git=True) is None
        released = recovery._release_dead_lock(lock, tmp_path, any_git=True)
        assert released is not owner_live
        assert lock.exists() is owner_live
        assert (child / "cmdline").read_bytes() == expected
        if owner_live:
            assert owner.poll() is None
    finally:
        with suppress(ProcessLookupError):
            os.killpg(owner.pid, signal.SIGKILL)
        owner.wait(timeout=3)
