#!/usr/bin/env python3
"""Machine-wide pool of test-worker slots shared by every checkout and worktree.

Each test runner (vitest, via scripts/vitest-worker-slots.mjs, and the Python runner
scripts/run_tests_parallel.py) sizes its worker pool to the whole machine. One run at a time is what CI does and what that sizing is for; several sessions running
tests at once multiply it, and on a workstation that exhausts RAM, pushes into swap and can stall
the NVMe controller. The pool caps the total: one slot per hardware thread, one worker per slot,
held for the whole run.

A slot is an flock(2) on ``slot-<i>`` in a per-user directory outside every checkout. The kernel
drops the lock when its holder exits for any reason, SIGKILL included, so a killed run can never
leave a stale slot behind. ``acquire.lock`` serializes the runs taking slots, so a scan never
mistakes another scan's momentary locks for a busy pool, and one waiting run is first in line.

``hold`` prints the number of slots it took on the first line of stdout, then keeps them until its
stdin reaches EOF: the caller keeps the write end of that pipe open for the life of its run, so the
slots go back the moment the caller exits (a helper still waiting exits then too). With nothing
else running it takes ``--max`` slots, the runner's usual size; when other runs hold slots it takes
what is free up to half the pool, at least one, and waits only while every slot is taken. A run
keeps what it took until it ends: a runner sizes its workers once, at start.

The Python runner imports this module instead and calls ``acquire`` for one slot around each
pytest process it starts (``stdin_fd=None``, ``report=False``), so concurrent runs share the pool
file by file rather than each keeping a fixed share.

Stdlib only and runnable on the system python3: callers must not need a provisioned environment.
POSIX only (fcntl, pwd: the `windows-footgun: ok` marks); callers skip the pool on Windows.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import fcntl  # windows-footgun: ok
import os
import pwd  # windows-footgun: ok
import select
import signal
import socket
import stat
import sys
import threading
import time
from pathlib import Path

POLL_SECONDS = 0.25
# An in-process caller (the Python runner) waits for one slot per test process it starts, so a
# slot freed while it waits must not sit idle a quarter second: the run holding the turn lock
# polls at this rate. Only that one waiter on the machine polls this fast.
TURN_POLL_SECONDS = 0.02
REPORT_SECONDS = 30.0
# Another run's scan holds acquire.lock for milliseconds; a run that cannot take it
# for this long is queued behind a run waiting on a full pool.
CONTENDED_GRACE_SECONDS = 1.0


class CallerGone(Exception):
    """The caller closed our stdin (it exited) or set its stop event before we got any slots."""


def pool_size() -> int:
    """Hardware threads of the machine. Not this process's CPU affinity: every caller must agree
    on the pool, whatever cpuset or ``taskset`` it runs under."""
    return max(1, os.cpu_count() or 1)


def default_pool_dir() -> Path:
    """Per-user, outside every checkout, and the same for every shell, profile and worktree.

    Derived from the uid and its passwd home, never from TMPDIR, XDG_RUNTIME_DIR or HOME: Hermes
    gives each profile and each run its own temp dir (and a container its own HOME), and two runs
    that disagree on the directory share nothing. The home fallback names the host, so machines
    sharing an NFS home keep separate pools.
    """
    runtime = Path(f"/run/user/{os.getuid()}")  # windows-footgun: ok
    if _owned_private_dir(runtime):
        return runtime / "hermes-worker-slots"
    try:
        home = Path(pwd.getpwuid(os.getuid()).pw_dir)  # windows-footgun: ok
    except KeyError:  # a container uid with no passwd entry
        home = Path.home()
    base = home / "Library" / "Caches" if sys.platform == "darwin" else home / ".cache"
    return base / f"hermes-worker-slots-{socket.gethostname()}"


def _owned_private_dir(path: Path) -> bool:
    try:
        meta = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISDIR(meta.st_mode)
        and meta.st_uid == os.getuid()  # windows-footgun: ok
        and meta.st_mode & 0o022 == 0
    )


def open_pool(pool_dir: Path) -> Path:
    """Create the pool directory, refusing one another user created or can write into."""
    try:
        pool_dir.mkdir(mode=0o700, parents=True)
    except FileExistsError:
        pass
    if not _owned_private_dir(pool_dir):
        raise PermissionError(
            f"{pool_dir} is not a directory owned by this user and closed to others"
        )
    return pool_dir


def check_pool(pool_dir: Path, size: int) -> None:
    """Raise OSError unless every file of the pool can be created, opened and locked here.

    An existing directory can still refuse new files (read-only, wrong mount); finding that out
    before the first test beats failing each one. Locks taken by the probe are dropped at once.
    """
    for name in ["acquire.lock", *(f"slot-{index}" for index in range(size))]:
        fd = _try_lock(pool_dir / name)
        if fd is not None:
            os.close(fd)


def _try_lock(path: Path) -> int | None:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        os.close(fd)
        if error.errno in (errno.EWOULDBLOCK, errno.EAGAIN):
            return None
        raise
    return fd


def _target(acquired: int, busy: int, size: int, ceiling: int) -> int:
    """How many of the free slots this run keeps (``acquired`` > 0)."""
    if busy == 0:
        return min(acquired, ceiling)
    return min(acquired, ceiling, max(1, size // 2))


def _scan(pool_dir: Path, size: int, ceiling: int, owner: str) -> list[int]:
    """Take this run's share of the free slots now; empty when every slot is held."""
    held: list[int] = []
    busy = 0
    try:  # never keep a slot this scan locked when any step of it fails
        for index in range(size):
            fd = _try_lock(pool_dir / f"slot-{index}")
            if fd is None:
                busy += 1
            else:
                held.append(fd)
        if not held:
            return held
        keep = _target(len(held), busy, size, ceiling)
        while len(held) > keep:  # pop first: a failed close is never retried
            os.close(held.pop())
        for fd in held:
            os.ftruncate(fd, 0)
            os.pwrite(fd, owner.encode("utf-8", errors="replace"), 0)  # a label: never fail on it
    except BaseException:
        for fd in held:
            with contextlib.suppress(OSError):
                os.close(fd)
        raise
    return held


def _pause(stdin_fd: int | None, has_turn: bool, stop: threading.Event | None) -> None:
    """Sleep one poll interval; raise CallerGone when the caller's end of stdin closed or it
    asked to stop."""
    if stdin_fd is None:  # an in-process caller: its own exit drops the locks
        interval = TURN_POLL_SECONDS if has_turn else POLL_SECONDS
        if stop is None:
            time.sleep(interval)
        elif stop.wait(interval):
            raise CallerGone
        return
    readable, _, _ = select.select([stdin_fd], [], [], POLL_SECONDS)
    if readable and not os.read(stdin_fd, 4096):
        raise CallerGone


def _report_waiting(pool_dir: Path, size: int, hint: str) -> None:
    print(
        f"worker slots: all {size} in {pool_dir} are held by other test runs; waiting."
        + (f" {hint}" if hint else "")
        + "\n"
        + describe_holders(pool_dir, size),
        file=sys.stderr,
        flush=True,
    )


def acquire(
    pool_dir: Path,
    size: int,
    ceiling: int,
    owner: str,
    hint: str,
    stdin_fd: int | None,
    report: bool = True,
    stop: threading.Event | None = None,
) -> list[int]:
    """Lock this run's share of the pool, waiting while every slot is held. Returns the fds.

    The fds are not inheritable, so a child process never keeps a slot its parent took.
    ``report=False`` waits silently (a caller acquiring per process reports on its own).
    ``stop`` (in-process callers) ends the wait at once with CallerGone, turn lock released.
    """
    turn = None
    reported = None
    started = time.monotonic()
    try:
        while True:
            if stop is not None and stop.is_set():
                raise CallerGone
            if turn is None:
                turn = _try_lock(pool_dir / "acquire.lock")
            if turn is not None:
                held = _scan(pool_dir, size, ceiling, owner)
                if held:
                    return held
            now = time.monotonic()
            # Without the turn lock this run has not seen the pool yet.
            quiet = turn is None and now - started < CONTENDED_GRACE_SECONDS
            if report and not quiet and (reported is None or now - reported >= REPORT_SECONDS):
                reported = now
                _report_waiting(pool_dir, size, hint)
            _pause(stdin_fd, turn is not None, stop)
    finally:
        if turn is not None:
            os.close(turn)


def describe_holders(pool_dir: Path, size: int) -> str:
    """One line per run holding slots, from the owner line each holder writes into its slots.

    A slot file keeps its last owner's line after release, so only slots this process cannot
    lock right now count: a finished or killed run is never listed.
    """
    counts: dict[str, int] = {}
    for index in range(size):
        path = pool_dir / f"slot-{index}"
        try:
            fd = _try_lock(path)
            if fd is not None:
                os.close(fd)
                continue
            owner = path.read_text(encoding="utf-8-sig").strip()
        except OSError:
            continue
        if owner:
            counts[owner] = counts.get(owner, 0) + 1
    return "".join(f"  {n} held by {owner}\n" for owner, n in sorted(counts.items()))


def _hold(args: argparse.Namespace) -> int:
    # The caller's Ctrl-C reaches this process group too. The caller decides whether to stop;
    # its exit closes our stdin, which ends this helper either way.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    size = args.size or pool_size()
    ceiling = max(1, min(args.max or size, size))
    owner = f"pid {os.getppid()} ({args.label or os.getcwd()})"
    stdin_fd = sys.stdin.fileno()
    try:
        pool_dir = open_pool(
            Path(args.pool_dir) if args.pool_dir else default_pool_dir()
        )
        held = acquire(pool_dir, size, ceiling, owner, args.hint, stdin_fd)
    except CallerGone:
        return 0
    except OSError as error:
        print(f"worker slots: {error}", file=sys.stderr, flush=True)
        return 2
    print(len(held), flush=True)
    while os.read(stdin_fd, 4096):
        pass
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Machine-wide pool of test-worker slots."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    hold = sub.add_parser(
        "hold", help="take slots, print how many, keep them until stdin closes"
    )
    hold.add_argument(
        "--max", type=int, default=0, help="most slots to take (default: pool size)"
    )
    hold.add_argument(
        "--label", default="", help="what the holder is, shown to waiting runs"
    )
    hold.add_argument(
        "--hint", default="", help="how to bypass the pool, shown while waiting"
    )
    hold.add_argument(
        "--pool-dir", default="", help="pool directory (default: per-user)"
    )
    hold.add_argument(
        "--size", type=int, default=0, help="pool size (default: hardware threads)"
    )
    hold.set_defaults(run=_hold)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
