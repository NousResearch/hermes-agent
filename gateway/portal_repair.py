"""Repair a document-portal FUSE mount left behind by a stopped Bot Desktop screen.

A Bot Desktop screen runs inside this unit's cgroup and starts its own D-Bus, which
activates a private ``xdg-document-portal``.  That portal mounts a FUSE filesystem at
the **login's** ``$XDG_RUNTIME_DIR/doc`` — it mounts over the login's own portal, it
does not stack beside it.  When the unit stops, ``KillMode=mixed`` SIGKILLs the screen
and its portal, the FUSE mount is never unmounted, and every flatpak launch afterwards
fails in bwrap with ``Transport endpoint is not connected``.

This module runs from the unit's ``ExecStopPost``, after :mod:`gateway.cgroup_cleanup`
has reaped the unit's processes.  **Refusal is the default and repair is the exception**:
something that is not provably a product of this unit's stop must be left alone, because
the mount at that path is legitimate and in use on a healthy host.  Every gate below is
affirmative — a gate that cannot decide refuses, and "could not determine" is never read
as permission.

G1  PATH AND TYPE      the mount point is exactly ``$XDG_RUNTIME_DIR/doc`` and mountinfo
                       reports fstype ``fuse.portal``. No glob, no other mount, no
                       "looks like a portal" heuristic.
G2  ATTRIBUTION        the serving connection belongs to the session this unit just
                       stopped — a portal process inside the stopping unit's cgroup, or a
                       dead mount that no live portal can be serving (a live ``fuse.portal``
                       mount always has a live server, so a dead one is not the login's).
                       If it cannot be attributed to us, it is not touched.
G3  NO LIVE CLIENT     no process outside this unit holds an open descriptor resolving
                       under the mount. Zombies and the unit's own processes — the ones
                       being reaped — do not count.
G4  NOT THE LOGIN'S    if a live ``xdg-document-portal`` outside this cgroup serves a mount
                       that is still alive, refuse. This is the healthy host, and it is the
                       case most likely to be hit by accident.
G5  FAIL CLOSED        any error reading /proc, any ambiguous mountinfo line, any
                       exception: skip, and log exactly one line with a reason code.
                       Never a stack trace into the stop path, never a silent no-op.

Mechanics: ``fusermount3 -u`` only. Never ``-z`` (lazy leaves the mount wedged, which is
the defect being repaired), never ``umount -f``, and the portal process is never signalled
— killing it is the failure mode, not the repair. ``HERMES_PORTAL_REPAIR=0`` defeats the
whole repair without a rebuild; ``--dry-run`` (or ``HERMES_PORTAL_REPAIR_DRY_RUN=1``)
decides and logs without unmounting.
"""

from __future__ import annotations

import errno
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_PORTAL_COMM = "xdg-document-portal"
_PORTAL_FSTYPE = "fuse.portal"
_DISABLE_ENV = "HERMES_PORTAL_REPAIR"
_DRY_RUN_ENV = "HERMES_PORTAL_REPAIR_DRY_RUN"
_MOUNTINFO = Path("/proc/self/mountinfo")
_PROC = Path("/proc")

# Reason codes. Every exit from repair() carries exactly one of these.
SKIP_DISABLED = "disabled"
SKIP_NO_RUNTIME_DIR = "no-runtime-dir"
SKIP_NO_MOUNT = "no-mount"
SKIP_NOT_PORTAL = "not-portal-fstype"
SKIP_UNATTRIBUTED = "unattributed"
SKIP_LIVE_CLIENT = "live-client"
SKIP_LOGIN_PORTAL = "login-portal"
SKIP_MOUNT_UNREADABLE = "mount-unreadable"
SKIP_PROC_UNREADABLE = "proc-unreadable"
SKIP_NO_FUSERMOUNT = "fusermount-missing"
SKIP_UNMOUNT_FAILED = "unmount-failed"
ACTION_UNMOUNTED = "unmounted"
ACTION_DRY_RUN = "dry-run"


@dataclass(frozen=True)
class Decision:
    """What repair() decided, in one log line's worth of fields."""

    action: str  # "skip" | "unmounted" | "dry-run"
    code: str  # reason code, always set
    path: str | None = None
    mount_id: str | None = None
    why: str | None = None

    def line(self) -> str:
        head = (f"portal-repair skip={self.code}" if self.action == "skip"
                else f"portal-repair {self.action}")
        parts = [head, f"path={self.path or '-'}"]
        if self.mount_id:
            parts.append(f"mount_id={self.mount_id}")
        if self.why:
            parts.append(f"why={self.why}")
        return " ".join(parts)


def _skip(code: str, path: str | None = None, why: str | None = None) -> Decision:
    return Decision(action="skip", code=code, path=path, why=why)


def _unescape(field: str) -> str:
    """mountinfo escapes space, tab, newline and backslash as octal (``\\040``)."""
    out: list[str] = []
    i = 0
    while i < len(field):
        ch = field[i]
        octal = field[i + 1:i + 4]
        if ch == "\\" and len(octal) == 3 and octal.isdigit():
            out.append(chr(int(octal, 8)))
            i += 4
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def find_mount(mount_point: str, mountinfo_text: str) -> dict[str, str] | None:
    """The mountinfo row whose mount point is exactly *mount_point*, or None.

    Exact string match after unescaping: a mount nested under the path, or one whose
    name merely contains it, is not the mount this module may touch.
    """
    for raw in mountinfo_text.splitlines():
        left, sep, right = raw.partition(" - ")
        if not sep:
            continue
        fields = left.split(" ")
        if len(fields) < 5:
            continue
        if _unescape(fields[4]) != mount_point:
            continue
        after = right.split(" ")
        fstype = after[0] if after else ""
        source = after[1] if len(after) > 1 else ""
        return {"mount_id": fields[0], "mount_point": mount_point,
                "fstype": fstype, "source": source}
    return None


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _is_portal(entry: Path) -> bool:
    """True when *entry* is a document-portal process.

    ``/proc/<pid>/comm`` is truncated to 15 bytes by the kernel, so a literal comparison
    with a 19-byte name never matches a real portal — measured on this host: pid 3999
    reads ``xdg-document-po``. Both spellings are accepted, and the full name is checked
    against argv[0] when it is readable.
    """
    try:
        comm = _read_text(entry / "comm").strip()
    except OSError:
        return False
    if comm == _PORTAL_COMM:
        return True
    if len(comm) == 15 and _PORTAL_COMM.startswith(comm):
        return True
    try:
        argv0 = _read_text(entry / "cmdline").split("\x00", 1)[0]
    except OSError:
        return False
    return os.path.basename(argv0) == _PORTAL_COMM


def portal_pids(proc_root: Path) -> list[int]:
    """PIDs that are the document portal. Unreadable entries are simply not pids."""
    pids: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        if _is_portal(entry):
            pids.append(int(entry.name))
    return pids


def pid_cgroup(proc_root: Path, pid: int) -> str | None:
    """The cgroup v2 path of *pid*, or None when it cannot be read (it is gone)."""
    try:
        for line in _read_text(proc_root / str(pid) / "cgroup").splitlines():
            if line.startswith("0::"):
                return line[3:].strip() or "/"
    except OSError:
        return None
    return None


def _is_zombie(proc_root: Path, pid: int) -> bool:
    try:
        stat = _read_text(proc_root / str(pid) / "stat")
    except OSError:
        return True  # gone: not a client
    # state is field 3, after "pid (comm)"; comm may contain spaces and parens.
    after = stat.rpartition(")")[2].strip()
    return after[:1] in {"Z", "X"}


def live_clients(proc_root: Path, mount_point: str, unit_cgroup: str | None,
                 exclude: int | None = None) -> list[int]:
    """PIDs outside this unit holding an open fd that resolves under *mount_point*.

    The unit's own processes are the ones being reaped, and a zombie holds nothing; both
    are excluded. Any other live process holding a document there means somebody is
    using the mount, which is a refusal.
    """
    prefix = mount_point.rstrip("/") + "/"
    ours = exclude if exclude is not None else os.getpid()
    found: list[int] = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == ours:
            continue
        if unit_cgroup and pid_cgroup(proc_root, pid) == unit_cgroup:
            continue
        if _is_zombie(proc_root, pid):
            continue
        try:
            fds = list((entry / "fd").iterdir())
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(fd)
            except OSError:
                continue
            if target == mount_point or target.startswith(prefix):
                found.append(pid)
                break
    return found


def mount_alive(path: str) -> bool | None:
    """True when the FUSE mount answers, False when the kernel reports it dead.

    ``ENOTCONN`` is the signature of the defect (``Transport endpoint is not connected``).
    Any other error is not a verdict about liveness and returns None, which callers must
    treat as a refusal.
    """
    try:
        os.listdir(path)
        return True
    except OSError as exc:
        if exc.errno == errno.ENOTCONN:
            return False
        return None


def _fusermount_unmount(path: str) -> int:
    binary = shutil.which("fusermount3")
    if not binary:
        raise FileNotFoundError("fusermount3 not on PATH")
    proc = subprocess.run(  # fixed argv, no shell
        [binary, "-u", path], capture_output=True, text=True, timeout=30, check=False)
    return proc.returncode


def repair(*, runtime_dir: str | None = None, mountinfo_text: str | None = None,
           proc_root: Path | None = None, unit_cgroup: str | None = None,
           dry_run: bool = False, unmount=None, alive=None, log=None) -> Decision:
    """Decide and, when every gate passes, unmount. Every path exits with one Decision.

    The keyword probes exist so the gates can be tested without a real dead mount: a test
    supplies the mountinfo text, a synthetic /proc tree and a recording ``unmount``.
    """
    emit = log if log is not None else (lambda line: print(line, file=sys.stderr))
    proc_root = Path(proc_root) if proc_root is not None else _PROC
    if unmount is None:
        unmount = _fusermount_unmount
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "") if runtime_dir is None else runtime_dir
    if not runtime_dir:
        decision = _skip(SKIP_NO_RUNTIME_DIR)
        emit(decision.line())
        return decision

    path = os.path.join(runtime_dir, "doc")  # G1: one exact path, never a glob
    try:
        if mountinfo_text is None:
            mountinfo_text = _read_text(_MOUNTINFO)
        entry = find_mount(path, mountinfo_text)
    except OSError:
        decision = _skip(SKIP_PROC_UNREADABLE, path)
        emit(decision.line())
        return decision
    if entry is None:
        decision = _skip(SKIP_NO_MOUNT, path)
        emit(decision.line())
        return decision
    if entry["fstype"] != _PORTAL_FSTYPE:
        decision = _skip(SKIP_NOT_PORTAL, path, why=entry["fstype"] or "unknown")
        emit(decision.line())
        return decision
    mount_id = entry["mount_id"]

    try:
        pids = portal_pids(proc_root)
        ours = [p for p in pids if unit_cgroup and pid_cgroup(proc_root, p) == unit_cgroup]
        alive_now = alive(path) if alive is not None else mount_alive(path)
        if alive_now is None:
            decision = _skip(SKIP_MOUNT_UNREADABLE, path, why="liveness undetermined")
            emit(decision.line())
            return decision

        # G2 attribution.
        if ours:
            why = "unit-portal"  # the screen's own portal, or the mount it left behind
        elif not alive_now and pids:
            # A live fuse.portal mount always has a live server, so a dead one is not the
            # mount the (still running) login portal serves: it is the one mounted over it.
            why = "orphaned"
        elif not alive_now:
            decision = _skip(SKIP_UNATTRIBUTED, path, why="dead, no portal to attribute it")
            emit(decision.line())
            return decision
        else:
            # G4: alive and served from outside this unit — the login's healthy portal.
            decision = _skip(SKIP_LOGIN_PORTAL, path, why=f"portal pids {sorted(pids)}")
            emit(decision.line())
            return decision

        # G3: somebody is using it.
        clients = live_clients(proc_root, path, unit_cgroup)
        if clients:
            decision = _skip(SKIP_LIVE_CLIENT, path, why=f"pids {sorted(clients)}")
            emit(decision.line())
            return decision
    except OSError:
        decision = _skip(SKIP_PROC_UNREADABLE, path)
        emit(decision.line())
        return decision

    if dry_run:
        decision = Decision("dry-run", ACTION_DRY_RUN, path, mount_id, why)
        emit(decision.line())
        return decision
    try:
        rc = unmount(path)
    except FileNotFoundError:
        decision = _skip(SKIP_NO_FUSERMOUNT, path, why=why)
        emit(decision.line())
        return decision
    except Exception:  # health: allow BLE001 -- the stop path must never see a traceback
        decision = _skip(SKIP_UNMOUNT_FAILED, path, why=why)
        emit(decision.line())
        return decision
    if rc != 0:
        decision = _skip(SKIP_UNMOUNT_FAILED, path, why=f"{why} rc={rc}")
        emit(decision.line())
        return decision
    decision = Decision("unmounted", ACTION_UNMOUNTED, path, mount_id, why)
    emit(decision.line())
    return decision


def _disabled() -> bool:
    value = os.environ.get(_DISABLE_ENV, "").strip().lower()
    return value in {"0", "false", "no", "off"}


def _dry_run_env() -> bool:
    return os.environ.get(_DRY_RUN_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def main(argv: list[str] | None = None) -> int:
    """ExecStopPost entry point. Always exits 0: a skip is a decision, not a unit failure."""
    args = list(sys.argv[1:] if argv is None else argv)
    if _disabled():
        print(_skip(SKIP_DISABLED, os.environ.get("XDG_RUNTIME_DIR") or None).line(), file=sys.stderr)
        return 0
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "")
    path = os.path.join(runtime_dir, "doc") if runtime_dir else None
    try:
        unit_cgroup = _own_cgroup()
        decision = repair(runtime_dir=runtime_dir, unit_cgroup=unit_cgroup,
                          dry_run=("--dry-run" in args) or _dry_run_env())
    except Exception:  # health: allow BLE001 -- G5: the stop path must never see a traceback
        decision = _skip(SKIP_PROC_UNREADABLE, path)  # already logged by repair in practice
        print(decision.line(), file=sys.stderr)
    return 0


def _own_cgroup() -> str | None:
    try:
        for line in _read_text(Path("/proc/self/cgroup")).splitlines():
            if line.startswith("0::"):
                return line[3:].strip() or "/"
    except OSError:
        return None
    return None


if __name__ == "__main__":
    raise SystemExit(main())
