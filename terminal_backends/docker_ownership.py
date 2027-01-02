"""Hand root-written sandbox files back to the host user when a root Docker container is removed.

The Docker backend runs the image's default user (root) unless ``docker_run_as_host_user`` is set,
so everything the container writes into the Hermes-created bind mounts (``<sandbox>/home`` at
``/root``, ``<sandbox>/workspace`` at ``/workspace``) lands on the host owned by uid 0, and the user
cannot delete it. Until the container is removed, a root container with its volumes can ``chown``
those trees back; once it is gone only ``sudo`` can. The handback runs after it stopped, so files a
process writes on shutdown are included.

Persistent sandbox dirs outlive their container, and root refuses some host-owned files: git stops
at "dubious ownership", ssh at "Bad owner" on ``~/.ssh/config``. So the handback records the exact
paths it changes beside the dirs (on the host, outside every mount), and the next container that
mounts them gives exactly those paths back to root before its first command. Files the user added
on the host in between keep their owner. Every walk uses ``find -P`` (no symlinks followed).
Walks with the original container's mounts prune
each mount Docker reports nested under the sandbox paths (read-only skills, credentials, caches,
``docker_volumes`` and ``docker_extra_args`` binds), so host data outside the sandbox dir is never touched.

After the handback, a root pass strips setuid/setgid bits (``chmod ug-s``) from the sandbox files
whatever their owner (a host-user-owned group-root setgid file runs with host egid 0). A container
that could write file capabilities (SETFCAP, ALL, privileged) instead gets every regular file
re-chowned to its own uid, which clears the bits and ``security.capability`` and changes no owner.
A persistent container is never removed, so it gets this strip when a session detaches from it,
before reattaching and before the stale-container sweep removes it. The strip reads the sandbox
binds from the container itself (a container shared across profiles has its creator's dirs) but
only keeps those under a sandbox root this host derives from its own Hermes root.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import stat
from contextlib import ExitStack, contextmanager
import subprocess
import sys
import time
from pathlib import Path
from typing import BinaryIO, Callable, Optional

from hermes_constants import get_default_hermes_root
from terminal_backends.environment import get_sandbox_dir
from terminal_backends.remote_common import run_capture

if sys.platform == "linux":
    import fcntl  # windows-footgun: ok — Linux only

logger = logging.getLogger(__name__)

# Bounded so a huge workspace cannot hold teardown past the atexit drain (15s). Paths are recorded
# before any chown, so a timeout mid-chown never leaves a changed path unrecorded.
_CHOWN_TIMEOUT_S = 10
HANDBACK_RECORD = ".hermes-owner-handback"
# Root runs agent-writable trees: name tools by absolute path (an image without them skips the pass)
# and reset PATH and loader env so nothing planted under /root or /workspace runs instead.
_SAFE_ENV = ["-e", "PATH=/usr/sbin:/usr/bin:/sbin:/bin", "-e", "LD_PRELOAD=", "-e", "LD_LIBRARY_PATH=", "-w", "/"]
# The throwaway gets only what find and chown need, so even a planted binary gains no host power.
_THROWAWAY_CONFINEMENT = ["--cap-drop", "ALL", "--cap-add", "CHOWN", "--cap-add", "DAC_OVERRIDE", "--cap-add", "FOWNER",
                          "--security-opt", "no-new-privileges", "--pids-limit", "64", "--label", "hermes-handback=1"]

_remapping_cache: dict[str, bool] = {}


def _daemon_remaps_users(docker_exe: str) -> bool:
    """True when container uid 0 is not host uid 0 (rootless Docker, userns-remap) or when that
    cannot be told. Chowning to the host uid there maps to a subordinate id and makes the files
    less reachable, so the handback is skipped. Cached per executable for the process."""
    if docker_exe not in _remapping_cache:
        try:
            result = run_capture([docker_exe, "info", "--format", "{{.SecurityOptions}}"], timeout=10)
            options = result.stdout.lower() if result.returncode == 0 else ""
        except (subprocess.TimeoutExpired, OSError) as e:
            logger.debug("docker info for ownership handback failed: %s", e)
            options = ""
        _remapping_cache[docker_exe] = not options.strip() or "rootless" in options or "userns" in options
    return _remapping_cache[docker_exe]


def _handback_ids(docker_exe: str) -> Optional[tuple[int, int]]:
    """Host ``(uid, gid)`` to hand sandbox files to, or ``None`` when no handback applies: the
    host is not Linux (Docker Desktop bind mounts are not root-owned on the host), Hermes itself
    runs as root, or the daemon remaps users."""
    if sys.platform != "linux" or os.geteuid() == 0:  # windows-footgun: ok — linux-gated
        return None
    return None if _daemon_remaps_users(docker_exe) else (os.geteuid(), os.getegid())  # windows-footgun: ok


def _record_path(mounts: list[tuple[str, str]]) -> Optional[Path]:
    """The record lives in the per-task sandbox dir, the parent of every Hermes bind source."""
    return Path(mounts[0][0]).parent / HANDBACK_RECORD if mounts else None


def _inspect(docker_exe: str, container_id: str) -> Optional[dict]:
    """The container's ``docker inspect`` record (its real user, image id and every mount,
    ``docker_extra_args`` binds and named volumes included), or ``None`` when Docker cannot say
    (then nothing is walked: a same-filesystem bind is invisible to ``find -xdev``)."""
    try:
        result = run_capture([docker_exe, "inspect", container_id], timeout=10)
        if result.returncode == 0:
            return json.loads(result.stdout)[0]
    except (subprocess.TimeoutExpired, OSError, ValueError, IndexError, KeyError) as e:
        logger.debug("docker inspect of %s failed: %s", container_id[:12], e)
    return None


def _runs_as_root(info: dict) -> bool:
    """The container's effective user (``--user`` from any source, else the image ``USER``) is root."""
    return ((info.get("Config") or {}).get("User") or "").split(":")[0] in ("", "root", "0")


def _may_set_file_caps(info: dict) -> bool:
    """Only a container granted SETFCAP (or privileged) can write file capabilities; the base
    args drop it. ``find`` cannot test xattrs, so then every regular file is re-chowned."""
    host = info.get("HostConfig") or {}
    return bool(host.get("Privileged")) or any(
        c.upper().removeprefix("CAP_") in ("SETFCAP", "ALL") for c in host.get("CapAdd") or [])


def _sandbox_roots() -> set[str]:
    hermes_root = get_default_hermes_root()
    roots = {os.path.realpath(d / "sandboxes" / "docker") for d in [hermes_root, *hermes_root.glob("profiles/*")]}
    roots.add(os.path.realpath(get_sandbox_dir() / "docker"))
    return roots


def _sandbox_binds(info: dict) -> list[tuple[str, str]]:
    """The container's Hermes sandbox binds (``<root>/<task>/{home,workspace}`` at ``/root`` and
    ``/workspace``) as ``(realpath, destination)``. *root* is derived on this host only, never from
    container metadata (labels and binds are settable via extra args or the image): this process's
    ``<sandbox>/docker`` or the default one of any profile of this Hermes root (shared containers)."""
    roots = _sandbox_roots()
    binds = [(os.path.realpath(m.get("Source") or "/nonexistent"), m.get("Destination")) for m in info.get("Mounts") or []
             if m.get("Type") == "bind" and m.get("Destination") in ("/root", "/workspace")]
    return [(src, dst) for src, dst in binds if os.path.isdir(src) and os.path.dirname(os.path.dirname(src)) in roots]


def _owned(owner: int) -> list[str]:
    # Device nodes and FIFOs stay root's: a host-owned block device is raw disk access.
    return ["(", "-type", "f", "-o", "-type", "d", "-o", "-type", "l", ")", "-user", str(owner), "-print0"]


def walk_argv(mounts: list[tuple[str, str]], mount_points: list[str], tail: list[str]) -> list[str]:
    """``find`` argv applying *tail* to every entry under the sandbox mounts. It never follows
    symlinks (``-P``) and prunes each mount point nested below them."""
    targets = [container for _, container in mounts]
    prune: list[str] = []
    for point in sorted({p.rstrip("/") for p in mount_points}):
        if any(point.startswith(t.rstrip("/") + "/") for t in targets):
            prune += [*(["-o"] if prune else []), "-path", re.sub(r"([][*?\\])", r"\\\1", point)]
    return ["/usr/bin/find", "-P", *targets, "-xdev", *(["(", *prune, ")", "-prune", "-o"] if prune else []), *tail]


def _walk(docker_exe: str, target: list[str], mounts: list[tuple[str, str]], info: dict, owner: int,
          deadline: float) -> Optional[list[bytes]]:
    """Entries owned by *owner*, or ``None`` when the walk failed (its output may be partial)."""
    points = [m["Destination"] for m in info.get("Mounts") or []]
    result = _docker(docker_exe, target, walk_argv(mounts, points, _owned(owner)), deadline)
    if result.returncode != 0:
        logger.debug("ownership walk exited %d: %s", result.returncode,
                     result.stderr.decode("utf-8", "replace").strip()[:500])
        return None
    return [p for p in result.stdout.split(b"\0") if p]


def _docker(docker_exe: str, target: list[str], argv: list[str], deadline: float, **kwargs):
    """Run *argv* in *target*. A timeout only kills the CLI, so a named throwaway is removed then
    instead of running on with the sandbox volumes (``-v``: an explicit ``rm`` skips what ``--rm``
    would have done, so the throwaway's own anonymous volumes go with it; the sandbox's volumes
    are still held by the sandbox container and stay)."""
    try:
        stdin = kwargs.pop("stdin", None if "input" in kwargs else subprocess.DEVNULL)
        return subprocess.run([docker_exe, *target, *argv], capture_output=True, stdin=stdin,
                              timeout=max(1.0, deadline - time.monotonic()), check=False, **kwargs)
    except subprocess.TimeoutExpired:
        if "--name" in target:
            run_capture([docker_exe, "rm", "-f", "-v", target[target.index("--name") + 1]], timeout=10)
        raise


def _chown(docker_exe: str, target: list[str], paths: list[bytes], owner: str, deadline: float) -> bool:
    result = _docker(docker_exe, target, ["/usr/bin/xargs", "-0", "-r", "/bin/chown", "-h", owner, "--"], deadline,
                     input=b"".join(p + b"\0" for p in paths))
    if result.returncode != 0:
        logger.debug("ownership chown to %s exited %d", owner, result.returncode)
    return result.returncode == 0


def _throwaway(container_id: str, info: dict, volumes: list[str]) -> list[str]:
    return ["run", "--rm", "-i", "--pull", "never", "--network", "none", "--user", "0:0", *_THROWAWAY_CONFINEMENT,
            *_SAFE_ENV, "--name", f"hermes-handback-{container_id[:12]}-{secrets.token_hex(4)}",
            *volumes, "--entrypoint", "", info["Image"]]


# Re-chown each regular file to its own uid, one walk per distinct owner (uids read once; busybox
# find has no -printf, and stat sits in /usr/bin on some images and /bin on others).
_SAME_OWNER_CHOWN = ('uids=$("$@" -type f -exec stat -c %u -- {} +) || exit; '
                     'for u in $(printf "%s\\n" "$uids" | sort -u); do "$@" -type f -user "$u" -exec chown -h "$u" {} + '
                     '|| exit; done')
_strip_warned: set[str] = set()


def strip_sandbox_privileges(docker_exe: str, container_id: str, info: Optional[dict] = None) -> None:
    """Strip setuid/setgid bits (and file caps, when the container could set them) from the root
    container's existing sandbox binds in ONE throwaway that mounts only those dirs: owners stay,
    so a running container's git/ssh checks keep passing, and a path swapped mid-walk can only
    lead to sandbox files, never other host data. ``--mount`` refuses a missing source instead
    of creating it root-owned. A pass that cannot run warns once per sandbox dir."""
    if info is None:
        info = _inspect(docker_exe, container_id) if _handback_ids(docker_exe) else None
    if not (mounts := _sandbox_binds(info) if info and _runs_as_root(info) else []):
        return
    target = _throwaway(container_id, info, [a for src, dst in mounts
                                             for a in ("--mount", f"type=bind,src={src},dst={dst}")])
    # Only the sandbox dirs are mounted, so PATH (reset to system dirs) finds the image's own tools.
    # Live-only mounts don't cover the underlying sandbox files in this throwaway.
    walk = ["find", *walk_argv(mounts, [], [])[1:]]
    argv = (["/bin/sh", "-c", _SAME_OWNER_CHOWN, "sh", *walk] if _may_set_file_caps(info)
            else [*walk, "-type", "f", "-perm", "/6000", "-exec", "chmod", "ug-s", "{}", "+"])
    try:
        result = _docker(docker_exe, target, argv, time.monotonic() + _CHOWN_TIMEOUT_S)
        error = result.returncode and f"exit {result.returncode}: {result.stderr.decode('utf-8', 'replace')[:300]}"
    except (subprocess.TimeoutExpired, OSError) as e:
        error = str(e)
    if error:
        where = os.path.dirname(mounts[0][0])
        (logger.debug if where in _strip_warned else logger.warning)(
            "Could not strip setuid/setgid bits and file capabilities from Docker sandbox %s (%s); "
            "files there may still run with elevated rights on the host", where, error.strip())
        _strip_warned.add(where)


@contextmanager
def _ownership_lock(directory: Path):
    # The record itself is unlinked by reclaim. Lock its stable, host-only parent instead.
    if sys.platform != "linux":
        yield
        return
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def hand_back_sandbox_files(docker_exe: str, container_id: str, mounts: list[tuple[str, str]]) -> None:
    """After a root container has stopped (so nothing writes any more) and before it is removed:
    give its root-owned sandbox files (``mounts`` are ``(host_dir, container_path)``) to the host
    user from a throwaway container of the same local image with the same volumes, and record
    which, then strip what is left (the handback chown already cleared the bits it touched); each
    step has its own time budget. The paths are recorded before any of them changes owner, so a
    timeout mid-chown still leaves a complete record. Best-effort: a gone container, an image
    without ``find`` or a timeout logs at debug."""
    record = _record_path(mounts)
    ids = _handback_ids(docker_exe) if record else None
    info = _inspect(docker_exe, container_id) if ids else None
    if not record or not ids or not info or not _runs_as_root(info):
        return
    target = _throwaway(container_id, info, ["--volumes-from", container_id])
    try:
        with _ownership_lock(record.parent):
            deadline = time.monotonic() + _CHOWN_TIMEOUT_S
            if paths := _walk(docker_exe, target, mounts, info, 0, deadline):
                known = set(record.read_bytes().split(b"\0")) if record.is_file() else set()
                with record.open("ab") as fh:  # append: an unreclaimed earlier record still applies
                    fh.write(b"".join(p + b"\0" for p in paths if p not in known))
                _chown(docker_exe, target, paths, f"{ids[0]}:{ids[1]}", deadline)
    except (subprocess.TimeoutExpired, OSError, KeyError) as e:
        logger.debug("ownership handback of %s failed: %s", container_id[:12], e)
    strip_sandbox_privileges(docker_exe, container_id, info)


def open_sandbox_media(host_path: str, find_docker: Callable[[], str | None]) -> BinaryIO | None:
    """Pin an attachment before a new root container can reclaim it.

    Another send (or teardown) may already have handed this file back, so test
    readability under the lock, and don't run Docker for readable files. A readable
    file is pinned too: the container can relink its own mounts after validation.
    """
    if sys.platform != "linux":
        return None
    path = Path(host_path)
    for mount in path.parents:
        if mount.name not in ("workspace", "home") or mount.parent.parent.name != "docker":
            continue
        if str(mount.parent.parent) not in _sandbox_roots():
            continue
        with _ownership_lock(mount.parent):
            if os.access(path, os.R_OK):
                return _open_regular(path)
        break
    else:
        if os.access(path, os.R_OK):
            return _open_regular(path)
    if docker_exe := find_docker():
        return _hand_back_media_file(docker_exe, host_path)
    return None


def _open_parent(path: Path, stack: ExitStack) -> int | None:
    parent = None
    for part in path.parts[:-1]:
        parent = os.open(part, os.O_PATH | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        stack.callback(os.close, parent)
    return parent


# Unused here: a gateway started before an update still imports it by name to stage an attachment.
def regular_file_in_place(host_path: str) -> bool:
    """Whether ``host_path`` is still a regular file reached without following any link."""
    path = Path(host_path)
    try:
        with ExitStack() as stack:
            parent = _open_parent(path, stack)
            return stat.S_ISREG(os.stat(path.name, dir_fd=parent, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _open_regular(path: Path) -> BinaryIO | None:
    # The live container can still replace entries. Don't follow links or block on a FIFO.
    with ExitStack() as stack:
        parent = _open_parent(path, stack)
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None
        return os.fdopen(fd, "rb")


def _hand_back_media_file(docker_exe: str, host_path: str) -> BinaryIO | None:
    ids = _handback_ids(docker_exe)
    listing = run_capture([docker_exe, "ps", "-q", "--filter", "label=hermes-agent=1"], timeout=10) if ids else None
    for container_id in (listing.stdout.split() if listing and listing.returncode == 0 else []):
        info = _inspect(docker_exe, container_id)
        if not ids or not info or not _runs_as_root(info):
            continue
        mounts = _sandbox_binds(info)
        nested = [m["Destination"].rstrip("/") for m in info.get("Mounts") or []]
        for src, dst in mounts:
            if os.path.commonpath([src, host_path]) != src or host_path == src:
                continue
            inner = f"{dst}/{os.path.relpath(host_path, src)}"
            if any(p != dst and (inner + "/").startswith(p + "/") for p in nested):
                return None  # another mount covers it in the container: not this sandbox file
            argv = ["/usr/bin/find", "-P", inner, "-maxdepth", "0", "-type", "f", "-user", "0",
                    "-exec", "/bin/chown", "-h", f"{ids[0]}:{ids[1]}", "{}", "+", "-print0"]
            with _ownership_lock(Path(src).parent):
                path = Path(host_path)
                if not os.access(path, os.R_OK):
                    with (Path(src).parent / HANDBACK_RECORD).open("ab") as fh:
                        fh.write(inner.encode() + b"\0")
                    result = _docker(docker_exe, ["exec", "-i", "-u", "0:0", *_SAFE_ENV, container_id], argv,
                                     time.monotonic() + _CHOWN_TIMEOUT_S)
                    if result.returncode or not result.stdout:
                        return None
                return _open_regular(path)
    return None


def reclaim_sandbox_files(docker_exe: str, container_id: str, mounts: list[tuple[str, str]]) -> None:
    """After a container mounts sandbox dirs an earlier teardown handed back: when it runs as root,
    return the recorded paths to root (so git/ssh ownership checks pass again), then drop the
    record. A container running as any other user keeps the handed-back owner and just drops the
    record. Only recorded paths a fresh no-symlink walk of this container's sandbox mounts still
    finds (outside every nested mount) are touched, so a symlinked directory or a real host dir now
    bound inside is never chowned. A failed walk or chown keeps the record for the next container."""
    record = _record_path(mounts)
    if record is None or not record.parent.is_dir():
        return
    try:
        with _ownership_lock(record.parent):
            _reclaim_record(docker_exe, container_id, mounts, record)
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.debug("ownership reclaim in %s failed: %s", container_id[:12], e)


def _reclaim_record(docker_exe: str, container_id: str, mounts: list[tuple[str, str]], record: Path) -> None:
    if not record.is_file():
        return
    info = _inspect(docker_exe, container_id) if sys.platform == "linux" else {}
    if info is None:
        return
    if not info or not _runs_as_root(info):
        record.unlink(missing_ok=True)
        return
    target = ["exec", "-i", "-u", "0:0", *_SAFE_ENV, container_id]
    deadline = time.monotonic() + _CHOWN_TIMEOUT_S
    recorded = set(record.read_bytes().split(b"\0"))
    owned = _walk(docker_exe, target, mounts, info, os.geteuid(), deadline)  # windows-footgun: ok — linux-gated
    paths = [p for p in owned or [] if p in recorded]
    if owned is None or (paths and not _chown(docker_exe, target, paths, "0:0", deadline)):
        return
    record.unlink(missing_ok=True)
