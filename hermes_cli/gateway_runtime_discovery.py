"""Bounded local-control discovery without diagnostic fallback or mutation (the one exception: an
upgraded same-owner ``gateway.lock`` is narrowed to 0600, see :func:`_private_lock`)."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import shlex
import socket
import stat
import sys
from typing import Literal
import time


class DiscoveryError(ValueError):
    def __init__(self, reason: str, detail: str | None = None, fix: str | None = None):
        # The stable code callers match on stays in ``reason``; ``detail`` is what the user reads,
        # ending in the shell command that repairs the node (``fix``) when there is one.
        self.reason, self.cause, self.fix = reason, detail, fix
        self.detail = f"{detail}; {fix}" if detail and fix else detail
        super().__init__(f"{reason}: {self.detail}" if self.detail else reason)

    def bounded_detail(self, limit: int) -> str | None:
        """``detail`` within ``limit`` characters, never with a cut-off command: a repair command
        that does not fit is dropped with a notice, and an overlong description is cut visibly."""
        if self.detail is None or len(self.detail) <= limit:
            return self.detail
        notice = "; repair command omitted (path too long to print)" if self.fix else ""
        room, marker, cause = limit - len(notice), "… [truncated]", self.cause or ""
        cause = cause if len(cause) <= room else cause[:room - len(marker)] + marker
        return cause + notice


def _may_have_access_acl(path: Path) -> bool:
    """A Linux POSIX access ACL is present, or its absence cannot be established. Python has no
    os.listxattr on macOS (whose chmod +a ACLs are separate); mode bits stay the policy there."""
    if not hasattr(os, "listxattr"):
        return False
    try:
        return "system.posix_acl_access" in os.listxattr(path, follow_symlinks=False)
    except OSError as exc:
        if exc.errno in {errno.ENOTSUP, errno.EOPNOTSUPP}:
            return False  # filesystem without xattrs cannot carry an ACL
        return True


def home_mode_unsafe(node: os.stat_result, path: Path) -> bool:
    """The profile home keeps the operator's mode (main's home policy: symlinked homes,
    HERMES_HOME_MODE 0701/0750). Only write by another user lets them swap the socket; read/search
    bits grant nothing against our 0600 socket, and group-write is harmless when the group is the
    owner's private group (the umask-002 user-private-group default). What we create stays 0700."""
    mode = stat.S_IMODE(node.st_mode)
    if mode & 0o002:
        return True
    if not mode & 0o020:
        return False
    # With an access ACL the group bits are the mask: a named user (setfacl u:other:rwx) may
    # hold write even though the owning group is private.
    if _may_have_access_acl(path):
        return True
    # ``gr_mem`` never lists accounts whose PRIMARY gid is the group, so privacy also needs the
    # passwd scan; membership we cannot establish is treated as shared.
    try:
        import grp
        import pwd
        user, group = pwd.getpwuid(node.st_uid), grp.getgrgid(node.st_gid)
        primary_members = {p.pw_uid for p in pwd.getpwall() if p.pw_gid == group.gr_gid}
    except (ImportError, KeyError, OSError):
        return True
    return not (group.gr_gid == user.pw_gid and group.gr_name == user.pw_name
                and set(group.gr_mem) <= {user.pw_name} and primary_members <= {node.st_uid})


def _mode_is_private(path: Path, mode: int) -> bool:
    """Whether *mode* keeps *path* owner-only, allowing a mount that cannot represent POSIX modes.

    On fuseblk-family filesystems every inode reports the mount's fixed mode and chmod is a no-op,
    so requiring 0600 would make the gateway permanently inaccessible. There, group/other write is
    the bit that matters (a unix-socket connect and a directory-entry replacement both need it);
    read/execute grant nothing, and the uid/type/peer-credential checks stay the real boundary."""
    if not mode & 0o077:
        return True
    if mode & 0o022:
        return False
    from gateway.runtime_ownership import fs_mode_bits_are_unownable
    return fs_mode_bits_are_unownable(path)


def _private_node(path: Path, *, kind: str, home: bool = False) -> os.stat_result:
    node = path.lstat()
    predicates = {"socket": stat.S_ISSOCK, "file": stat.S_ISREG, "directory": stat.S_ISDIR}
    if not predicates[kind](node.st_mode):
        raise DiscoveryError(
            "unsafe_control_path",
            f"{path} is {stat.filemode(node.st_mode)}, expected {kind}",
        )
    expected_uid = os.getuid()  # windows-footgun: ok — POSIX socket path only
    if node.st_uid != expected_uid:  # windows-footgun: ok — POSIX socket path only
        raise DiscoveryError(
            "unsafe_control_path",
            f"{path} is owned by uid {node.st_uid}, expected uid {expected_uid} (gateway user); "
            "chown it to the gateway user",
        )
    mode = stat.S_IMODE(node.st_mode)
    if home and home_mode_unsafe(node, path):
        raise DiscoveryError("unsafe_control_permissions", f"{path} has mode {mode:04o}, writable by another user",
                             f"chmod go-w {shlex.quote(str(path))}")
    if not home and not _mode_is_private(path, mode):
        raise _open_mode(path, mode, 0o700 if kind == "directory" else 0o600)
    return node


def _open_mode(path: Path, mode: int, expected: int) -> DiscoveryError:
    return DiscoveryError("unsafe_control_permissions", f"{path} has mode {mode:04o}, expected {expected:04o}",
                          f"chmod {expected:o} {shlex.quote(str(path))}")


def socket_peer_uid(sock: socket.socket) -> int | None:
    """Kernel-reported uid of the process on the other end of a connected AF_UNIX socket
    (SO_PEERCRED on Linux, getpeereid on macOS); None where neither exists."""
    if hasattr(socket, "SO_PEERCRED"):
        import struct
        return struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]
    if sys.platform != "darwin":
        return None
    import ctypes
    uid, gid = ctypes.c_uint(), ctypes.c_uint()
    getpeereid = ctypes.CDLL(None, use_errno=True).getpeereid
    getpeereid.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)]
    getpeereid.restype = ctypes.c_int
    if getpeereid(sock.fileno(), ctypes.byref(uid), ctypes.byref(gid)) != 0:
        raise OSError(ctypes.get_errno(), "getpeereid failed")
    return uid.value


def login_session_uid(pid: int) -> int | None:
    """The OS user who logged in to the session process *pid* runs in, or None when unknown (Linux only).

    ``su`` and ``sudo`` change the user but not the login: the kernel keeps its uid."""
    if sys.platform != "linux" or pid <= 0:
        return None
    try:
        uid = int(Path(f"/proc/{pid}/loginuid").read_text(encoding="ascii"))
    except (OSError, ValueError):
        return None
    return uid if uid != 0xFFFFFFFF else None  # "not set"


def socket_peer_login_uid(sock: socket.socket) -> int | None:
    """:func:`login_session_uid` of the process on the other end of a connected AF_UNIX socket, which the
    kernel names (SO_PEERCRED), not the peer itself."""
    if sys.platform != "linux":
        return None
    import struct
    try:
        pid = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]
    except OSError:
        return None
    return login_session_uid(pid)


def connect_private(home: Path, timeout: float) -> socket.socket:
    """Connected control socket for *home* whose listener runs as this user (caller closes it).
    The path is validated by lstat first, but connect() follows a symlink swapped in afterwards,
    so the listening process itself is authenticated. Platforms without a peer-credential API
    (neither SO_PEERCRED nor getpeereid) fall back to the path checks alone."""
    path = resolve_private_socket_path(home)
    peer = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        peer.settimeout(timeout)
        peer.connect(str(path))
        uid = socket_peer_uid(peer)
        if uid is not None and uid != os.getuid():  # windows-footgun: ok — POSIX socket peer only
            raise DiscoveryError("unsafe_control_peer")
        return peer
    except BaseException:
        peer.close()
        raise


def resolve_private_socket_path(home: Path) -> Path:
    """Validated control socket for ``home``: the direct socket when it is a private socket this user
    owns; the validated pointer's target when the direct node is absent or is an owned socket with
    group/other access. Any other direct-node failure raises."""
    _private_node(home, kind="directory", home=True)
    direct = home / "gateway.sock"
    if os.path.lexists(direct):
        try:
            _private_node(direct, kind="socket")
        except DiscoveryError as exc:
            if exc.reason != "unsafe_control_permissions":
                raise
            # A mount can leave an owned, unprivate inode that cannot be removed.
            # Only the fully validated private pointer may replace that path.
            try:
                return _pointer_socket_path(home)
            except (OSError, ValueError):
                raise exc from None
        return direct
    return _pointer_socket_path(home)


def _pointer_socket_path(home: Path) -> Path:
    pointer = home / "gateway.sock.path"
    # Reject non-regular metadata before a FIFO can wait for a writer.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK  # windows-footgun: ok — POSIX socket discovery only
    with os.fdopen(os.open(pointer, flags), "rb") as stream:  # windows-footgun: ok — binary POSIX descriptor
        metadata = os.fstat(stream.fileno())
        if (not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid()  # windows-footgun: ok — POSIX pointer only
                or not _mode_is_private(pointer, stat.S_IMODE(metadata.st_mode))):
            raise DiscoveryError("unsafe_control_pointer")
        data = stream.read(4097)
    if len(data) > 4096:
        raise DiscoveryError("invalid_control_pointer")
    target = Path(data.decode("utf-8").strip())
    if not target.is_absolute():
        raise DiscoveryError("invalid_control_pointer")
    from gateway.control_socket import _home_hash
    # The owner may have a different TMPDIR (notably launchd/native apps).
    # Authenticate its private pointer and profile-specific directory, not our
    # process-local temporary-root preference.
    if target.name != "control.sock" or target.parent.name != f"hermes-gw-{_home_hash(home)}":
        raise DiscoveryError("invalid_control_pointer")
    _private_node(target.parent, kind="directory")
    _private_node(target, kind="socket")
    return target


def query_identify(home: Path, *, timeout: float) -> dict:
    """Unlike diagnostic queries, retain timeout/access/protocol failures."""
    if os.name == "nt":
        from gateway.runtime_bootstrap_windows import query_runtime_control
        return _identify_response(query_runtime_control(
            home, b'{"protocol":1,"verb":"identify","id":1}\n', timeout))
    deadline = time.monotonic() + timeout
    request = b'{"protocol":1,"verb":"identify","id":1}\n'
    with connect_private(home, timeout) as client:
        budget = deadline - time.monotonic()
        if budget <= 0:
            raise TimeoutError
        client.settimeout(budget)
        client.sendall(request)
        data = bytearray()
        while b"\n" not in data:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            client.settimeout(remaining)
            chunk = client.recv(min(65536, 524289 - len(data)))
            if not chunk:
                raise DiscoveryError("incomplete_control_response")
            data.extend(chunk)
            if len(data) > 524288:
                raise DiscoveryError("oversized_control_response")
    return _identify_response(bytes(data))


def _identify_response(data: bytes) -> dict:
    response = json.loads(data.split(b"\n", 1)[0])
    if (not isinstance(response, dict) or response.get("ok") is not True
            or response.get("protocol") != 1 or response.get("id") != 1
            or not isinstance(response.get("result"), dict)):
        raise DiscoveryError("invalid_control_response")
    return response["result"]


def _private_lock(lock: Path, *, repair: bool | None = None) -> None:
    """Validate ``gateway.lock``; narrow an upgraded same-owner lock to 0600 first.

    Main created the inode with ``open(path, "a+")`` under the umask (0644), and lock inodes are
    never replaced, so without this an upgraded home reads ``inaccessible`` forever and nothing
    auto-starts its owner. Only the mode is touched, only on a regular single-link inode this user
    owns, through a NOFOLLOW descriptor; a foreign or non-regular node still raises. Without *repair*
    (``gateway_lock_repair.decided``: the request's held decision, else the one for the lock's home)
    nothing is narrowed: it raises."""
    from hermes_cli.gateway_lock_repair import decided
    repair = decided(lock.parent, repair)
    try:
        _private_node(lock, kind="file")
    except DiscoveryError as exc:
        if exc.reason != "unsafe_control_permissions" or not repair:
            raise
        from gateway.runtime_ownership import tighten_lock_mode
        fd = os.open(lock, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)  # windows-footgun: ok — POSIX lock only
        try:
            tighten_lock_mode(fd)
        finally:
            os.close(fd)
        _private_node(lock, kind="file")


def missing_owner_state(home: Path, *, repair: bool | None = None) -> Literal["starting", "absent", "inaccessible"]:
    """A reservation before PID/control publication already excludes a new owner. *repair*: as for
    :func:`_private_lock`, decided for *home* when not passed."""
    from gateway.status import _is_gateway_runtime_lock_active_strict
    from hermes_cli.gateway_lock_repair import decided
    repair = decided(home, repair)
    lock = home / "gateway.lock"
    try:
        if os.name != "nt":
            _private_lock(lock, repair=repair)
        return "starting" if _is_gateway_runtime_lock_active_strict(lock) else "absent"
    except FileNotFoundError:
        return "absent"
    except (OSError, RuntimeError, DiscoveryError):
        return "inaccessible"
