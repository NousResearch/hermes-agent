"""Gateway control socket — the gateway-owned local coordination surface: a local-only socket answering
versioned JSON verbs (``identify``, ``status``, ``resolve-profile``, ``session-ticket``, ...). A connectable socket with a well-formed ``identify``
answer IS liveness — no PID-reuse heuristics. Never a TCP port: filesystem/pipe ACLs are the auth
boundary. POSIX: ``$HERMES_HOME/gateway.sock`` (or a temp-dir socket + ``gateway.sock.path`` pointer
file when the home path exceeds ``sun_path`` or its filesystem refuses sockets); Windows: named pipe ``\\\\.\\pipe\\hermes-gateway-<hash>``.
Wire contract: ONE request per connection — one JSON line in, one out, then the server closes.
Consumers PREFER the socket and fall back to the state-file/scan layer when it doesn't answer.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import inspect
import json
import logging
import os
import re
import shlex
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from gateway.control_dispatch import ControlRequestDispatcher

logger = logging.getLogger(__name__)

CONTROL_PROTOCOL_VERSION = 1
_SOCKET_FILENAME = "gateway.sock"
_POINTER_FILENAME = "gateway.sock.path"
_IS_WINDOWS = sys.platform == "win32"
_MAX_UNIX_PATH = 100  # sun_path limit is 104 on macOS/BSD, 108 on Linux; margin for the NUL
# Single-line JSON in/out; bounded so a misbehaving peer can't balloon memory.
_MAX_REQUEST_BYTES = 64 * 1024
_MAX_RESPONSE_BYTES = 512 * 1024
_DEFAULT_CLIENT_TIMEOUT = 2.0
# The client checks who listens before it sends; the server waits only the time above for a request.
_LISTENER_CHECK_SECONDS = _DEFAULT_CLIENT_TIMEOUT - 0.2
# Store allows the handler's loop wait plus a round trip. Other updaters have shorter
# whole-helper deadlines for their sequential calls and retain the usual client timeout.
UPDATE_PAUSE_HANDLER_WAIT_SECONDS = 5.0
UPDATE_PAUSE_CLIENT_TIMEOUT = UPDATE_PAUSE_HANDLER_WAIT_SECONDS + _DEFAULT_CLIENT_TIMEOUT
# What a filesystem that cannot host a private AF_UNIX node answers: a Docker Desktop (virtiofs) bind mount
# refuses the socket, and an inode a previous container left there can be neither stat'ed nor
# removed from inside (#123761). ``_bind_posix`` also raises EOPNOTSUPP itself when the bound socket
# stays group/other-accessible or a stale socket refuses unlink (EINVAL) (#142743).
# Not EADDRINUSE: a live sibling must keep failing loudly.
_SOCKET_UNSUPPORTED_ERRNOS = frozenset({errno.EOPNOTSUPP, errno.ENOTSUP})


def _home_hash(home: Path) -> str:
    return hashlib.sha256(os.path.normcase(str(Path(home).expanduser().resolve(strict=False))).encode("utf-8")).hexdigest()[:16]


def windows_pipe_name(home: Path) -> str:
    """Per-HERMES_HOME named pipe path (Windows transport)."""
    return rf"\\.\pipe\hermes-gateway-{_home_hash(home)}"


def _fits_sun_path(path: Path) -> bool:
    return len(str(path).encode("utf-8")) <= _MAX_UNIX_PATH


def _private_runtime_dir() -> Optional[Path]:
    """``$XDG_RUNTIME_DIR`` when it is what the spec promises: an absolute directory owned by this
    user with no group/other access. Other users cannot pre-create names inside it."""
    raw = os.environ.get("XDG_RUNTIME_DIR", "")
    if _IS_WINDOWS or not raw or not os.path.isabs(raw):
        return None
    with contextlib.suppress(OSError):
        if _private_directory(Path(raw)):
            return Path(raw)
    return None


def _fallback_socket_path(home: Path) -> Path:
    """Short path for homes whose direct socket path exceeds sun_path: the private
    ``$XDG_RUNTIME_DIR`` first, then ``tempfile.gettempdir()`` and ``/tmp`` (POSIX); if nothing fits
    the first candidate is returned anyway. A squatted shared-temp name is handled at bind time
    (``_squat_proof_fallback``)."""
    name = f"hermes-gw-{_home_hash(home)}/control.sock"
    runtime = _private_runtime_dir()
    candidates = ([runtime / name] if runtime else []) + [Path(tempfile.gettempdir()) / name] + (
        [] if _IS_WINDOWS else [Path("/tmp") / name])  # no-tmp: ok — AF_UNIX 104-byte path limit needs the short /tmp candidate
    return next((c for c in candidates if _fits_sun_path(c)), candidates[0])


def _private_directory(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077  # windows-footgun: ok — POSIX only


def _nothing_listens_at(path: Path) -> bool:
    """A dead socket refuses connect() (or is ENOENT when hidden); a live listener accepts it."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        try:
            probe.connect(str(path))
        except (ConnectionRefusedError, FileNotFoundError):
            return True
        except OSError:
            return False
    return False


def _squat_proof_fallback(bind_path: Path) -> Path:
    """Same ``hermes-gw-<hash>/control.sock`` leaf (what clients authenticate through the private
    pointer), under a fresh ``mkdtemp`` root no other user can predict or pre-create."""
    root = Path(tempfile.mkdtemp(prefix="hgw-", dir=bind_path.parent.parent))
    path = root / bind_path.parent.name / bind_path.name
    if not _fits_sun_path(path):
        root.rmdir()
        raise PermissionError("fallback control directory is squatted and no private path fits sun_path")
    path.parent.mkdir(mode=0o700)
    return path


def _publish_pointer(pointer_file: Path, bind_path: Path) -> None:
    """Replace ``pointer_file`` with one naming ``bind_path``, atomically: the listener is already
    accepting, so a client polling for it may read the pointer at any instant, and an empty or
    partial pointer is ``invalid_control_pointer`` to it, a refusal rather than "still starting".
    The fresh mkstemp inode is 0600 and the rename replaces a symlink rather than following it,
    which also heals an older gateway's leftover 0644 pointer."""
    fd, tmp = tempfile.mkstemp(prefix=f".{pointer_file.name}.", dir=pointer_file.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as pointer:
            pointer.write(str(bind_path))
        os.replace(tmp, pointer_file)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def resolve_server_socket_path(home: Path) -> tuple[Path, Optional[Path]]:
    """Return ``(bind_path, pointer_file)``; pointer_file is set only for the temp-dir fallback."""
    direct = Path(home) / _SOCKET_FILENAME
    return (direct, None) if _fits_sun_path(direct) else (_fallback_socket_path(home), Path(home) / _POINTER_FILENAME)


def resolve_client_socket_path(home: Path) -> Optional[Path]:
    """Candidate socket path a client should connect to for ``home``, or None. On POSIX an unprivate
    direct socket yields a validated private pointer's target when there is one, else the direct
    path itself. Path discovery only: it does not authenticate the listener."""
    direct = Path(home) / _SOCKET_FILENAME
    with contextlib.suppress(OSError):  # an un-stat-able stale inode (#123761) is absent, not an error
        if direct.exists():
            if not _IS_WINDOWS and direct.lstat().st_mode & 0o077:
                # A shared mount can retain the unusable direct inode after fallback. Without a valid
                # pointer, keep answering with the direct path: a "no gateway" answer would let
                # lifecycle guards skip the live-work check of an older gateway still serving there.
                from hermes_cli.gateway_runtime_discovery import resolve_private_socket_path
                with contextlib.suppress(OSError, ValueError):
                    return resolve_private_socket_path(Path(home).resolve())
            return direct
    with contextlib.suppress(OSError):
        pointer = Path(home) / _POINTER_FILENAME
        target = pointer.read_text(encoding="utf-8-sig").strip() if pointer.is_file() else ""
        if target and Path(target).exists():
            return Path(target)
    return None


def _detect_supervisor() -> str:
    """Supervisor kind for THIS process from its own launch env (not inferred outside-in).

    Unlike the outside-in `_detect_supervisor_for_pid` scan, this answers from the process's own launch
    context — which is exactly the provenance the 92091 design wants declared rather than inferred. See
    #92091.
    """
    env = os.environ
    if env.get("INVOCATION_ID"):
        return "systemd"
    from gateway.restart import launchd_job_label
    if sys.platform == "darwin" and (launchd_job_label(env) or env.get("LAUNCHD_SOCKET")):
        return "launchd"
    if env.get("HERMES_DESKTOP_MANAGED"):
        return "desktop"
    return "external" if "--external-supervisor" in sys.argv else "manual"


def _structured_login_subject(value: str) -> bool:
    """Whether ``value`` is ``authenticated_subject``'s namespaced login form
    ``auth:v1:[provider, issuer, user]`` (gateway.session_identity) — the only identity
    a same-user peer may forward a ticket for. Bare labels (``admin``, ``uid:501``) fail:
    they can collide with another stored owner representation."""
    from gateway.session_identity import parse_authenticated_subject
    return parse_authenticated_subject(value) is not None


def launch_supervisor(identity: dict[str, Any]) -> Optional[str]:
    """What launched the gateway behind an ``identify`` answer (``manual``, ``desktop``, ``systemd``, ...).

    The session runtime protocol folds ``manual`` and ``desktop`` into ``supervisor: "none"``, so the
    launch value rides in ``launch_supervisor``. A gateway that predates that field and answers
    ``"none"`` is ambiguous: None (unknown), never ``manual``.
    """
    for key in ("launch_supervisor", "supervisor"):
        value = identity.get(key)
        if isinstance(value, str) and value and value != "none":
            return value
    return None


def build_identify_payload() -> dict[str, Any]:
    """Default ``identify`` answer, built from gateway.status primitives."""
    from gateway.status import _build_pid_record, _get_code_identity_fields, _profile_label_for_home, read_runtime_status
    record = _build_pid_record()
    supervisor = _detect_supervisor()
    payload: dict[str, Any] = {
        "protocol": CONTROL_PROTOCOL_VERSION,
        **{k: record.get(k) for k in ("kind", "pid", "start_time", "hermes_home")},
        "profile": _profile_label_for_home(record.get("hermes_home") or ""),
        "supervisor": supervisor, "launch_supervisor": supervisor, **_get_code_identity_fields()}
    from gateway.run_sessions_only import identity_fields
    payload.update(identity_fields())  # ``sessions_only: true`` only on such a gateway
    with contextlib.suppress(Exception):
        # served_profiles (multiplex mode) is stamped into runtime status by the runner.
        served = (read_runtime_status() or {}).get("served_profiles")
        if isinstance(served, list) and served:
            payload["served_profiles"] = served
    return payload


def _parse_status_portal_param(params: Optional[dict[str, Any]]) -> bool:
    if params is None:
        return False
    if not isinstance(params, dict):
        raise ValueError("status params must be a JSON object")
    portal = params.get("portal", False)
    if not isinstance(portal, bool):
        raise ValueError("portal must be a boolean")
    return portal


def _read_peer_access() -> int:
    try:
        from hermes_cli.dashboard_auth.peer_pass import peer_access_contract
        return peer_access_contract()
    except (ImportError, OSError, RuntimeError, ValueError):
        return 0


def _read_configured_platforms() -> Optional[set[str]]:
    try:
        from hermes_cli.web_server_gateway import _load_configured_gateway_platforms
        return _load_configured_gateway_platforms()
    except (ImportError, OSError, RuntimeError, ValueError):
        return None


def _build_portal_status_fields(runtime: dict[str, Any]) -> dict[str, Any]:
    """Derived, publicly projected status fields matching an unverified ``/api/status`` response."""
    from gateway.status import (
        derive_gateway_busy, derive_gateway_drainable, normalize_updated_at, parse_active_agents,
    )
    from gateway.status_report.public import (
        merge_profile_gateway_platforms, project_gateway_platforms, public_exit_reason, public_platform_entry,
    )
    from hermes_cli.isolated_scope import scope_to_launch_profile
    from hermes_cli.web_server_gateway import _collect_profile_gateway_topology_cached
    from hermes_cli.web_server_lifecycle import _resolve_restart_drain_timeout

    gateway_state = runtime.get("gateway_state")
    active_agents = parse_active_agents(runtime.get("active_agents", 0))
    exit_reason = None if gateway_state == "stopped" else public_exit_reason(
        runtime.get("exit_reason"), state=gateway_state)
    topology = _collect_profile_gateway_topology_cached()
    raw_platforms = runtime.get("platforms")
    projected = project_gateway_platforms(
        raw_platforms if isinstance(raw_platforms, dict) else {},
        _read_configured_platforms(), gateway_state not in {"stopped", "startup_failed"}, gateway_state,
    )
    merged = merge_profile_gateway_platforms(projected, topology.get("profile_platforms") or {})
    return {
        "active_agents": active_agents,
        "updated_at": normalize_updated_at(runtime.get("updated_at")),
        "gateway_exit_reason": exit_reason,
        "gateway_busy": derive_gateway_busy(
            gateway_running=True, gateway_state=gateway_state, active_agents=active_agents),
        "gateway_drainable": derive_gateway_drainable(gateway_running=True, gateway_state=gateway_state),
        "restart_drain_timeout": _resolve_restart_drain_timeout(),
        "profiles": scope_to_launch_profile(topology.get("profiles") or []),
        "peer_access": _read_peer_access(),
        "gateway_platforms": {key: public_platform_entry(value) for key, value in merged.items()},
    }


def build_status_payload(params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Default ``status`` answer — current runtime status, answered live.

    Pass ``{"portal": True}`` to append the derived, publicly projected fields shared with
    ``/api/status``; omitting ``params`` or passing ``{"portal": False}`` preserves the exact
    legacy payload shape with no extra keys or lazy dashboard imports.
    """
    from gateway.status import read_runtime_status
    from gateway.run_sessions_only import identity_fields
    portal = _parse_status_portal_param(params)
    runtime = read_runtime_status() or {}
    payload = {**runtime, "protocol": CONTROL_PROTOCOL_VERSION,
               "answered_at": time.time(), "answering_pid": os.getpid(), **identity_fields()}
    return {**payload, **_build_portal_status_fields(runtime)} if portal else payload


class PeerSubject(str):
    """An authenticated peer's subject, with the OS user whose login session its process runs in as the
    kernel reports it (``socket_peer_login_uid``), None when unknown."""

    login_uid: Optional[int] = None


class GatewayControlServer:
    """Gateway-owned control socket server (identify/status, v1): ``start()`` after the PID-file claim,
    ``stop()`` on shutdown. ``start()`` reports a bind failure as False and the gateway bootstrap
    treats that as fatal: local clients attach only with tickets minted on this listener."""

    def __init__(self, home: Optional[Path] = None, *,
                 verb_handlers: Optional[dict[str, Callable[..., dict[str, Any]]]] = None) -> None:
        if home is None:
            from gateway.status import _get_process_hermes_home
            home = _get_process_hermes_home()
        # The real directory, as clients canonicalize it: the peer check below refuses any
        # symlinked component, so an unresolved symlinked ~/.hermes would never mint tickets.
        self._home = Path(home).resolve()
        self.ticket_store = None
        # ``resolve-profile`` (gateway.control_resolve); None keeps the unknown-verb answer.
        self.resolve_handler: Optional[Callable[[dict, Path], dict[str, Any]]] = None
        self.private_handlers = {}
        self._server: Optional[asyncio.AbstractServer] = None
        self._pipe_server: Any = None  # Windows proactor pipe server
        self._request_dispatch: ControlRequestDispatcher | None = None
        self._bind_path: Optional[Path] = None
        self._pointer_file: Optional[Path] = None
        self._fallback_root: Optional[Path] = None  # mkdtemp root created for a squatted fallback
        self._file_identities = {}
        self._handlers: dict[str, Callable[..., dict[str, Any]]] = {
            "identify": build_identify_payload, "status": build_status_payload, **(verb_handlers or {})}

    async def start(self) -> bool:
        """Bind and start serving. Returns True on success, False otherwise."""
        try:
            # Build one default ``identify`` answer before accepting. A fresh process's first answer
            # pays every lazy cost (the code-identity git walk, the first psutil process probe),
            # which a loaded host stretches past a client's identify deadline; warm, it takes
            # milliseconds. It also pins the code identity the gateway booted with, not a checkout
            # an update swapped in before the first client asked.
            await asyncio.to_thread(build_identify_payload)
            return await (self._start_windows() if _IS_WINDOWS else self._start_posix())
        except Exception as exc:
            await self.stop()
            logger.warning("Gateway control socket failed to start: %s", exc)
            return False

    async def _start_posix(self) -> bool:
        if self._request_dispatch is None:
            self._request_dispatch = ControlRequestDispatcher()
        bind_path, pointer_file = resolve_server_socket_path(self._home)
        try:
            bind_path = await self._bind_posix(bind_path, pointer_file)
        except OSError as exc:
            # A home that fits sun_path can still refuse the socket (Docker Desktop bind mounts,
            # #123761): listen on the same private temp-dir socket + pointer an over-long home uses.
            if pointer_file is not None or exc.errno not in _SOCKET_UNSUPPORTED_ERRNOS:
                raise
            if self._server is not None:
                self._server.close()
                await self._server.wait_closed()
                self._server = None
                self.cleanup_files()
            logger.warning("Control socket cannot be used in %s (%s); listening in a private temp directory",
                           self._home, exc.strerror or exc)
            pointer_file = Path(self._home) / _POINTER_FILENAME
            bind_path = await self._bind_posix(_fallback_socket_path(self._home), pointer_file)
        if pointer_file is not None:
            _publish_pointer(pointer_file, bind_path)
            self._pointer_file = pointer_file
            info = pointer_file.lstat()
            self._file_identities[pointer_file] = (info.st_dev, info.st_ino)
        logger.info("Gateway control socket listening at %s", bind_path)
        return True

    async def _bind_posix(self, bind_path: Path, pointer_file: Optional[Path]) -> Path:
        """Bind the listener at ``bind_path`` (moved to a squat-proof root when its shared-temp
        directory is not private) and return where it actually listens."""
        if pointer_file is not None:
            with contextlib.suppress(FileExistsError):
                bind_path.parent.mkdir(mode=0o700)
            if not _private_directory(bind_path.parent):
                # Another local user pre-created the predictable shared-temp name; bootstrap treats
                # a missing listener as fatal, so move to an unpredictable private root instead.
                logger.warning("Fallback control directory %s is not private; using a fresh one", bind_path.parent)
                bind_path = _squat_proof_fallback(bind_path)
                self._fallback_root = bind_path.parent.parent
        if bind_path.is_symlink():
            raise PermissionError("control socket cannot be a symlink")
        # We only get here after winning the PID-file O_EXCL race, so any existing
        # file is stale or a collision — never a live sibling.
        if bind_path.exists():
            node = bind_path.lstat()
            if node.st_uid != os.getuid():  # windows-footgun: ok — POSIX listener
                raise PermissionError("control socket belongs to another user")
            try:
                bind_path.unlink()
            except OSError as exc:
                if exc.errno != errno.EINVAL or not stat.S_ISSOCK(node.st_mode):
                    raise
                raise OSError(errno.EOPNOTSUPP, "filesystem cannot remove stale control socket", str(bind_path)) from exc
        # Restrictive umask so the socket is never world-connectable, even for the instant before chmod.
        old_umask = os.umask(0o177)
        try:
            # Our inode-checked cleanup tolerates a mount refusing unlink on close.
            # Before 3.13 asyncio leaves socket cleanup to its caller already.
            cleanup_options = {"cleanup_socket": False} if sys.version_info >= (3, 13) else {}
            try:
                self._server = await asyncio.start_unix_server(
                    self._handle_connection, path=str(bind_path), **cleanup_options
                )
            except OSError as exc:
                # A Docker Desktop bind mount can hide a stale socket from stat() yet still refuse
                # bind() (#167097); unlink still works. Replace it only if nothing accepts a connect().
                if exc.errno != errno.EADDRINUSE or not _nothing_listens_at(bind_path):
                    raise
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(bind_path)
                self._server = await asyncio.start_unix_server(
                    self._handle_connection, path=str(bind_path), **cleanup_options
                )
        finally:
            os.umask(old_umask)
        with contextlib.suppress(OSError):
            os.chmod(bind_path, 0o600)
        node = bind_path.lstat()
        if not stat.S_ISSOCK(node.st_mode) or node.st_uid != os.getuid():  # windows-footgun: ok -- POSIX listener
            raise PermissionError("control socket must be a socket owned by the gateway user")
        # cleanup_files() checks this inode before unlinking the path.
        self._bind_path = bind_path
        self._file_identities[bind_path] = (node.st_dev, node.st_ino)
        if node.st_mode & 0o077:
            # chmod can fail or silently do nothing on a shared mount.
            raise OSError(errno.EOPNOTSUPP, "filesystem cannot keep control socket private", str(bind_path))
        return bind_path

    async def _start_windows(self) -> bool:
        from gateway.runtime_bootstrap_windows import NativeControlServer
        self._pipe_server = NativeControlServer(self._home, self.handle_request_line)
        await asyncio.to_thread(self._pipe_server.start)
        return True
    async def stop(self) -> None:
        """Stop serving and remove the socket/pointer files."""
        if self.ticket_store is not None:
            self.ticket_store.revoke()
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
        if self._pipe_server is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self._pipe_server.close)
        self._server = self._pipe_server = None
        if self._request_dispatch is not None:
            self._request_dispatch.close()
            self._request_dispatch = None
        self.cleanup_files()

    def cleanup_files(self) -> None:
        """Best-effort removal of socket + pointer files (atexit-safe)."""
        for path in filter(None, (self._bind_path, self._pointer_file)):
            with contextlib.suppress(OSError):
                info = path.lstat()
                if self._file_identities.get(path) == (info.st_dev, info.st_ino):
                    path.unlink()
        self._file_identities.clear()
        if self._fallback_root is not None:
            with contextlib.suppress(OSError):
                (self._fallback_root / f"hermes-gw-{_home_hash(self._home)}").rmdir()
                self._fallback_root.rmdir()
            self._fallback_root = None

    def handle_request_line(self, raw: bytes, peer_subject: Optional[str] = None) -> bytes:
        """One JSON request line -> one JSON response line. Never raises (shared by POSIX + pipe)."""
        request_id: Any = None
        try:
            request = json.loads(raw.decode("utf-8"))
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
            request_id, verb = request.get("id"), request.get("verb")
            handler = self._handlers.get(verb) if isinstance(verb, str) else None
            if isinstance(verb, str) and verb in self.private_handlers:
                if (not peer_subject or request.get("protocol") != 1
                        or set(request) - {"protocol", "verb", "id", "params"}
                        or not isinstance(request.get("params"), dict)):
                    raise PermissionError("authenticated private request required")
                private_handler = self.private_handlers[verb]
                with self._forward_login_scope(private_handler, request["params"]):
                    result = private_handler(request["params"], peer_subject)
                response = {"ok": True, "protocol": CONTROL_PROTOCOL_VERSION, "result": result}
            elif verb == "resolve-profile" and self.resolve_handler is not None:
                response = {"ok": True, "protocol": CONTROL_PROTOCOL_VERSION, "result": self.resolve_handler(request, self._home)}
            elif verb == "session-ticket":
                response = {"ok": True, "protocol": CONTROL_PROTOCOL_VERSION,
                            "result": self._session_ticket(request, peer_subject)}
            elif verb == "forward-token":
                response = {"ok": True, "protocol": CONTROL_PROTOCOL_VERSION,
                            "result": self._forward_token(request, peer_subject)}
            elif handler is None:
                response: dict[str, Any] = {"ok": False, "error": f"unknown verb: {verb!r}",
                                            "protocol": CONTROL_PROTOCOL_VERSION, "supported_verbs": sorted(self._handlers)}
            else:
                # Verbs that carry arguments (e.g. migrate-profile-identity) declare a ``params``
                # parameter; argument-less verbs (identify/status/rescan) keep their bare signature.
                # A handler that also declares ``peer_subject`` gets the authenticated peer (the
                # owner gates of forwarded verbs judge direct socket calls by it).
                params = request.get("params") if isinstance(request.get("params"), dict) else {}
                arities = inspect.signature(handler).parameters
                wants_params, wants_peer = "params" in arities, "peer_subject" in arities
                with self._forward_login_scope(handler, params):
                    if wants_params and wants_peer:
                        result = handler(params, peer_subject=peer_subject)
                    elif wants_peer:
                        result = handler(peer_subject=peer_subject)
                    elif wants_params:
                        result = handler(params)
                    else:
                        result = handler()
                response = {"ok": True, "protocol": CONTROL_PROTOCOL_VERSION, "result": result}
        except Exception as exc:
            from storage_user_copy import error_type_name
            response = {"ok": False, "error": f"{error_type_name(exc)}: {exc}", "protocol": CONTROL_PROTOCOL_VERSION}
        if request_id is not None:
            response["id"] = request_id
        try:
            encoded = json.dumps(response, default=str).encode("utf-8")
        except Exception:
            encoded = b'{"ok": false, "error": "response serialization failed"}'
        if len(encoded) > _MAX_RESPONSE_BYTES:
            # Structured and distinct: a caller must not read an oversized answer as a drain.
            too_large: dict[str, Any] = {"ok": False, "error": "response_too_large", "code": "response_too_large",
                                         "limit": _MAX_RESPONSE_BYTES, "protocol": CONTROL_PROTOCOL_VERSION}
            if isinstance(request_id, (int, str)) and len(str(request_id)) <= 128:
                too_large["id"] = request_id
            encoded = json.dumps(too_large).encode("utf-8")
        return encoded + b"\n"

    def _verified_forward_actor(self, handler: Any, params: Any) -> Optional[str]:
        """Forwarded login this gateway VERIFIED for one forwarded verb call (Req 21a/21b), or None.

        ``actor_subject`` counts as a verified login only when the same call also carries the
        gateway's own forward token (``actor_subject_token``) over exactly that subject, minted
        by this instance for a served profile and the interactive purpose. The token itself is
        never an identity; an unverified claim stays unverified and the policy core WARNs once.
        """
        if (getattr(handler, "rbac_forward_verb", None) is None or self.ticket_store is None
                or not isinstance(params, dict) or "actor_subject" not in params):
            return None
        subject, token = params.get("actor_subject"), params.get("actor_subject_token")
        if not isinstance(subject, str) or not subject or not isinstance(token, str) or not token:
            return None
        from gateway.login_proof import classify_login_subject
        if classify_login_subject(subject) != "login":
            return None
        for profile_id in sorted(self.ticket_store.profile_ids):
            if self.ticket_store.verify_forward(token, profile_id=profile_id, subject=subject,
                                                purpose="interactive"):
                return subject
        return None

    @contextlib.contextmanager
    def _forward_login_scope(self, handler: Any, params: Any):
        """Expose the gateway-verified forwarded login to the policy core for ONE dispatched call."""
        from gateway.toolset_access import forward_login_scope

        with forward_login_scope(self._verified_forward_actor(handler, params)):
            yield

    def _session_ticket(self, request: dict, peer_subject: Optional[str]) -> dict:
        from gateway.runtime_bootstrap import DASHBOARD_LOGIN
        if not peer_subject or self.ticket_store is None:
            raise PermissionError("authenticated runtime bootstrap unavailable")
        if set(request) - {"protocol", "verb", "id", "params"} or request.get("protocol") != 1:
            raise PermissionError("invalid bootstrap envelope")
        params = request.get("params")
        if (not isinstance(params, dict) or not {"profile_id", "instance_id", "purpose"} <= set(params)
                or set(params) - {"profile_id", "instance_id", "purpose", "scope", "subject", "subject_token",
                                  "restart_wait", "via", "browser_base"}
                or params.get("restart_wait", "refuse") != "refuse"
                or params.get("via", DASHBOARD_LOGIN) != DASHBOARD_LOGIN):
            raise PermissionError("invalid bootstrap parameters")
        if params["instance_id"] != self.ticket_store.instance_id:
            raise PermissionError("stale runtime instance")
        # A verified same-user peer may name the principal it acts for (a standalone dashboard
        # forwarding a mutation for its authenticated user, #138915): the socket's peer gate
        # stays the trust boundary — the forwarded subject only relabels who that same peer is,
        # it never admits a less-verified caller. Only a structured login subject is nameable
        # (``authenticated_subject``'s ``auth:v1:[provider, issuer, user]`` form); a bare label
        # like ``admin`` could collide with another stored owner representation, so it fails closed.
        # A forwarded login subject additionally needs this gateway's own forward token over exactly
        # (profile, subject, purpose): the peer's word alone never mints a login ticket (Req 21a/d).
        subject = params.get("subject", peer_subject)
        if not isinstance(subject, str) or not subject or len(subject) > 256:
            logger.warning("session-ticket refused: invalid bootstrap subject")
            raise PermissionError("invalid bootstrap subject")
        if subject is not peer_subject and not _structured_login_subject(subject):
            logger.warning("session-ticket refused: forwarded subject is not a login subject")
            raise PermissionError("invalid bootstrap subject")
        forwarded = subject != peer_subject
        subject_token = params.get("subject_token") if forwarded else None
        # A pre-check only: mint() performs the single consuming verification of the token (N4).
        if forwarded and not self.ticket_store.verify_forward(
                subject_token, profile_id=params["profile_id"], subject=subject, purpose=params["purpose"],
                consume=False):
            logger.warning("session-ticket refused: forwarded subject requires a gateway signature")
            raise PermissionError("forwarded subject requires signature")
        ticket = self.ticket_store.mint(profile_id=params["profile_id"], subject=subject,
                                       purpose=params["purpose"], scope=params.get("scope", "profile"),
                                       refuse_restart_wait="restart_wait" in params, via=params.get("via"),
                                       browser_base=params.get("browser_base", ""),
                                       forward_token=subject_token)
        return {"ticket": ticket, "expires_in_seconds": 30,
                "instance_id": self.ticket_store.instance_id,
                "profile_id": params["profile_id"], "runtime_protocol": 1}

    def _forward_token(self, request: dict, peer_subject: Optional[str]) -> dict:
        """Sign a forward token for a structured dashboard-login subject (Req 21a/21b).

        The private envelope matches ``session-ticket``: a same-user peer only, protocol 1, no
        extra envelope keys. The token is bound to exactly this instance, profile, subject and
        purpose and lives at most 30 s; the caller then spends it on a ``session-ticket`` mint.
        The caller must also present the login credential itself (``credential``): this gateway
        re-verifies it through the configured provider stack and signs only for a proven person
        login whose subject is exactly the requested one (Req 21b)."""
        from gateway.login_proof import verify_login_credential
        from gateway.runtime_bootstrap import _PURPOSE_CAPABILITIES
        if not peer_subject or self.ticket_store is None:
            raise PermissionError("authenticated runtime bootstrap unavailable")
        if set(request) - {"protocol", "verb", "id", "params"} or request.get("protocol") != 1:
            raise PermissionError("invalid bootstrap envelope")
        params = request.get("params")
        if (not isinstance(params, dict)
                or not {"profile_id", "instance_id", "purpose", "subject"} <= set(params)
                or set(params) - {"profile_id", "instance_id", "purpose", "subject", "credential"}):
            raise PermissionError("invalid bootstrap parameters")
        if params["instance_id"] != self.ticket_store.instance_id:
            raise PermissionError("stale runtime instance")
        if params["profile_id"] not in self.ticket_store.profile_ids:
            raise PermissionError("bootstrap binding rejected")
        if params["purpose"] not in _PURPOSE_CAPABILITIES:
            raise PermissionError("bootstrap binding rejected")
        subject = params["subject"]
        if not isinstance(subject, str) or not subject or len(subject) > 256 or not _structured_login_subject(subject):
            raise PermissionError("invalid bootstrap subject")
        presented = params.get("credential")
        if not isinstance(presented, str) or not presented.strip():
            logger.warning("forward token refused: login proof required")
            raise PermissionError("login proof required")
        proof = verify_login_credential(credential=presented)
        if proof.unavailable:
            logger.warning("forward token refused: login proof unavailable")
            raise PermissionError("login proof unavailable")
        if not proof.verified:
            logger.warning("forward token refused: no person login proof")
            raise PermissionError("no person login proof")
        if proof.subject != subject:
            logger.warning("forward token refused: subject mismatch")
            raise PermissionError("subject mismatch")
        token = self.ticket_store.sign_forward(subject, profile_id=params["profile_id"], purpose=params["purpose"])
        return {"token": token, "expires_in_seconds": self.ticket_store.TTL_SECONDS,
                "instance_id": self.ticket_store.instance_id, "profile_id": params["profile_id"]}

    def _posix_peer_subject(self, writer) -> Optional[str]:
        # The legacy diagnostic channel may operate without bootstrap-safe metadata.
        if os.name == "nt":
            return None
        try:
            from hermes_cli.gateway_runtime_discovery import home_mode_unsafe, socket_peer_login_uid, socket_peer_uid
            home = self._home
            info = home.lstat()
            if (home.absolute() != home.resolve() or not stat.S_ISDIR(info.st_mode)
                    or info.st_uid != os.getuid() or home_mode_unsafe(info, home)):  # windows-footgun: ok — POSIX-only helper
                return None
            peer = writer.get_extra_info("socket")
            uid = socket_peer_uid(peer)
            if uid != os.getuid():  # windows-footgun: ok — POSIX-only helper
                return None
            subject = PeerSubject(f"uid:{uid}")
            subject.login_uid = socket_peer_login_uid(peer)
            return subject
        except OSError:
            return None

    async def _handle_connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await asyncio.wait_for(reader.readline(), timeout=_DEFAULT_CLIENT_TIMEOUT)
            if not raw or len(raw) > _MAX_REQUEST_BYTES:
                return
            dispatcher = self._request_dispatch
            if dispatcher is None:
                return  # listener shutdown won the race with this connection's read
            response = await dispatcher.dispatch(
                self.handle_request_line, raw.rstrip(b"\n"), self._posix_peer_subject(writer))
            writer.write(response)
            await asyncio.wait_for(writer.drain(), timeout=_DEFAULT_CLIENT_TIMEOUT)
        except (TimeoutError, ConnectionError, OSError):
            pass
        except Exception:
            logger.debug("Control socket connection handler error", exc_info=True)
        finally:
            with contextlib.suppress(Exception):
                writer.close()


class _PipeControlProtocol(asyncio.Protocol):
    """One-shot request/response protocol for the Windows named pipe."""
    def __init__(self, server: GatewayControlServer) -> None:
        self._server = server
        self._transport: Any = None
        self._buffer = bytearray()

    def connection_made(self, transport) -> None:  # pragma: no cover - windows
        self._transport = transport

    def data_received(self, data: bytes) -> None:  # pragma: no cover - windows
        self._buffer.extend(data)
        if len(self._buffer) > _MAX_REQUEST_BYTES:
            self._transport.close()
        elif b"\n" in self._buffer:
            try:
                self._transport.write(self._server.handle_request_line(bytes(self._buffer).partition(b"\n")[0]))
            finally:
                self._transport.close()


def query_gateway_control_response(
    home: Path,
    verb: str,
    *,
    params: Optional[dict[str, Any]] = None,
    timeout: float = _DEFAULT_CLIENT_TIMEOUT,
    require_absent_pipe: bool = False,
    server_matches: Callable[[int], bool] | None = None,
) -> tuple[Optional[dict[str, Any]], bool, Optional[str]]:
    """Like :func:`query_gateway_control_checked`, also returning the error string on ``ok: false``."""
    payload: dict[str, Any] = {"verb": verb, "id": 1, "protocol": CONTROL_PROTOCOL_VERSION}
    if params is not None:
        payload["params"] = params
    request = json.dumps(payload).encode("utf-8") + b"\n"
    try:
        if _IS_WINDOWS:
            raw, reached = _query_windows_pipe_with_status(
                Path(home), request, timeout, require_absent_pipe=require_absent_pipe, server_matches=server_matches)
        else:
            raw, reached = _query_unix_socket_with_status(Path(home), request, timeout)
    except (OSError, RuntimeError, ValueError):
        return None, True, None
    if not raw:
        return None, reached, None
    try:
        response = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, True, "malformed gateway control response"
    if not isinstance(response, dict):
        return None, True, "malformed gateway control response"
    if response.get("ok") is True:
        result = response.get("result")
        return (result if isinstance(result, dict) else None), True, None
    error = response.get("error")
    return None, True, (error.strip() if isinstance(error, str) and error.strip() else None)


def query_gateway_control_checked(
    home: Path,
    verb: str,
    *,
    params: Optional[dict[str, Any]] = None,
    timeout: float = _DEFAULT_CLIENT_TIMEOUT,
    require_absent_pipe: bool = False,
    server_matches: Callable[[int], bool] | None = None,
) -> tuple[Optional[dict[str, Any]], bool]:
    """Like :func:`query_gateway_control`, returning ``(result, reached)``.

    ``reached`` is ``False`` only for non-delivery (absent or refused socket/pipe, including a
    Windows ``server_matches`` refusal before writing any bytes), so non-idempotent callers such as
    ``cron-run-now`` know it is safe to ensure/start a gateway and retry. Once a connection is
    established, any send error, timeout, malformed reply, or ``ok: false`` response returns
    ``(None, True)`` so callers do not send a second copy of a request the gateway may already run.
    With ``require_absent_pipe``, a Windows access refusal is inconclusive, not proof that a
    legacy gateway has no listener. Never raises."""
    result, reached, _error = query_gateway_control_response(
        home, verb, params=params, timeout=timeout,
        require_absent_pipe=require_absent_pipe, server_matches=server_matches,
    )
    return result, reached


def query_gateway_control(home: Path, verb: str, *, params: Optional[dict[str, Any]] = None,
                          timeout: float = _DEFAULT_CLIENT_TIMEOUT) -> Optional[dict[str, Any]]:
    """Ask the gateway serving ``home`` a control verb; returns its ``result`` payload. Any failure (no/stale
    socket, timeout, malformed answer, ``ok: false``) returns None so callers fall back to the scan layer.
    ``params`` carries verb arguments (e.g. ``{"old": ..., "new": ...}``). Never raises."""
    return query_gateway_control_checked(home, verb, params=params, timeout=timeout)[0]


def _read_response_line(read: Callable[[], bytes], deadline: float) -> Optional[bytes]:
    """Read chunks until a newline, EOF, deadline, or the size cap (-> None)."""
    chunks: list[bytes] = []
    while time.monotonic() < deadline:
        chunk = read()
        chunks.append(chunk)
        if not chunk or b"\n" in chunk:
            break
        if sum(len(c) for c in chunks) > _MAX_RESPONSE_BYTES:
            return None
    return b"".join(chunks).partition(b"\n")[0] or None


def _system_unit_runs_home_as(home: Path, uid: int) -> bool:
    """Whether a system unit file pins exactly ``home`` and runs as the account ``uid``. Only root writes
    that directory, so unlike a file in the home it can vouch for an account that does not own the home.
    Every unit counts, not only the name derived from this process's home: the updater asks about several
    homes, and an operator's own unit has its own name. The home is the one systemd sets (the last
    ``Environment=`` assignment). A home or account that cannot be read or found is no match."""
    # Kept here, on names older releases have too: an updater still holds its old ``hermes_cli`` modules.
    from hermes_cli import gateway as gw
    from hermes_cli.gateway_systemd_unit_text import _unit_lines, account_ids, installed_unit_account
    for unit_path in gw._SYSTEM_UNIT_DIR.glob("*.service"):
        with contextlib.suppress(OSError, RuntimeError, ValueError):  # this unit only: another may match
            section, pinned = "", ""
            for line, _ in _unit_lines(unit_path.read_text(encoding="utf-8-sig")):
                section = line if line.startswith("[") else section
                key, _, value = line.partition("=")
                if section == "[Service]" and key.strip() == "Environment":
                    assignments = dict(token.partition("=")[::2] for token in shlex.split(value))
                    pinned = assignments.get("HERMES_HOME", pinned if assignments else "")  # an empty line resets
            # A specifier (``%h``) stays as written, so it matches no home.
            if not pinned or Path(pinned.replace("%%", "%")).resolve() != home.resolve():
                continue
            # Last, for this home's units only: a network directory can take long to look up an account.
            account = installed_unit_account(unit_path)
            ids = account_ids(account) if account is not None else None
            if ids is not None and ids[1] == uid:
                return True
    return False


def _system_service_serves_home(sock: socket.socket, home: Path, path: Path, uid: int, deadline: float) -> bool:
    """Whether the listener is a process of a system service that systemd started as the account ``uid``,
    and that account published the socket in ``home``. This covers what the unit file alone does not show:
    drop-ins, ``EnvironmentFile=``, specifiers, a ``--profile`` in ``ExecStart``. Two facts, because either
    alone is too weak: root's configuration vouches for the account (other accounts may be able to write
    in a shared home), and the entry in the home, which a gateway creates itself on every start, says
    which home it serves (the account may run any service). Neither is taken from the process's own claims."""
    entry = home / (_SOCKET_FILENAME if path.name == _SOCKET_FILENAME else _POINTER_FILENAME)
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        if not hasattr(socket, "SO_PEERCRED") or entry.lstat().st_uid != uid:
            return False
        # A pid reused since the listener started cannot help another account: ``uid`` is the kernel's too.
        pid = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]
        # The outermost service, below slices only: a service or container names the groups inside its own.
        # ``user@<uid>.service`` is the account's own service manager, so it vouches for nothing. Bytes, because
        # a group name may hold any line end but "\n", and text mode would let it start a line of its own.
        groups = Path(f"/proc/{pid}/cgroup").read_bytes().decode("utf-8", "replace")
        unit = re.search(r"^(?:0:|\d+:name=systemd):(?:/[^/\n]+\.slice)*/_?(?!user@)([^/\n]+\.service)(?:/|$)",
                         groups, re.MULTILINE)  # systemd puts "_" before a name the kernel reserves (memory.service)
        if unit is None:
            return False
        # ``UID`` is what the running service was started as.
        shown = subprocess.run(["systemctl", "show", "--property=UID", "--value", "--", unit[1]], check=False,
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=min(deadline - time.monotonic(), sock.gettimeout() or _LISTENER_CHECK_SECONDS))
        return shown.returncode == 0 and shown.stdout.strip() == str(uid)
    return False


def _listener_account_trusted(sock: socket.socket, home: Path, path: Path, deadline: float) -> bool:
    """Whether the process listening on the connected ``sock`` runs as this user, as the owner of
    ``home`` (a root CLI asking a service account's gateway) or as root. A root caller also accepts
    the account a system service runs on ``home``, which need not own it. The pointer can outlive
    the directory it names (a shared temp dir is emptied at boot), where any local account can then
    bind that path; the kernel names who listens (``socket_peer_uid``). Platforms it cannot ask
    keep the path alone, as before."""
    from hermes_cli.gateway_runtime_discovery import socket_peer_uid
    try:
        uid = socket_peer_uid(sock)
        trusted = uid is None or uid in {0, os.getuid()} or uid == home.stat().st_uid  # windows-footgun: ok — POSIX socket peer only
    except OSError:
        return False
    if not trusted and os.getuid() == 0:  # windows-footgun: ok — POSIX socket peer only
        with contextlib.suppress(AttributeError, ImportError, OSError):  # an updater's older modules lack some names
            trusted = _system_unit_runs_home_as(home, uid)
        trusted = trusted or _system_service_serves_home(sock, home, path, uid, deadline)
    if not trusted:
        logger.warning("Ignoring control socket %s: its listener runs as uid %s", path, uid)
    return trusted


def _query_unix_socket_with_status(home: Path, request: bytes, timeout: float) -> tuple[Optional[bytes], bool]:
    path = resolve_client_socket_path(home)
    if path is None:
        return None, False
    # Pre-connect OSError (FileNotFoundError / ConnectionRefusedError / stale socket) proves zero
    # request bytes were sent. Once connect() succeeds, any send/read timeout or reset is treated
    # as reached so non-idempotent callers do not retry a request the gateway may already run.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        try:
            sock.connect(str(path))
        except OSError:
            return None, False
        deadline = time.monotonic() + _LISTENER_CHECK_SECONDS
        if not _listener_account_trusted(sock, home, path, deadline):
            return None, False  # nothing was sent: the same answer as no listener
        if time.monotonic() >= deadline:  # the server may have hung up: sending now could lose the request
            logger.warning("Control socket %s: checking its listener took too long, nothing was sent", path)
            return None, False
        with contextlib.suppress(OSError):
            sock.sendall(request)
            return _read_response_line(lambda: sock.recv(65536), time.monotonic() + timeout), True
    return None, True


def _query_unix_socket(home: Path, request: bytes, timeout: float) -> Optional[bytes]:
    return _query_unix_socket_with_status(home, request, timeout)[0]


def _query_windows_pipe_with_status(
    home: Path, request: bytes, timeout: float, *, require_absent_pipe: bool = False,
    server_matches: Callable[[int], bool] | None = None,
) -> tuple[Optional[bytes], bool]:
    """The native overlapped client checks its deadline per I/O step, but SID verification and the
    connect/peer handshake are still synchronous calls into the pipe. Run the exchange on an
    abandoned-at-deadline worker so a peer that never answers costs ``timeout``, never forever —
    the bound ``_query_unix_socket`` already gets from ``sock.settimeout`` (#132547).

    Returns ``(raw, reached)`` with ``reached=False`` for a missing pipe, or for an access or
    peer refusal before writing unless the caller requires proof of absence."""
    from agent.deadline import run_bounded_sync
    from gateway.runtime_bootstrap_windows import query_runtime_control

    def _exchange() -> tuple[Optional[bytes], bool]:
        try:
            if server_matches is not None:
                return query_runtime_control(home, request, timeout, server_matches=server_matches), True
            return query_runtime_control(home, request, timeout), True
        except FileNotFoundError:
            return None, False
        except PermissionError:
            return None, require_absent_pipe
        except OSError:
            return None, True

    outcome = run_bounded_sync(_exchange, timeout, label="control-pipe")
    return (None, True) if outcome.timed_out else outcome.value


def _query_windows_pipe(home: Path, request: bytes, timeout: float) -> Optional[bytes]:
    return _query_windows_pipe_with_status(home, request, timeout)[0]


def identify_gateway(home: Path, *, timeout: float = _DEFAULT_CLIENT_TIMEOUT) -> Optional[dict[str, Any]]:
    """Convenience wrapper: ``identify`` the gateway serving ``home``."""
    return query_gateway_control(home, "identify", timeout=timeout)


def pause_gateway_for_update(home: Path, *, timeout: float = _DEFAULT_CLIENT_TIMEOUT,
                             force: bool = False,
                             only_if_draining: bool = False) -> Optional[dict[str, Any]]:
    """Ask the gateway serving ``home`` to restart for an update. Returns the ACK ``{"pausing",
    "already_stopping", "pid", "drain_timeout", "force", "waiting_on"}`` or None when no gateway
    answers (old gateway without the verb, no/dead socket) — the caller then uses the legacy
    signal/tree-kill pause path.

    Default: restart when idle (the gateway keeps serving and never interrupts live work). ``force``
    stops live work now; a gateway that predates it answers without ``"force": true``.
    Step 2 of the socket migration (#92091).
    """
    params: dict[str, Any] = {}
    if force:
        params["force"] = True
    if only_if_draining:
        params["only_if_draining"] = True
    return query_gateway_control(home, "pause-for-update", params=params or None,
                                 timeout=timeout)


def cancel_gateway_update_pause(home: Path, *,
                                timeout: float = _DEFAULT_CLIENT_TIMEOUT) -> Optional[dict[str, Any]]:
    """Cancel a pending ``pause-for-update`` wait if teardown has not begun yet."""
    return query_gateway_control(home, "cancel-update-pause", timeout=timeout)


def rescan_gateway_profiles(home: Path, *, timeout: float = 8.0) -> Optional[dict[str, Any]]:
    """Ask the multiplexer serving ``home`` to reconcile ``profiles/`` now (hot-serve a created profile,
    unroute a deleted one). Returns its ``{"served_profiles", "added", "removed", ...}`` answer, or None
    when no gateway answers / the gateway predates the verb — callers then rely on the periodic rescan
    (or the restart reminder)."""
    return query_gateway_control(home, "rescan-profiles", timeout=timeout)


def request_unserve_profile(home: Path, name: str, *, follow: bool = False) -> Optional[dict[str, Any]]:
    """``follow`` reads the outcome of the in-flight unserve a ``pending`` answer named."""
    params = {"name": name, "follow": True} if follow else {"name": name}
    return query_gateway_control(home, "unserve-profile", params=params, timeout=8.0)


def request_serve_profile_hot(home: Path, name: str, *, follow: bool = False) -> Optional[dict[str, Any]]:
    """``follow`` reads the outcome of the in-flight serve a ``pending`` answer named."""
    params = {"name": name, "follow": True} if follow else {"name": name}
    return query_gateway_control(home, "serve-profile", params=params, timeout=8.0)


def forward_token_for_login(home: Path, subject: str, credential: Optional[str], *,
                            purpose: str = "interactive",
                            timeout: float = _DEFAULT_CLIENT_TIMEOUT) -> Optional[str]:
    """Ask the gateway serving ``home`` for a forward token of a signed-in dashboard login.

    The gateway re-verifies ``credential`` and signs only for the person login whose subject is
    exactly ``subject`` (Req 21a/21b), bound to one served profile and the interactive purpose
    for at most 30 s. Any failure (no/old gateway, refused proof) answers None: the caller then
    forwards without a token and the gateway's owner gate refuses fail-closed with one WARN.
    The credential is never logged."""
    if (not isinstance(subject, str) or not subject
            or not isinstance(credential, str) or not credential.strip()):
        return None
    identify = query_gateway_control(home, "identify", timeout=timeout)
    if not isinstance(identify, dict):
        return None
    instance_id, profile_id = identify.get("instance_id"), identify.get("profile")
    if not isinstance(instance_id, str) or not instance_id or not isinstance(profile_id, str) or not profile_id:
        return None
    answer = query_gateway_control(home, "forward-token", params={
        "profile_id": profile_id, "instance_id": instance_id, "purpose": purpose,
        "subject": subject, "credential": credential}, timeout=timeout)
    token = answer.get("token") if isinstance(answer, dict) else None
    return token if isinstance(token, str) and token else None


def signed_forward_params(home: Path, params: dict[str, Any], actor_subject: Optional[str],
                          credential: Optional[str], *, purpose: str = "interactive",
                          timeout: float = _DEFAULT_CLIENT_TIMEOUT) -> dict[str, Any]:
    """Copy of ``params`` carrying the forwarded dashboard login and its gateway signature.

    The login is always forwarded when given (empty without one: the gateway refuses fail-closed
    under an active policy). With a login ``credential`` at hand the gateway's forward token is
    fetched first and sent as ``actor_subject_token`` (Req 21a/21b); unobtainable -> no token,
    never a fabricated identity. ``credential`` is never logged."""
    signed = dict(params)
    if actor_subject is not None:
        signed["actor_subject"] = actor_subject
        if actor_subject and credential:
            token = forward_token_for_login(home, actor_subject, credential,
                                            purpose=purpose, timeout=timeout)
            if token:
                signed["actor_subject_token"] = token
    return signed


def _forwarded_control(home: Path, verb: str, params: dict[str, Any], timeout: float,
                       actor_subject: Optional[str],
                       credential: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Run a dashboard-forwarded control verb.

    A gateway owner-gate refusal raises :class:`gateway.toolset_access.OwnerRequired` when a
    dashboard login was forwarded (``actor_subject is not None``; HTTP routers map it to 403);
    CLI callers without one keep the legacy ``None`` answer and its retry hint (Req 17). The
    forwarded login counts only with its gateway-signed ``actor_subject_token``, minted here
    from the login ``credential`` (Req 21b)."""
    signed = signed_forward_params(home, params, actor_subject, credential, timeout=timeout)
    answer, _reached, error = query_gateway_control_response(home, verb, params=signed, timeout=timeout)
    if actor_subject is not None:
        from gateway.toolset_access import OwnerRequired, is_owner_refusal
        if is_owner_refusal(error):
            raise OwnerRequired("owner-only action")
    return answer


def migrate_gateway_profile_identity(home: Path, old_name: str, new_name: str, *,
                                     timeout: float = 8.0,
                                     actor_subject: Optional[str] = None,
                                     credential: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Ask the multiplexer serving ``home`` to rekey a renamed profile's in-memory + on-disk routing
    from ``agent:<old>:`` to ``agent:<new>:`` now. Returns its ``{"rekeyed": N, ...}`` answer, or None
    when no gateway answers / the gateway predates the verb — the CLI's durable DB rewrite still lands,
    and a restart reconciles the in-memory copy. ``actor_subject`` (a dashboard login) is forwarded so
    the gateway's owner gate judges the signed-in user, never this process's OS user (Req 17)."""
    params: dict[str, Any] = {"old": old_name, "new": new_name}
    if actor_subject is not None:
        params["actor_subject"] = actor_subject
    return _forwarded_control(home, "migrate-profile-identity", params, timeout, actor_subject, credential)


def purge_gateway_profile_identity(home: Path, name: str, *,
                                   timeout: float = 8.0,
                                   actor_subject: Optional[str] = None,
                                   credential: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Ask the multiplexer serving ``home`` to drop a deleted profile's routing identity now — the
    in-memory index AND the durable rows, neither of which a CLI-side delete can settle: this process
    writes its in-memory copy back, so it re-creates what the CLI removed. Returns its
    ``{"ok": True, "dropped": N, ...}`` answer, or None when no gateway answers / the gateway predates
    the verb. ``actor_subject`` is forwarded for the gateway owner gate (Req 17)."""
    params: dict[str, Any] = {"name": name}
    if actor_subject is not None:
        params["actor_subject"] = actor_subject
    return _forwarded_control(home, "purge-profile-identity", params, timeout, actor_subject, credential)


def reload_gateway_plugins(home: Path, *, profile_home: Optional[Path] = None,
                           timeout: float = 30.0, actor_subject: Optional[str] = None,
                           credential: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Ask the gateway serving ``home`` to force plugin re-discovery for ``profile_home`` (default: ``home``)
    and re-wire its live adapters' plugin handlers now (#87770). Returns ``{"reloaded", "plugins",
    "adapters_rewired", "platforms_restarted", ...}`` or None when no gateway answers / it predates the
    verb — callers then fall back to the restart hint. Tools and prompt sections of the reloaded plugin still apply next
    session; only handlers go live. ``actor_subject`` is forwarded for the gateway owner gate (Req 17)."""
    params: dict[str, Any] = {"home": str(profile_home or home)}
    if actor_subject is not None:
        params["actor_subject"] = actor_subject
    return _forwarded_control(home, "reload-plugins", params, timeout, actor_subject, credential)
