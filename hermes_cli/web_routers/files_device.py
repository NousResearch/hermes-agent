"""A file that lives on the user's own computer, served through the session's device route.

The Desktop app owns the computer the chat is open on; the gateway owns the agent. A file the
agent wrote there (its ``device="user"`` tools) lives on the app's disk, so the app is the one
that can serve it: the gateway asks the app over the device bridge it already uses for
``device="user"`` commands and streams the bytes to the client. Nothing lands on the gateway's
disk, and the app stays the authority on its own files — its grant decides.

The workspace answers the same calls the SSH workspace backend answers (``size``,
``read_bytes``, ``stream_file``), so a file route can serve either without knowing which host
owns the file.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import mimetypes
import shlex
import urllib.parse
import uuid
from pathlib import PurePath
from typing import Any, Iterator, Optional

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from gateway import user_device_bridge
from tools.user_device.routes import DeviceRequestError

logger = logging.getLogger(__name__)

CHUNK_BYTES = 384 * 1024
_AUTHORIZE_TIMEOUT_S = 15
_EXEC_GRACE_S = 5
_EXEC_TIMEOUT_S = 15  # the app runs one short command per read; it must not hold the gateway hostage
_NOT_RUN_EXIT = 126  # the app's marker for a command it never ran
_READ_ATTEMPTS = 3
_READ_RETRY_PAUSE_S = 2.0


class DeviceFileUnavailable(Exception):
    """The user's computer could not serve that file."""


class DeviceFileWorkspace:
    """Read-only access to one file on the user's computer, over the session's device route."""

    def __init__(self, route: Any, *, timeout: int = _EXEC_TIMEOUT_S):
        self._route = route
        self._timeout = timeout
        self._sizes: dict[str, int] = {}

    # ── device plumbing ────────────────────────────────────────────────
    def ensure_grant(self) -> None:
        """Make sure this chat has a grant for the user's computer before anything is read.

        Asking for the grant here keeps it out of the read itself: a read is a short command the
        app runs, and it must not wait on anything but that command.
        """
        self._grant("Read a file on your computer", "the file this chat asked for")

    def _grant(self, summary: str, detail: str) -> str:
        """The chat's grant for the user's computer: the one the app already gave this session,
        or a fresh one it asks for (the app shows its usual consent card)."""
        grant = self._route.grants.session_grant()
        if grant:
            return grant
        return self._authorize(summary, detail)

    def _authorize(self, summary: str, detail: str) -> str:
        """A fresh grant for this session: the app mints one (its usual consent card) and keeps it."""
        params = {
            "device_id": self._route.descriptor.get("device_id"),
            "tool": "file.read",
            "summary": summary,
            "detail": detail,
        }
        answer = self._route.request("device.authorize", params, timeout=_AUTHORIZE_TIMEOUT_S)
        grant = answer.get("grant") if isinstance(answer, dict) else None
        if not grant or answer.get("denied"):
            raise DeviceFileUnavailable("the user's computer did not allow this read")
        if answer.get("scope") == "session":
            self._route.grants.keep_session(grant, answer.get("expires_in_s"))
        return grant

    def _exec(self, command: str, *, timeout: int, summary: str, detail: str) -> tuple[str, int]:
        """One command on the user's computer, under the chat's grant."""
        grant = self._grant(summary, detail)
        params = {
            "device_id": self._route.descriptor.get("device_id"),
            "exec_id": uuid.uuid4().hex,
            "command": command,
            "login": False,
            "timeout_s": timeout,
            "grant": grant,
        }
        try:
            answer = self._route.request("device.exec", params, timeout=timeout + _EXEC_GRACE_S)
        except DeviceRequestError as exc:
            if exc.code != 4403:  # anything else: the app did not run the command
                raise DeviceFileUnavailable(
                    f"the user's computer did not answer: {exc.message}") from exc
            # 4403: the app forgot the grant (it restarted, the setting changed): ask for a new one.
            self._route.grants.drop(grant)
            params["grant"] = grant = self._authorize(summary, detail)
            answer = self._route.request("device.exec", params, timeout=timeout + _EXEC_GRACE_S)
        output = str(answer.get("output") or "")
        code = int(answer.get("exit_code", 1))
        if code == _NOT_RUN_EXIT:
            raise DeviceFileUnavailable(output.strip()[-200:] or "the user's computer refused the read")
        return output, code

    def size(self, path: str) -> Optional[int]:
        """The file's size on the user's computer, or None when it has no such file."""
        quoted = shlex.quote(path)
        output, code = self._exec(
            f"[ -f {quoted} ] && wc -c < {quoted}",
            timeout=_EXEC_TIMEOUT_S,
            summary=f"Read {path} on your computer",
            detail=path,
        )
        if code != 0:
            return None
        tail = output.strip().splitlines()[-1:] or [""]
        text = tail[0].strip()
        if not text.isdigit():
            return None
        value = int(text)
        self._sizes[path] = value
        return value

    def _chunk(self, path: str, offset: int, length: int, *, attempts: int = 3) -> bytes:
        """Bytes ``[offset, offset+length)`` of the file, in one device read."""
        quoted = shlex.quote(path)
        last: Optional[Exception] = None
        for attempt in range(max(1, attempts)):
            marker = f"__HERMES_FILE_{uuid.uuid4().hex[:12]}__"
            command = (f"echo {marker}; tail -c +{offset + 1} < {quoted} | head -c {length} | base64; echo {marker}")
            try:
                output, code = self._exec(
                    command,
                    timeout=self._timeout,
                    summary=f"Read {path} on your computer",
                    detail=path,
                )
            except DeviceFileUnavailable as exc:
                last = exc
                if attempt + 1 < attempts:
                    continue
                raise
            first, last_marker = output.find(marker), output.rfind(marker)
            if code != 0 or first == -1 or last_marker <= first:
                raise DeviceFileUnavailable("the transfer from the user's computer was cut off")
            try:
                return base64.b64decode("".join(output[first + len(marker):last_marker].split()))
            except (ValueError, binascii.Error) as exc:
                raise DeviceFileUnavailable(f"the transfer was corrupted in transit: {exc}") from exc
        raise DeviceFileUnavailable(str(last) if last else "the transfer from the user's computer failed")

    def _chunks(self, path: str, offset: int, length: int) -> Iterator[bytes]:
        """The file's bytes, one device read at a time."""
        position = offset
        remaining = length
        while remaining > 0:
            want = min(CHUNK_BYTES, remaining)
            chunk = self._chunk(path, position, want)
            if not chunk:
                return
            position += len(chunk)
            remaining -= len(chunk)
            yield chunk

    # ── the workspace interface the file routes use ────────────────────
    def read_bytes(self, path: str, *, max_bytes: int = 0, size: Optional[int] = None) -> bytes:
        """The whole file, read in chunks over the device bridge."""
        if size is None:
            size = self._sizes.get(path)
        if size is None:
            size = self.size(path)
        if size is None:
            raise DeviceFileUnavailable(f"{path!r} is not a file on the user's computer")
        if max_bytes and size > max_bytes:
            raise DeviceFileUnavailable(f"{path!r} is larger than the preview limit")
        return b"".join(self._chunks(path, 0, size))

    def stream_file(self, path: str, *, offset: Optional[int] = None, length: Optional[int] = None,
                    size: Optional[int] = None) -> Iterator[bytes]:
        """The file's bytes, one Range at a time (the SSH workspace backend's shape).

        *size* is the file's size when the caller already knows it: asking again would spend
        another round trip to the user's computer on every read.
        """
        if size is None:
            size = self._sizes.get(path)
        if size is None:
            size = self.size(path)
        if size is None:
            raise DeviceFileUnavailable(f"{path!r} is not a file on the user's computer")
        start = int(offset or 0)
        end = size if length is None else min(start + int(length), size)
        if end <= start:
            return iter(())
        return self._chunks(path, start, end - start)


async def read_size(workspace: DeviceFileWorkspace, path: str, *, attempts: int = _READ_ATTEMPTS,
                    pause: float = _READ_RETRY_PAUSE_S) -> Optional[int]:
    """The file's size on the user's computer, retrying while the app is busy elsewhere.

    The app answers a device request on its own socket: while it is busy with the chat, the
    request waits and the connection can drop under it. The next attempt (the app has reconnected
    by then) is what usually lands.
    """
    last: Optional[Exception] = None
    for attempt in range(max(1, attempts)):
        try:
            return await asyncio.to_thread(workspace.size, path)
        except DeviceFileUnavailable as exc:
            last = exc
            logger.warning("device read of %s failed (attempt %d): %s", path, attempt + 1, exc)
            if attempt + 1 < attempts:
                await asyncio.sleep(pause * (attempt + 1))
    raise HTTPException(status_code=503, detail=str(last) if last else "the user's computer did not answer")


def request_authority(request: Request, profile: Optional[str] = None) -> Any:
    """The session authority behind this request (the profile's sessions and its id)."""
    app_state = getattr(getattr(request, "app", None), "state", None)
    authority = getattr(app_state, "session_authority", None)
    if authority is None:
        return None
    if profile:
        # A named profile has its own authority; this one is the request's profile.
        from hermes_cli.web_server_profiles import _is_current_profile
        if not _is_current_profile(profile):
            return None
    return authority


def _device_route(authority: Any, session_id: str) -> Any:
    """The session's device route, when this computer is connected and serving it."""
    try:
        route = user_device_bridge.session_route(authority, session_id)
    except Exception:  # a broken bridge is a missing file, never a failed request
        return None
    if route is None or not route.connected():
        return None
    return route


def _chat_id_for_session(authority: Any, session_id: str) -> Optional[str]:
    """The chat a session belongs to.

    A client asks for a file by the session's own id, while the device belongs to the chat (its
    chat id is what the bridge knows it by): the two differ, and only the chat's id finds it.
    """
    try:
        from gateway.session_persistence import authority_persistence
        store = authority_persistence(authority)
        if store is None:
            return None
        row = store.sessions.get(str(session_id))
    except Exception:
        return None
    chat_id = getattr(row, "chat_id", None) if row is not None else None
    return str(chat_id) if chat_id else None


def session_device_workspace(request: Request, profile: Optional[str],
                              session_id: Optional[str]) -> Optional[DeviceFileWorkspace]:
    """The user's computer's copy of *path*, when this host has no such file."""
    if not session_id or not str(session_id).strip():
        return None
    authority = request_authority(request, profile)
    if authority is None:
        return None
    wanted = str(session_id).strip()
    route = _device_route(authority, wanted)
    if route is None:
        chat_id = _chat_id_for_session(authority, wanted)
        logger.info("device file fallback: session %s has no device route; trying its chat %s",
                    wanted, chat_id)
        if chat_id and chat_id != wanted:
            route = _device_route(authority, chat_id)
    if route is None:
        return None
    return DeviceFileWorkspace(route)


def device_file_response(request: Request, path: str, workspace: DeviceFileWorkspace,
                         size: int, *, content_disposition_type: str = "attachment") -> StreamingResponse:
    """The user's computer's copy of *path* as a download; the bytes never touch this host."""
    name = urllib.parse.quote(PurePath(path).name)
    media_type = mimetypes.guess_type(PurePath(path).name)[0] or "application/octet-stream"
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f"{content_disposition_type}; filename*=UTF-8''{name}",
        "Content-Length": str(size),
        "X-Content-Type-Options": "nosniff",
    }
    if request.method == "HEAD":
        return StreamingResponse(iter(()), media_type=media_type, headers=headers)
    return StreamingResponse(workspace.stream_file(path, size=size), media_type=media_type, headers=headers)


def device_data_url(path: str, workspace: DeviceFileWorkspace, *, max_bytes: int,
                    size: Optional[int] = None) -> str:
    """The user's computer's copy of *path* as a data URL (a preview the app can show)."""
    data = workspace.read_bytes(path, max_bytes=max_bytes, size=size)
    encoded = base64.b64encode(data).decode("ascii")
    media_type = mimetypes.guess_type(PurePath(path).name)[0] or "application/octet-stream"
    return f"data:{media_type};base64,{encoded}"


def refuse_sensitive_device_path(path: str) -> None:
    """The same sensitive-path guard the host's own file routes apply."""
    from hermes_cli.web_routers.files import _is_sensitive_path
    if _is_sensitive_path(PurePath(path)):
        raise HTTPException(status_code=403, detail="Access to sensitive files is not allowed")
