"""Connector file transfers on the user's computer (``device="user"``) over the existing device bridge.

No new request type: a transfer is ``device.authorize`` (the same consent card and chat grant every
``device="user"`` call uses) and then one ``device.exec`` per operation, always the fixed command
:data:`HELPER_COMMAND` (the trusted Hermes CLI installed there) with the operation as JSON on stdin,
run in the device task's working directory. The helper re-scans the approved path itself, so what
leaves the computer is what it verified there, never a list this machine sent. It answers with one
line, :func:`encode_transfer_answer`, sized to survive the app's 1 MiB output tail.

:func:`device_transfer` yields a callable for the approved paths only: a request naming any other
path, or any operation outside :data:`TransferRequest`, is refused before anything reaches the app.
Nothing touches this machine's filesystem, and nothing falls back to it.
"""
from __future__ import annotations

import base64
import contextlib
import gzip
import json
import uuid
import zlib
from typing import Annotated, Callable, Iterator, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from tools.connectors.gateway.wire import TREE_MAX_FILES, DeliveredFile, FileMode, StageEntry, StageUpload
from tools.context import is_interrupted
from tools.terminal_tool import tool_session_cwd
from tools.user_device.binding import chat_locked, device_env_key, route_for_task
from tools.user_device.dispatch import (
    LOCKED_ERROR, NOT_CONNECTED_ERROR, WITHDRAWN_ERROR, _authorize, _ensure_device_env, _Refused, _release)
from tools.user_device.paths import device_path, native_path, shell_path
from tools.user_device.routes import CallGrant, DeviceRequestError, DeviceRoute

HELPER_COMMAND = "hermes connector-transfer"
_TIMEOUT_S = {"scan": 900, "upload": 3600, "pull": 3600}
_EXEC_GRACE_S = 30
_CANCEL_TIMEOUT_S = 10
_NOT_FOUND_EXIT = 127  # bash: the command is not installed there
_CWD_MISSING_EXIT = 126  # the app's ``cd -- <cwd> || exit 126``
_CANNOT_RUN = 4500
# The app keeps only the last 1 MiB of an exec's combined output (``DEVICE_EXEC_OUTPUT_CAP``): the helper's one
# answer line is compressed and must fit well inside it, or it is replaced by a TRANSFER_ANSWER_TOO_LARGE error.
ANSWER_MAX_BYTES = 900 * 1024
_ANSWER_MAX_DECODED = 64 * 1024 * 1024
_ANSWER_KEY = "hermes_transfer_gzip"


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScanRequest(_Request):
    operation: Literal["scan"]
    path: str = Field(min_length=1, max_length=4096)
    mode: FileMode


class UploadRequest(_Request):
    """Upload what a scan of *path* staged: the helper scans again and PUTs only entries whose path and hash
    it verified there and that ``uploads`` names (``present`` hashes are simply absent)."""
    operation: Literal["upload"]
    path: str = Field(min_length=1, max_length=4096)
    mode: FileMode
    uploads: list[StageUpload] = Field(max_length=TREE_MAX_FILES)


class PullRequest(_Request):
    operation: Literal["pull"]
    path: str = Field(min_length=1, max_length=4096)
    mode: FileMode
    files: list[DeliveredFile] = Field(min_length=1, max_length=TREE_MAX_FILES)


# The helper's input, one source of truth: this side validates with it before sending, the CLI parses with it.
TransferRequest = Annotated[ScanRequest | UploadRequest | PullRequest, Field(discriminator="operation")]
_REQUEST: TypeAdapter[ScanRequest | UploadRequest | PullRequest] = TypeAdapter(TransferRequest)  # type: ignore[arg-type]


def parse_transfer_request(payload: dict) -> ScanRequest | UploadRequest | PullRequest:
    """*payload* (camelCase keys, as sent) as its typed request; raises ``pydantic.ValidationError``."""
    return _REQUEST.validate_python(payload)


class _Answer(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class ScanResult(_Answer):
    files: list[StageEntry] = Field(max_length=TREE_MAX_FILES)
    skipped: list[str] = Field(default_factory=list)


class UploadResult(_Answer):
    ok: Literal[True]


class PullResult(_Answer):
    pulled_to: str
    files: int = Field(ge=0)
    bytes: int = Field(ge=0)
    tree: str
    paths: list[str]


_RESULTS: dict[str, type[_Answer]] = {"scan": ScanResult, "upload": UploadResult, "pull": PullResult}


def encode_transfer_answer(body: BaseModel | dict) -> str:
    """The one line the helper prints last on stdout: *body* (a result, or ``{"error": {code, message, paths?}}``)
    as gzip+base64 JSON. Past :data:`ANSWER_MAX_BYTES` it is a TRANSFER_ANSWER_TOO_LARGE error instead."""
    data = body.model_dump(by_alias=True, mode="json") if isinstance(body, BaseModel) else body
    line = _envelope(data)
    if len(line) <= ANSWER_MAX_BYTES:
        return line
    count = len(data.get("files") or ()) if isinstance(data.get("files"), list) else 0
    return _envelope({"error": {"code": "TRANSFER_ANSWER_TOO_LARGE", "message": (
        f"the answer for {count} entries is {len(line) // 1024} KiB compressed, over the "
        f"{ANSWER_MAX_BYTES // 1024} KiB the Hermes Desktop app relays; choose a smaller folder")}})


def _envelope(data: dict) -> str:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return json.dumps({_ANSWER_KEY: base64.b64encode(gzip.compress(raw, mtime=0)).decode("ascii")})


def decode_transfer_answer(output: str) -> Optional[dict]:
    """The helper's answer from an exec's combined output (its last envelope line), or None without one."""
    for text in reversed(output.splitlines()):
        try:
            envelope = json.loads(text) if text.lstrip().startswith("{") else None
            packed = envelope.get(_ANSWER_KEY) if isinstance(envelope, dict) else None
            if not isinstance(packed, str):
                continue
            inflater = zlib.decompressobj(wbits=31)
            raw = inflater.decompress(base64.b64decode(packed, validate=True), _ANSWER_MAX_DECODED)
            # JSON can already be complete before gzip has checked the CRC and size.
            if not inflater.eof or inflater.unconsumed_tail or inflater.unused_data:
                return None
            body = json.loads(raw)
        except (ValueError, zlib.error):
            return None
        return body if isinstance(body, dict) else None
    return None


class DeviceTransferError(DeviceRequestError):
    """A transfer the user's computer refused or could not run. ``reason`` is the helper's error code
    (``FILE_SECRET_DETECTED``, ``PULL_TARGET_NOT_EMPTY``, ...) or ``HELPER_UNAVAILABLE`` /
    ``TRANSFER_NOT_APPROVED`` / ``BAD_HELPER_ANSWER``; ``paths`` the entries it names."""

    def __init__(self, reason: str, message: str, paths: tuple[str, ...] = ()) -> None:
        super().__init__(_CANNOT_RUN, message)
        self.reason = reason
        self.paths = paths


def device_transfers_available(task_id: Optional[str]) -> bool:
    """True when *task_id*'s session has the user's computer attached with execution on: a declared device
    whose connection is live, not turned Off, with a shell to run the helper. Nothing is asked of the device."""
    route = route_for_task(task_id)
    return (route is not None and not route.withdrawn and route.connected()
            and bool(route.descriptor.get("shell_available")))


def _route(task_id: Optional[str]) -> DeviceRoute:
    route = route_for_task(task_id)
    if route is None:
        raise DeviceRequestError(0, "no computer of the user's is connected to this chat")
    if route.withdrawn:
        raise DeviceRequestError(4403, WITHDRAWN_ERROR)
    if not route.connected():
        raise DeviceRequestError(0, NOT_CONNECTED_ERROR)
    return route


def _card(tool: str, paths: list[str]) -> tuple[str, str]:
    more = f" and {len(paths) - 1} more" if len(paths) > 1 else ""
    summary = f"Transfer files with {tool}: {paths[0]}{more}"
    detail = "\n".join([*paths, "", f"Runs: {HELPER_COMMAND} (Hermes reads or writes only these paths)"])
    return summary[:500], detail


class _Transfer:
    def __init__(self, route: DeviceRoute, grant: CallGrant, cwd: str, approved: frozenset[str],
                 cancelled: Callable[[], bool]) -> None:
        self.route, self.grant, self.cwd, self.approved, self.cancelled = route, grant, cwd, approved, cancelled
        self.windows = route.descriptor.get("os") == "windows"

    def __call__(self, request: dict) -> dict:
        try:
            parsed = parse_transfer_request(request)
        except ValidationError as exc:
            raise DeviceTransferError("TRANSFER_NOT_APPROVED", f"malformed transfer request ({exc.error_count()} problem(s))") from exc
        target = str(device_path(parsed.path, self.route.descriptor, self.cwd))
        if target not in self.approved:
            raise DeviceTransferError("TRANSFER_NOT_APPROVED", f"{parsed.path!r} is not a path the user approved for this call")
        sent = parsed.model_copy(update={"path": native_path(target, windows=self.windows)})
        answer = self._exec(sent.model_dump(by_alias=True, mode="json"), _TIMEOUT_S[parsed.operation])
        try:
            return _RESULTS[parsed.operation].model_validate(answer).model_dump(by_alias=True, mode="json")
        except ValidationError as exc:
            raise DeviceTransferError("BAD_HELPER_ANSWER", f"the helper's {parsed.operation} answer is malformed "
                                      f"({exc.error_count()} problem(s)); update Hermes on the user's computer") from exc

    def _exec(self, payload: dict, timeout_s: int) -> dict:
        device_id = self.route.descriptor.get("device_id")
        exec_id = uuid.uuid4().hex
        params = {"device_id": device_id, "exec_id": exec_id, "grant": self.grant.current(), "command": HELPER_COMMAND,
                  "login": True, "timeout_s": timeout_s, "cwd": self.cwd, "stdin": json.dumps(payload)}
        try:
            answer = self.route.request("device.exec", params, timeout=timeout_s + _EXEC_GRACE_S, cancelled=self.cancelled)
        except DeviceRequestError as exc:
            if exc.code == 0:  # interrupted, timed out or disconnected: the helper must not keep running there
                with contextlib.suppress(DeviceRequestError):
                    self.route.request("device.cancel", {"device_id": device_id, "exec_id": exec_id},
                                       timeout=_CANCEL_TIMEOUT_S)
                if self.cancelled():
                    raise DeviceRequestError(0, "the transfer was cancelled") from exc
            if exc.code == 4403:
                self.route.grants.drop(self.grant.current())
                if self.route.connected() and not self.route.withdrawn and not self.cancelled() and self.grant.reauthorize(self.cancelled):
                    return self._exec(payload, timeout_s)
            raise
        return _helper_answer(answer)


def _helper_answer(answer: dict) -> dict:
    """The helper's answer (its last envelope line in the combined output), or its refusal raised."""
    code = int(answer.get("exit_code", 1))
    output = str(answer.get("output") or "")
    if code == _NOT_FOUND_EXIT:
        raise DeviceTransferError("HELPER_UNAVAILABLE", "the Hermes CLI with `connector-transfer` is not installed on the "
                                  "user's computer; ask them to install or update Hermes there")
    if code == _CWD_MISSING_EXIT:
        raise DeviceTransferError("HELPER_UNAVAILABLE", f"the user's computer could not run the transfer: {output.strip()[-300:]}")
    body = decode_transfer_answer(output)
    if body is None:
        if answer.get("truncated"):
            raise DeviceTransferError("TRANSFER_ANSWER_TOO_LARGE", "the helper's answer was cut by the Hermes Desktop "
                                      "app's output cap; choose a smaller folder")
        raise DeviceTransferError("HELPER_UNAVAILABLE", f"the user's Hermes CLI gave no transfer answer (exit {code}); "
                                  "it may predate `connector-transfer`")
    error = body.get("error")
    if isinstance(error, dict):
        paths = tuple(str(p) for p in error.get("paths") or ())
        raise DeviceTransferError(str(error.get("code") or "FILE_UPLOAD_FAILED"), str(error.get("message") or "refused"), paths)
    if code != 0:
        raise DeviceTransferError("BAD_HELPER_ANSWER", f"the helper exited {code} without an error answer")
    return body


@contextlib.contextmanager
def device_transfer(task_id: str, tool: str, paths: list[str], *,
                    cancelled: Callable[[], bool] = is_interrupted) -> Iterator[Callable[[dict], dict]]:
    """Ask the user once to let *tool* transfer *paths* (resolved on their computer against the device
    task's cwd), then yield ``(request) -> answer`` for those paths. Raises :class:`DeviceRequestError`
    (not connected, turned Off, declined) or :class:`DeviceTransferError` (the helper refused). A
    once-grant is released when the block ends."""
    route = _route(task_id)
    if not paths:
        raise DeviceTransferError("TRANSFER_NOT_APPROVED", "no path to transfer")
    env_task = device_env_key(route, str(task_id or "default"))
    if chat_locked(env_task):
        raise DeviceRequestError(4403, LOCKED_ERROR)
    _ensure_device_env(route, env_task)
    windows = route.descriptor.get("os") == "windows"
    cwd = shell_path(str(tool_session_cwd(env_task) or route.descriptor.get("cwd") or ""), windows=windows)
    resolved = [str(device_path(path, route.descriptor, cwd)) for path in paths]
    with contextlib.ExitStack() as approvals:
        def authorize(stopped: Callable[[], bool]) -> str:
            try:
                grant, once = _authorize(route, tool[:64], {}, None, cancelled=stopped, described=_card(tool, resolved))
            except _Refused as refused:
                raise DeviceRequestError(4403 if route.connected() else 0, refused.message) from refused
            if once:
                approvals.callback(_release, route, grant)
            return grant

        held = CallGrant(authorize(cancelled), authorize, route)
        try:
            yield _Transfer(route, held, cwd, frozenset(resolved), cancelled)
        finally:
            held.active = False
