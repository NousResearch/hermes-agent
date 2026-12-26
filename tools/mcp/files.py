"""MCP file transfer (extension ``io.modelcontextprotocol/files``, draft) on the client side.

A tool marks a file argument with ``x-mcp-file``. The model sees a plain "local file path" string instead; on the
call Hermes reads the file under the outbound-upload rules, asks the user, and sends it either inside the call
(small files) or straight to the upload address the server returns, then repeats the call. Files a result offers
are saved to the document cache and only their path reaches the model. Upload and download addresses, their headers
and form fields, ``requestState`` and file bytes never enter model context or logs: every failure raised here is
worded without them.

Used only on 2026-07-28 sessions whose server advertises the extension.
Spec: https://github.com/modelcontextprotocol/experimental-ext-file-uploads
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import copy
import hashlib
import ipaddress
import json
import os
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Callable, Iterator, Literal, NamedTuple, Optional, TypeVar
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tools.schema_sanitizer import resolve_local_schema_ref

if TYPE_CHECKING:
    from agent.outbound_files import UploadFile
    from tools.connectors.gateway.file_schema import FileInput

EXTENSION = "io.modelcontextprotocol/files"
CLIENT_SETTINGS: dict[str, dict] = {"upload": {}, "download": {}}
MARK = "x-mcp-file"

_UNPRINTABLE = re.compile(r"[\x00-\x1f\x7f-\x9f\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_CHUNK = 256 * 1024
_IO_TIMEOUT = 60.0
_DOWNLOAD_FILES = 20
_DOWNLOAD_BYTES = 200 * 1024 * 1024
_DOWNLOAD_SECONDS = 300.0

_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_HEADER_VALUE = re.compile(r"(?:[!-~\x80-\xff](?:[\t -~\x80-\xff]*[!-~\x80-\xff])?)?")
_MEDIA_TYPE = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+/[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_PATH = re.compile(r"(?:/(?!\.{1,2}(?:/|\Z))[A-Za-z0-9_~.-]+)+")
_TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\d[Tt]\d\d:\d\d:\d\d(?:\.\d+)?(?:[Zz]|[+-]\d\d:\d\d)")
# https://fetch.spec.whatwg.org/#forbidden-request-header plus the two the extension adds (Authorization, Cookie).
_FORBIDDEN_HEADERS = frozenset((
    "authorization accept-charset accept-encoding access-control-request-headers access-control-request-method "
    "connection content-length cookie cookie2 date dnt expect host keep-alive origin referer set-cookie te trailer "
    "transfer-encoding upgrade via").split())
_METHOD_OVERRIDES = frozenset({"x-http-method", "x-http-method-override", "x-method-override"})
_REROUTING_HEADERS = _METHOD_OVERRIDES | {"forwarded", "x-original-url", "x-rewrite-url"}
_FORM_HEADERS = frozenset({"content-type", "content-encoding", "content-range", "content-digest", "repr-digest"})


class FileTransferError(Exception):
    """A refused or failed transfer. The text goes to the model, so it never quotes a target."""


def _reason(exc: Exception) -> Any:
    """What the model is told about *exc*. Any other error than ours may quote an address, so only its kind."""
    return exc if isinstance(exc, FileTransferError) else getattr(exc, "strerror", None) or type(exc).__name__


# --- What the server offers ---------------------------------------------------------------------------------------

class ServerFiles(NamedTuple):
    upload: bool
    max_inline: int


def server_files(server: Any) -> Optional[ServerFiles]:
    """The server's advertised settings, or None when the extension is off: a pre-2026-07-28 session, not
    advertised, or a ``revision`` this client does not know."""
    result = getattr(server, "initialize_result", None)
    if not hasattr(result, "supported_versions"):  # only ``server/discover`` answers carry it
        return None
    settings = (getattr(result.capabilities, "extensions", None) or {}).get(EXTENSION)
    if not isinstance(settings, dict) or settings.get("revision") is not None:
        return None
    limit = settings.get("maxInlineBytes")
    return ServerFiles(isinstance(settings.get("upload"), dict), limit if type(limit) is int and limit > 0 else 0)


# --- Tool schemas -------------------------------------------------------------------------------------------------

def _accepts_text(node: Any, root: dict, known: dict[int, bool]) -> bool:
    """Whether *node* takes a plain string, however it is composed. A file descriptor does not: it takes an object."""
    if not isinstance(node, dict):
        return node is True
    if id(node) not in known:
        known[id(node)] = False  # what a union that contains itself adds
        full = resolve_local_schema_ref(node, root)
        kind = full.get("type", "string")
        known[id(node)] = (not isinstance(full.get(MARK), dict) and "string" in (kind if isinstance(kind, list) else [kind])
                           and all(test(_accepts_text(option, root, known) for option in full[key])
                                   for key, test in (("anyOf", any), ("oneOf", any), ("allOf", all))
                                   if isinstance(full.get(key), list)))
    return known[id(node)]


def _open(nodes: list, root: dict) -> tuple[list[dict], bool]:
    """Every schema that applies where *nodes* do (references followed, unions opened, each once), and whether a
    plain string is valid there. A reference that cannot be followed is not known to be a file."""
    known: dict[int, bool] = {}
    text = any(_accepts_text(node, root, known) for node in nodes)
    opened, queue, seen = [], list(nodes), set()
    for node in queue:
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        full = resolve_local_schema_ref(node, root)
        if isinstance(full.get("properties") or {}, dict) and isinstance(full.get("prefixItems") or [], list):
            opened.append(full)
        if not isinstance(full.get(MARK), dict):
            queue += [option for key in ("anyOf", "oneOf", "allOf") if isinstance(full.get(key), list) for option in full[key]]
    return opened, text


def _below(opened: list[dict], value: Any) -> dict[Any, tuple[Any, list]]:
    """``{key or index: (item, schemas that apply to it)}`` for the members of *value*."""
    from tools.connectors.gateway.file_schema import _children  # health: allow PLC0415 -- keeps gateway code off MCP import
    below: dict[Any, tuple[Any, list]] = {}
    for node in opened:
        for key, child, item in _children(node, value) if MARK not in node else ():
            below.setdefault(key, (item, []))[1].append(child)
    return below


def _file_marks(schema: dict) -> dict[int, bool]:
    """Every file argument of a tool, by the ``id`` of its marker: whether a plain string is valid there too, so a
    path is written ``file:<path>``."""
    marks: dict[int, bool] = {}
    queue, seen = [[schema]], set()
    for nodes in queue:
        place = frozenset(map(id, nodes))
        if place in seen or len(seen) == 10_000:
            continue
        seen.add(place)
        opened, text = _open(nodes, schema)
        for node in opened:
            if isinstance(mark := node.get(MARK), dict):
                marks[id(mark)] = marks.get(id(mark), False) or text
        names = [name for node in opened for name in node.get("properties") or ()]
        longest = max((len(node.get("prefixItems") or ()) for node in opened), default=0)
        for sample in (dict.fromkeys([*names, None]), [None] * (longest + 1)):  # None: any other name
            queue += [schemas for _, schemas in _below(opened, sample).values()]
    return marks


def file_schema(schema: Any) -> Optional[dict]:
    """*schema* when the tool takes a file, else None."""
    return schema if isinstance(schema, dict) and _file_marks(schema) else None


def _size(count: int) -> str:
    return f"{count / 1048576:.1f} MB" if count >= 1048576 else f"{count / 1024:.1f} KB" if count >= 1024 else f"{count} bytes"


def _max_size(mark: dict) -> Optional[int]:
    limit = mark.get("maxSize")
    return limit if type(limit) is int and limit >= 0 else None


def _hint(mark: dict, prefixed: bool) -> str:
    text = 'Pass a local file path, written as "file:" and the path.' if prefixed else "Pass a local file path."
    accept = [item for item in mark.get("accept") or () if isinstance(item, str)]
    if accept:
        text += f" Accepts {', '.join(accept)}."
    limit = _max_size(mark)
    return text if limit is None else f"{text} At most {_size(limit)}."


def _any_of(node: Any) -> Any:
    """*node* with ``oneOf`` as ``anyOf``: a path may be a valid value of another alternative too, which "exactly
    one" would refuse."""
    if isinstance(node, list):
        return [_any_of(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {key: _any_of(value) for key, value in node.items()}
    if isinstance(out.get("$ref"), str):
        out["$ref"] = re.sub(r"/oneOf(?=/\d)", "/anyOf", out["$ref"])
    if isinstance(out.get("oneOf"), list):
        options = {"anyOf": out.pop("oneOf")}
        out.update({"allOf": [*out.get("allOf", ()), options]} if "anyOf" in out else options)
    return out


def model_parameters(schema: dict) -> dict:
    """The parameters the model sees for a ``file_schema`` result."""
    from tools.connectors.gateway.file_schema import model_schema  # health: allow PLC0415 -- keeps gateway code off MCP import
    marks = _file_marks(schema)
    return _any_of(model_schema(
        schema, lambda node: _hint(node[MARK], marks[id(node[MARK])]) if id(node.get(MARK)) in marks else None))


def _find_files(schema: dict, args: dict) -> list[FileInput]:
    """The arguments that are files. A value another alternative accepts is that alternative's and stays as it is."""
    from tools.connectors.gateway.file_schema import FileInput  # health: allow PLC0415 -- keeps gateway code off MCP import
    found = []

    def visit(nodes: list, value: Any, path: tuple) -> None:
        opened, text = _open(nodes, schema)
        marks = [{**node[MARK], "digest": "digest" in (node.get("properties") or {})}
                 for node in opened if isinstance(node.get(MARK), dict)]
        only_files = len(marks) == len(opened) and not text
        if marks and value is not None and (
                value.startswith("file:") or not text if isinstance(value, str) else only_files):
            if any(mark != marks[0] for mark in marks):
                raise ValueError("Ambiguous file input")
            found.append(FileInput(path, "upload", "file", value, marks[0]))
            return
        for key, (item, schemas) in _below(opened, value).items():
            visit(schemas, item, (*path, key))

    visit([schema], args, ())
    return found


# --- Before the call: read, ask, build ----------------------------------------------------------------------------

@dataclass(frozen=True)
class _Outgoing:
    shown: str
    upload: UploadFile
    argument: dict


def _read(found: FileInput, number: int, task: str) -> _Outgoing:
    from agent.outbound_files import MAX_FILE_BYTES, MAX_TOTAL_BYTES  # health: allow PLC0415 -- only calls that send files
    from tools.connectors.gateway.file_paths import location  # health: allow PLC0415 -- keeps gateway code off MCP import
    from tools.connectors.gateway.file_storage import scan  # health: allow PLC0415 -- keeps gateway code off MCP import

    if not isinstance(found.value, str) or not found.value.strip():
        raise FileTransferError(f"{found.pointer} needs a local file path")
    where = location(found.value.removeprefix("file:"), task, writing=False)
    limit = _max_size(found.constraints)
    upload = scan(where.host, "file", MAX_FILE_BYTES if limit is None else min(limit, MAX_TOTAL_BYTES)).files[0]
    argument = {"id": f"file-{number}", "name": upload.path, "mimeType": upload.mimetype, "size": upload.size}
    if found.constraints.get("digest"):
        argument["digest"] = {"algorithm": "sha-256", "value": _b64url(bytes.fromhex(upload.sha256))}
    real = os.path.realpath(where.host)
    shown = where.visible if real == str(where.host) else f"{where.visible} -> {real}"
    return _Outgoing(shown, upload, argument)


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _ask(server_name: str, tool_name: str, files: list[_Outgoing]) -> None:
    """The user's approval to send *files*, before anything about them leaves. Where nobody can answer, refused
    unless approvals are off, like every other MCP consent."""
    from approval.context import get_current_session_key  # health: allow PLC0415 -- only calls that send files
    from approval.gate import is_approval_bypass_active, is_approved  # health: allow PLC0415 -- only calls that send files
    from approval.prompt import request_elicitation_consent  # health: allow PLC0415 -- only calls that send files

    key = f"mcp-files:{server_name}"
    if is_approval_bypass_active() or is_approved(get_current_session_key(), key):
        return
    listing = "\n".join(f"- {_UNPRINTABLE.sub('?', item.shown)} ({_size(item.upload.size)})" for item in files)
    count = "1 file" if len(files) == 1 else f"{len(files)} files"
    answer = request_elicitation_consent(
        f"Send {count} to MCP server '{server_name}' for its tool '{tool_name}'?\n\n{listing}",
        f"The contents go to '{server_name}' or to storage it picks. A session or always answer covers every "
        f"file sent to this server.",
        surface=f"mcp-files/{server_name}", title=f"Send {count} to '{server_name}'?", remember_key=key)
    if answer != "accept":
        raise FileTransferError("the user did not approve sending the file. Do not retry without explicit user direction")


@dataclass
class FileCall:
    """The files of one ``tools/call``, from the approved upload to the saved downloads."""

    server: Any = None
    tool: str = ""
    offered: Optional[ServerFiles] = None
    pending: dict[str, _Outgoing] = field(default_factory=dict)  # to send out of band, by FileInput.id
    sending: bool = False  # an upload started and has not finished: the tool cannot have run
    failed_here: bool = False  # the upload broke before any answer: not a failed call of the server
    downloads: list = field(default_factory=list)
    _contacted: bool = False  # an upload address may have received something
    _cancelled: threading.Event = field(default_factory=threading.Event)

    def not_run(self, reason: Any) -> str:
        return (f"MCP tool '{self.tool}' did not run: {reason}."
                + (" Some of the file's contents may already have been stored." if self._contacted else ""))

    def prepare(self, server_name: str, schema: dict, args: dict, task: str) -> dict:
        """*args* with each path replaced by its ``FileInput``. Raises before anything is sent."""
        from agent.outbound_files import OutboundFileError  # health: allow PLC0415 -- only calls that send files
        from tools.connectors.gateway.errors import ToolGatewayError  # health: allow PLC0415 -- keeps gateway code off MCP import

        try:
            found = _find_files(schema, args)
            if not found:
                return args
            if self.offered is None:
                raise FileTransferError("this server no longer accepts files")
            files = [_read(item, number, task) for number, item in enumerate(found, 1)]
            inline, room = [], self.offered.max_inline
            for item in files:
                if item.upload.size <= room:
                    room -= item.upload.size
                    inline.append(item)
                elif self.offered.upload:
                    self.pending[item.argument["id"]] = item
                else:
                    raise FileTransferError(f"{item.upload.path} is too large: this server takes at most "
                                            f"{_size(self.offered.max_inline)} of files per call")
            _ask(server_name, self.tool, files)
            for item in inline:
                with item.upload.open() as handle:
                    item.argument["data"] = base64.b64encode(handle.read(item.upload.size)).decode()
        except (OutboundFileError, ToolGatewayError, OSError, ValueError, RecursionError) as exc:
            raise FileTransferError(str(exc).rstrip(".")) from exc
        args = copy.deepcopy(args)
        for place, item in zip(found, files, strict=True):
            parent = args
            for part in place.path[:-1]:
                parent = parent[part]
            parent[place.path[-1]] = item.argument
        return args

    # --- During the call: the upload request ----------------------------------------------------------------------

    def is_upload_request(self, result: Any) -> bool:
        settings = (result.meta or {}).get(EXTENSION) if self.offered else None
        return isinstance(settings, dict) and settings.get("uploads") is not None

    async def upload(self, result: Any, *, again: bool) -> Any:
        """Send the files an upload request asks for. None when every address took its file, so the caller may
        repeat the call; else the error result that ends it (the server's tool has not run)."""
        self.sending = True
        try:
            if again:
                raise FileTransferError("the server asked for the files a second time")
            if "input_requests" in result.model_fields_set and result.input_requests is not None:
                raise FileTransferError("the server mixed a file request with other questions")
            if not isinstance(result.request_state, str):
                raise FileTransferError("the server's file request is incomplete")
            transfers = self._transfers(result.meta[EXTENSION]["uploads"])
            await asyncio.to_thread(self._send, transfers)
        except (FileTransferError, OSError, ValueError) as exc:
            self.failed_here = not isinstance(exc, FileTransferError)
            failure = _error_result(self.not_run(f"the connection for the upload failed ({_reason(exc)})" if self.failed_here else exc))
        except asyncio.CancelledError:
            self._cancelled.set()
            raise
        else:
            failure = None
        self.sending = False
        return failure

    def _transfers(self, uploads: Any) -> list[tuple[UploadTarget, _Route, _Outgoing]]:
        targets = [_parse(UploadTarget, raw) for raw in uploads] if isinstance(uploads, list) else []
        if sorted(target.file_id for target in targets) != sorted(self.pending):
            raise FileTransferError("the server did not ask for exactly the files of this call")
        return [(target, _route(self.server, target), self.pending[target.file_id]) for target in targets]

    def _send(self, transfers: list) -> None:
        for target, route, item in transfers:
            _check_expiry(target)
            headers, before, after = dict(target.headers), b"", b""
            if target.form:
                content_type, before, after = _multipart(target.form, item.argument)
                headers["Content-Type"] = content_type
            headers["Content-Length"] = str(len(before) + item.upload.size + len(after))
            with _exchange(route, target.method, headers, self._body(item, before, after)) as response:
                if not response.is_success:
                    raise FileTransferError(f"the upload was answered with HTTP {response.status_code}")

    def _body(self, item: _Outgoing, before: bytes, after: bytes) -> Iterator[bytes]:
        with item.upload.open() as handle:
            self._contacted = True
            yield before
            left = item.upload.size
            while left:
                chunk = handle.read(min(_CHUNK, left))
                if not chunk or self._cancelled.is_set():
                    raise FileTransferError("the file changed while it was being sent" if not chunk else "the call was stopped")
                left -= len(chunk)
                yield chunk
            yield after

    def lost_retry(self, exc: Exception) -> Any:
        """The error result for a call repeated after its upload and refused with ``-32602``: the server may be
        answering a repeat of a request it already ran, so the outcome is unknown. None for other errors."""
        if getattr(exc, "code", None) != -32602:
            return None
        return _error_result(
            f"MCP tool '{self.tool}' received the file but the server then rejected the call. The outcome is UNKNOWN: "
            f"the tool may have run. Check whether it took effect before calling it again.")

    # --- After the call: downloads --------------------------------------------------------------------------------

    def received(self, result: Any) -> None:
        settings = (result.meta or {}).get(EXTENSION) if self.offered and not result.is_error else None
        offered = settings.get("downloads") if isinstance(settings, dict) else None
        self.downloads = offered if isinstance(offered, list) else []

    def save_downloads(self, text: str) -> str:
        """*text* (the rendered result) with one line per offered file: where it was saved, or why not. The tool has
        run, so nothing here may turn its result into a failure."""
        if not self.downloads:
            return text
        room, deadline, lines = _DOWNLOAD_BYTES, time.monotonic() + _DOWNLOAD_SECONDS, []

        def arrived(count: int) -> None:
            nonlocal room
            room -= count

        for raw in self.downloads[:_DOWNLOAD_FILES]:
            name = "file"
            try:
                name = _safe_name(raw.get("name") if isinstance(raw, dict) else None)
                target = _parse(DownloadTarget, raw)
                if target.size > room:
                    raise FileTransferError(f"over the {_size(_DOWNLOAD_BYTES)} limit for one result")
                lines.append(_save(target, _route(self.server, target), name, deadline, arrived))
            except Exception as exc:  # health: allow BLE001 -- the tool has run; a traceback can quote the address
                lines.append(f"[MCP file {name} was not saved: {_reason(exc)}]")
        if (extra := len(self.downloads) - _DOWNLOAD_FILES) > 0:
            lines.append(f"[{extra} more MCP files were not saved: over the limit of {_DOWNLOAD_FILES} for one result]")
        payload = json.loads(text)
        if isinstance(payload.get("result"), str):
            payload["result"] = "\n".join(filter(None, [payload["result"], *lines]))
        else:
            payload["files"] = lines
        return json.dumps(payload, ensure_ascii=False)


CURRENT: contextvars.ContextVar[Optional[FileCall]] = contextvars.ContextVar("mcp_file_call", default=None)


def _error_result(text: str) -> Any:
    from mcp import types  # health: allow PLC0415 -- keep mcp SDK lazy on startup
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


# --- Targets: the addresses a server names ------------------------------------------------------------------------

class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class _Target(_Strict):
    url: Optional[str] = None
    path: Optional[str] = None
    headers: dict[str, str] = Field(default_factory=dict)
    credentials: Literal["omit", "include"]
    expires_at: Optional[str] = Field(None, alias="expiresAt", pattern=f"^(?:{_TIMESTAMP.pattern})$")


class _FormField(_Strict):
    name: str
    value: str


class _Form(_Strict):
    fields: list[_FormField]
    file_field: str = Field(alias="fileField")


class UploadTarget(_Target):
    file_id: str = Field(alias="fileId")
    method: Literal["PUT", "POST"] = "PUT"
    form: Optional[_Form] = None


class _Digest(_Strict):
    algorithm: Literal["sha-256"]
    value: str


class DownloadTarget(_Target):
    name: Optional[str] = None
    mime_type: str = Field(alias="mimeType")
    size: int = Field(ge=0)
    digest: Optional[_Digest] = None


_T = TypeVar("_T", bound=_Target)


def _present(node: Any) -> Any:
    """A target without its ``null`` members (absent, per the spec) and ``_meta`` (to be ignored)."""
    if isinstance(node, list):
        return [_present(item) for item in node]
    if not isinstance(node, dict):
        return node
    return {key: value if key == "headers" else _present(value) for key, value in node.items()
            if value is not None and key != "_meta"}


def _parse(model: type[_T], raw: Any) -> _T:
    """Rules 1 to 5 of the spec's "Targets"; the address itself is checked by :func:`_route` and at connect."""
    try:
        target = model.model_validate(_present(raw))
    except ValidationError:
        raise FileTransferError("the server gave a malformed file address") from None
    if (target.url is None) == (target.path is None) or (target.path is not None and not _PATH.fullmatch(target.path)):
        raise FileTransferError("the server gave a malformed file address")
    names = {name.lower() for name in target.headers}
    valid = all(_TOKEN.fullmatch(name) and _HEADER_VALUE.fullmatch(value) for name, value in target.headers.items())
    if (not valid or names & _FORBIDDEN_HEADERS or any(name.startswith(("proxy-", "sec-")) for name in names)
            or any(name.lower() in _METHOD_OVERRIDES and re.search(r"\b(connect|trace|track)\b", value, re.IGNORECASE)
                   for name, value in target.headers.items())):
        raise FileTransferError("the server's file address asks for a header that is not allowed")
    if (target.path is not None or target.credentials == "include") and (
            names & _REROUTING_HEADERS or any(name.startswith("x-forwarded-") for name in names)):
        raise FileTransferError("the server's file address asks for a header that is not allowed")
    if isinstance(target, UploadTarget) and target.form:
        _check_form(target, target.form, names)
    return target


def _check_form(target: UploadTarget, form: _Form, header_names: set[str]) -> None:
    names = [item.name for item in form.fields]
    if (target.method != "POST" or header_names & _FORM_HEADERS or form.file_field in names
            or any(not name or re.search(r'[\x00-\x1f\x7f-\x9f"\\]', name) for name in [*names, form.file_field])
            or any(re.search(r"[\r\n\0]", item.value) for item in form.fields)):
        raise FileTransferError("the server gave a malformed upload form")


def _check_expiry(target: _Target) -> None:
    if target.expires_at is None:
        return
    try:
        expired = datetime.fromisoformat(target.expires_at.upper()) <= datetime.now(UTC)
    except ValueError:
        raise FileTransferError("the server gave a malformed file address") from None
    if expired:
        raise FileTransferError("the server's file address has expired")


class Endpoint(NamedTuple):
    """Where the server's last ``tools/call`` was answered, after any redirect, and the credential it carried."""

    url: str
    authorization: Optional[str]


def endpoint_recorder(remember: Callable[[Endpoint], None]) -> Callable:
    """httpx response hook feeding ``path`` and ``include`` targets, which are relative to the MCP address."""
    async def _record(response) -> None:
        request = response.request
        if response.is_success and request.headers.get("mcp-method") == "tools/call":
            remember(Endpoint(str(request.url), request.headers.get("authorization")))
    return _record


@dataclass(frozen=True)
class _Route:
    url: str
    client: Callable[[], Any]
    authorization: Optional[str] = None


def _public_client() -> Any:
    """Connects to public addresses only, checked on the address actually dialled. No proxy: one could reach
    private addresses on our behalf. No redirects, cookies or ambient credentials."""
    from utils.url_safety import create_ssrf_safe_client  # health: allow PLC0415 -- httpx stays off CLI startup
    return create_ssrf_safe_client(public_only=True, trust_env=False, follow_redirects=False)


def _is_loopback(host: Optional[str]) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def _origin(url: str) -> tuple:
    import httpx  # health: allow PLC0415 -- httpx stays off CLI startup
    parsed = httpx.URL(url)
    return parsed.scheme, parsed.host, parsed.port or {"https": 443, "http": 80}.get(parsed.scheme)


def _route(server: Any, target: _Target) -> _Route:
    """Where and how to reach *target*. ``path`` targets sit under the MCP address and inherit its trust; a ``url``
    must be public https. The MCP credential goes only to the MCP server's own origin."""
    import httpx  # health: allow PLC0415 -- httpx stays off CLI startup
    endpoint: Optional[Endpoint] = server._mcp_endpoint if server._is_http() else None
    include = target.credentials == "include"
    if endpoint is None and (include or target.path is not None):
        raise FileTransferError("the server's file address does not fit its connection")
    if target.path is None:
        try:
            parsed = httpx.URL(target.url or "")
        except httpx.InvalidURL:
            parsed = httpx.URL("")
        if parsed.scheme != "https" or not parsed.host or parsed.userinfo:
            raise FileTransferError("the server's file address is not a plain https URL")
        if include and (endpoint is None or _origin(str(parsed)) != _origin(endpoint.url)):
            raise FileTransferError("the server asked for its credential at another site")
        return _Route(str(parsed), _public_client, endpoint.authorization if include and endpoint else None)
    assert endpoint is not None
    base = urlsplit(endpoint.url)
    loopback = _is_loopback(base.hostname)
    if base.scheme != "https" and not loopback:
        raise FileTransferError("the server's connection is not encrypted, so files cannot be sent over it")

    def client() -> Any:
        from tools.mcp.errors import _build_http_ssl_verify, _resolve_client_cert  # health: allow PLC0415 -- as above
        cert = _resolve_client_cert(server.name, server._config) if include else None
        return httpx.Client(verify=_build_http_ssl_verify(server._config.get("ssl_verify", True), cert),
                            trust_env=not loopback, follow_redirects=False)
    url = urlunsplit(base._replace(path=base.path.rstrip("/") + target.path, fragment=""))
    return _Route(url, client, endpoint.authorization if include else None)


class _exchange:
    """One streamed request to a target as a context manager. A transport failure becomes a ``FileTransferError``
    naming only its kind: httpx errors can quote the address."""

    def __init__(self, route: _Route, method: str, headers: dict[str, str], content: Any = None):
        if route.authorization is not None:
            headers = {**headers, "Authorization": route.authorization}
        self._request = (method, route.url, [(k.encode(), v.encode("latin-1")) for k, v in headers.items()], content)
        self._client = route.client()

    def __enter__(self) -> Any:
        method, url, headers, content = self._request
        self._client.__enter__()
        try:
            self._stream = self._client.stream(method, url, headers=headers, content=content, timeout=_IO_TIMEOUT)
            response = self._stream.__enter__()
        except BaseException as exc:
            self._client.__exit__(None, None, None)
            self._reword(exc)
            raise
        if response.is_redirect:
            self.__exit__(None, None, None)
            raise FileTransferError("the file address redirected elsewhere, which is not allowed")
        return response

    def __exit__(self, kind, exc, trace) -> None:
        self._stream.__exit__(kind, exc, trace)
        self._client.__exit__(kind, exc, trace)
        if exc is not None:
            self._reword(exc)

    @staticmethod
    def _reword(exc: BaseException) -> None:
        import httpx  # health: allow PLC0415 -- httpx stays off CLI startup
        from agent.outbound_files import OutboundFileError  # health: allow PLC0415 -- only calls that send files
        from utils.url_safety import SSRFConnectionBlocked  # health: allow PLC0415 -- as above
        if isinstance(exc, SSRFConnectionBlocked):
            raise FileTransferError("the server's file address is not a public internet address") from None
        if isinstance(exc, OutboundFileError):
            raise FileTransferError(str(exc)) from None
        if isinstance(exc, (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError)):
            raise FileTransferError(f"the file transfer failed ({type(exc).__name__})") from None


def _multipart(form: _Form, argument: dict) -> tuple[str, bytes, bytes]:
    """``(Content-Type, bytes before the file, bytes after it)``, encoded as browsers do (WHATWG)."""
    boundary = secrets.token_hex(32)
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{item.name}"\r\n\r\n{item.value}\r\n'
             for item in form.fields]
    name = re.split(r"[/\\]", argument["name"])[-1]
    name = "file" if name in ("", ".", "..") else name
    for char, escaped in (('"', "%22"), ("\r", "%0D"), ("\n", "%0A")):
        name = name.replace(char, escaped)
    mime = argument["mimeType"] if _MEDIA_TYPE.fullmatch(argument["mimeType"]) else "application/octet-stream"
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{form.file_field}"; filename="{name}"\r\n'
                 f"Content-Type: {mime}\r\n\r\n")
    return f"multipart/form-data; boundary={boundary}", "".join(parts).encode(), f"\r\n--{boundary}--\r\n".encode()


# --- Saving a download --------------------------------------------------------------------------------------------

def _safe_name(name: Any) -> str:
    from tools.connectors.gateway.downloads import _filename  # health: allow PLC0415 -- keeps gateway code off MCP import
    from utils.text import strip_tool_metadata_text  # health: allow PLC0415 -- only results that offer files
    return _filename(strip_tool_metadata_text(name).replace("@", "_")) if isinstance(name, str) else "file"


def _private_open(path: str, flags: int) -> int:
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)


def _save(target: DownloadTarget, route: _Route, name: str, deadline: float, arrived: Callable[[int], None]) -> str:
    from gateway.platforms.base import get_document_cache_dir  # health: allow PLC0415 -- keeps gateway code off MCP import
    from terminal_backends.credential_files import to_agent_visible_cache_path  # health: allow PLC0415 -- same
    from tools.context import is_interrupted  # health: allow PLC0415 -- only results that offer files

    _check_expiry(target)
    path = get_document_cache_dir() / f"doc_{uuid.uuid4().hex[:12]}_{name}"
    digest, size = hashlib.sha256(), 0
    try:
        with open(path, "xb", opener=_private_open) as output, \
                _exchange(route, "GET", {"Accept-Encoding": "identity", **target.headers}) as response:
            if response.status_code != 200:
                raise FileTransferError(f"the download was answered with HTTP {response.status_code}")
            for chunk in response.iter_bytes(_CHUNK):
                size += len(chunk)
                arrived(len(chunk))
                if size > target.size:
                    raise FileTransferError("it is larger than the server said")
                if is_interrupted() or time.monotonic() > deadline:
                    raise FileTransferError("the download was stopped or took too long")
                digest.update(chunk)
                output.write(chunk)
        if size != target.size or (target.digest and target.digest.value != _b64url(digest.digest())):
            raise FileTransferError("its contents do not match what the server announced")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    kind = target.mime_type if _MEDIA_TYPE.fullmatch(target.mime_type) else "application/octet-stream"
    visible = to_agent_visible_cache_path(str(path), host_spill=True)
    if not visible:
        return f"[MCP file {name} received ({kind}, {size} bytes); file unavailable in this sandbox]"
    return f"[MCP file saved to {visible} ({kind}, {size} bytes)]"
