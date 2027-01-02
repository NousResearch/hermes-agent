"""Keep local file arguments with their call and send only staged descriptors to the gateway. A tool the
gateway no longer lists goes to execute unchanged, so the gateway's own refusal reaches the model."""
from __future__ import annotations

import copy
import fnmatch
import logging
import sqlite3
import threading
import time
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from gateway.session_context import bound_session_key
from tools.connectors.event_inbox import event_inbox, inbox_path
from tools.user_device.transfer import device_transfer, device_transfers_available
from tools.connectors.gateway.client import agent_off, agent_off_result, return_to_args
from agent.outbound_files import OutboundFileError, UploadScan
from tools.connectors.gateway import wire
from tools.connectors.gateway.downloads import Destination, save_outputs
from tools.connectors.gateway.errors import ToolGatewayError, after_gateway_answer, carries_gateway_answer
from tools.connectors.gateway.file_paths import Location, location, require_target
from tools.connectors.gateway.file_schema import FileInput, model_schema, walk_file_inputs
from tools.connectors.gateway.file_storage import entries, scan, stage, upload_files
from tools.connectors.gateway.merge import UNANSWERED_SEND, CallTrace, PlannedCall
from tools.connectors.gateway.names import parse_connector_name, vendor_slug_candidates
from tools.connectors.gateway.wire import CONNECTOR_FILE_MAX_BYTES
from tools.managed_gateway_identity import calling_profile
from tools.user_device.routes import DeviceRequestError

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class FileSchema:
    schema: dict
    downloadable: bool | None
    expires: float
    needs_chat: bool

    @property
    def properties(self) -> dict:
        return self.schema.get("properties") or {}

    @property
    def add_target(self) -> bool:
        return self.downloadable is True and "pull_to" not in self.properties


_FILE_INPUTS: dict[str, FileSchema] = {}
_LOCK = threading.Lock()


def _remember(name: str, schema: dict, downloadable: bool | None, requires_context: Sequence[str] | None) -> FileSchema:
    needs_chat = "chat" in (requires_context or ())
    with _LOCK:
        previous = _FILE_INPUTS.get(name)
        if (previous and previous.expires > time.monotonic() and previous.schema == schema and downloadable is None
                and previous.needs_chat == needs_chat):
            return previous
        if len(_FILE_INPUTS) >= 512:
            _FILE_INPUTS.pop(next(iter(_FILE_INPUTS)))
        value = FileSchema(schema, downloadable, time.monotonic() + 300, needs_chat)
        _FILE_INPUTS[name] = value
        return value


def model_parameters(name: str, input_schema: Any, downloadable: bool | None = None,
                     task_id: str | None = None, *, requires_context: Sequence[str] | None) -> dict[str, Any]:
    if not isinstance(input_schema, dict):
        return {}
    spec = _remember(name, input_schema, downloadable, requires_context)
    params = model_schema(input_schema)
    if spec.add_target:
        params.setdefault("properties", {})["pull_to"] = {
            "type": "string", "description": "Save the returned files in this directory without overwriting files."}
    if task_id and "device" not in spec.properties and (spec.add_target or params != input_schema or "pull_to" in spec.properties):
        if device_transfers_available(task_id):
            params.setdefault("properties", {})["device"] = {
                "type": "string", "enum": ["agent", "user"],
                "description": "Use agent files by default, or user for files on the connected computer. For downloads specify pull_to."}
    return params


def _schema(client, plan: PlannedCall) -> FileSchema | None:
    """The call's input schema, or None when the gateway does not list the tool for this account."""
    cached = _FILE_INPUTS.get(plan.name)
    if cached and cached.expires > time.monotonic() and not ("pull_to" in plan.arguments and cached.downloadable is None):
        return cached
    parsed = parse_connector_name(plan.name)
    if parsed is None:
        return None
    candidates = vendor_slug_candidates(parsed.connector, parsed.tool)
    found = client.schemas(list(candidates))
    if row := next((found["schemas"][slug] for slug in candidates if slug in found["schemas"]), None):
        return _remember(plan.name, row["input_schema"], row.get("file_downloadable"), row.get("requires_context"))
    if set(candidates).isdisjoint(found["not_found"]):
        raise ToolGatewayError("The gateway did not say whether this account may use this tool. Retry the call "
                               "once; if it repeats, access may have been removed.", code="POLICY_UNAVAILABLE")
    return None


def _chat_id() -> str:
    """The random ID of the calling chat, saved before the call that carries it; "none" outside a chat."""
    if not (session_key := bound_session_key()):
        return "none"
    try:
        return event_inbox(inbox_path()).chat_id_for(calling_profile(), session_key)
    except (sqlite3.Error, OSError) as exc:
        raise ToolGatewayError("Hermes could not save which chat this call belongs to, so it was not sent.",
                               code="CHAT_NOT_SAVED") from exc


def _triggers_may_have_changed() -> None:
    try:
        event_inbox(inbox_path()).ask_again()
    except (sqlite3.Error, OSError):
        logger.exception("the gateway was not told that a trigger may have changed")


@dataclass(frozen=True)
class PreparedCall:
    plan: PlannedCall
    target: Destination | None = None
    device: Callable[[dict], dict] | None = None
    skipped: tuple[str, ...] = ()
    # Whether the gateway answered a staging request for the call's files (CallTrace.staging_answered).
    staged: bool = False


@dataclass(frozen=True)
class Source:
    field: FileInput
    files: list[wire.StageEntry]
    skipped: tuple[str, ...]
    local: UploadScan | None


def _source(field: FileInput, task: str, device) -> Source:
    if device:
        result = device({"operation": "scan", "path": field.value, "mode": field.mode})
        files = [wire.StageEntry.model_validate(item) for item in result["files"]]
        return Source(field, files, tuple(result["skipped"]), None)
    path = location(field.value, task, writing=False)
    local = scan(path.host, field.mode)
    return Source(field, entries(local), local.skipped, local)


def _request(plan: PlannedCall, source: Source) -> wire.ConnectorFileStageRequest:
    limits = source.field.constraints
    total = sum(item.size for item in source.files)
    if len(source.files) > limits.get("maxFiles", wire.TREE_MAX_FILES) or total > limits.get("maxBytes", wire.TREE_MAX_BYTES):
        raise ToolGatewayError("Files exceed tool limits.", code="TREE_TOO_LARGE")
    for item in source.files:
        if item.size > limits.get("maxFileBytes", CONNECTOR_FILE_MAX_BYTES):
            raise ToolGatewayError("File exceeds tool limit.", code="FILE_TOO_LARGE")
        if limits.get("types") and not any(fnmatch.fnmatchcase(item.mimetype, t) for t in limits["types"]):
            raise ToolGatewayError("This file type is not accepted.", code="FILE_TYPE_NOT_ALLOWED")
    return wire.ConnectorFileStageRequest(toolkit=plan.connector.lower(), tool=plan.tool, mode=source.field.mode,
                                          input=source.field.pointer, files=source.files, totalBytes=total)


def _upload(client, request, source, device):
    staged = stage(client, request)
    # Checking and uploading the staging answer's manifest (its storage addresses and headers) follow
    # that answer: a failure there carries it, even one coded like a local refusal.
    with after_gateway_answer():
        if staged.uploads:
            if not source.local:
                device({"operation": "upload", "path": source.field.value, "mode": source.field.mode,
                        "uploads": [item.model_dump(by_alias=True) for item in staged.uploads]})
            else:
                try:
                    upload_files(client, source.local, staged.uploads)
                except ToolGatewayError as exc:
                    if exc.code in wire.FILE_ERROR_FAMILIES:
                        raise
                    raise ToolGatewayError("Could not upload the file to storage. Retry the call.",
                                           code="FILE_UPLOAD_FAILED") from exc
        return staged.model_dump(by_alias=True)["descriptor"]


def _parent(args: Any, field: FileInput) -> Any:
    for part in field.path[:-1]:
        args = args[part]
    return args


def _target(args, field: FileInput, task: str, device) -> Destination:
    parent = _parent(args, field)
    key = field.path[-1]
    if isinstance(key, int):
        parent[key] = None
    else:
        del parent[key]
    if device:
        return Destination(Location(field.value, Path()), field.mode)
    folder = location(field.value, task, writing=True)
    require_target(folder, directory=field.mode == "directory")
    return Destination(folder, field.mode)


def prepare(client, plan: PlannedCall, task: str, stack: ExitStack) -> PreparedCall:
    if not plan.arguments.keys() - {"connector_alias"}:
        return PreparedCall(plan)
    spec = _schema(client, plan)
    if spec is None:
        if plan.arguments.keys() & {"pull_to", "device"}:
            raise ToolGatewayError("The gateway does not list this tool for this account, so its files cannot be "
                                   "transferred. Access may have been removed; tell the user.", code="TOOL_NOT_ALLOWED")
        return PreparedCall(plan)
    args = copy.deepcopy(plan.arguments)
    device_name = args.pop("device", "agent") if "device" not in spec.properties else "agent"
    fields = walk_file_inputs(spec.schema, args)
    native = any(f.kind == "download" for f in fields)
    if spec.add_target and "pull_to" in args:
        fields.append(FileInput(("pull_to",), "download", "file", args["pull_to"], {}))
    elif "pull_to" in args and "pull_to" not in spec.properties:
        raise ToolGatewayError("Tool has no declared download.", code="PULL_TARGET_NOT_ALLOWED")
    if any(not isinstance(f.value, str) or not f.value.strip() for f in fields):
        raise ToolGatewayError("File inputs require a local path.", code="FILE_NOT_ALLOWED")
    if device_name not in ("agent", "user") or (device_name == "user" and not fields):
        raise ToolGatewayError("Choose files or a download destination on the selected device.", code="FILE_NOT_ALLOWED")
    device = None
    if device_name == "user":
        device = stack.enter_context(device_transfer(task, plan.name, [f.value for f in fields]))
    targets = [f for f in fields if f.kind == "download"]
    if len(targets) > 1:
        raise ToolGatewayError("Choose one download destination.", code="PULL_TARGET_NOT_ALLOWED")
    target = _target(args, targets[0], task, device) if targets else None
    if native:
        args["materialize"] = True
    sources = [_source(f, task, device) for f in fields if f.kind == "upload"]
    chat = _chat_id() if spec.needs_chat else None  # before the uploads: without it nothing is sent
    requests = [_request(plan, source) for source in sources]
    for index, (source, request) in enumerate(zip(sources, requests, strict=True)):
        with after_gateway_answer(index > 0):  # an earlier input's staging was answered
            _parent(args, source.field)[source.field.path[-1]] = _upload(client, request, source, device)
    return PreparedCall(replace(plan, arguments=args, chat=chat), target, device, tuple(p for s in sources for p in s.skipped),
                        staged=bool(sources))


def _failure(exc: Exception, default: str) -> dict:
    if isinstance(exc, DeviceRequestError):
        code, message = getattr(exc, "reason", default), exc.message
    elif isinstance(exc, (OutboundFileError, ToolGatewayError)):
        code, message = exc.code, str(exc)
    else:
        code, message = default, "Cannot transfer files for this call. Check the paths and tool schema."
    error = {"code": code, "message": message, "family": wire.execute_error_family(code) or "backend"}
    if code == "FILE_NOT_ALLOWED":
        error["hint"] = "Pass a permitted local file path."
    if paths := getattr(exc, "paths", ()):
        error["details"] = {"paths": list(paths[:50])}
    return {"data": None, "error": error}


_TRANSIENT_STATUSES = frozenset({429, 502, 503, 504})
RAN_OUTPUT_NOT_SAVED_HINT = (
    "The call already ran in the app; only saving its output here failed. Do not repeat the call.")


def _prepare_failure(exc: Exception, trace: CallTrace) -> dict:
    result = _failure(exc, "FILE_UPLOAD_FAILED")
    if not carries_gateway_answer(exc):
        # The call was not sent, and no gateway answer refused or preceded the failure: a check on this
        # computer (a missing or refused file, a target, the device) failed before any staging answer,
        # or a preparation request (a cold schema lookup, staging) got no response. Like an unanswered
        # send, it says nothing about the account, so it leaves the record a sibling's pending card names alone.
        trace.account_unreported = UNANSWERED_SEND
    if not isinstance(exc, ToolGatewayError):
        return result
    transient = exc.status in _TRANSIENT_STATUSES or exc.code == "TRANSPORT_ERROR"
    if not transient and exc.status is None:
        return result
    error = result["error"]
    if transient:
        wait = getattr(exc, "retry_after", None)
        error.setdefault("hint", f"Temporary failure. Retry the call once{f' after {wait:g} seconds' if wait else ''}.")
    else:
        error.setdefault("hint", "This file transfer failed. Do not retry it unchanged; tell the user the code, "
                                 "message and request_id.")
    if exc.request_id:
        error.setdefault("details", {})["request_id"] = exc.request_id
    return result


_FAILURES = (ToolGatewayError, OutboundFileError, DeviceRequestError, OSError, ValueError, RecursionError)


def execute_with_files(client, planned: list[PlannedCall], task_id: str | None, *,
                       before_send: Callable[[], str | None] | None = None,
                       traces: list[CallTrace] | None = None) -> list:
    """``before_send`` goes to ``client.execute``, which runs it before every execute transmission,
    after the files are staged. A refusal raises :class:`~tools.connectors.gateway.errors.SendRefused`
    and unwinds the local staging; files already uploaded stay in gateway storage. A refused first
    send means the call did not run; a refused retry stops only the replay, and the earlier
    transmission may have run it (``SendRefused.after_uncertain_send``).

    *traces* (one per planned call) record what each call's request proved; the client fills those of
    the calls it sends."""
    traces = traces if traces is not None else [CallTrace() for _ in planned]
    task = task_id or "default"
    results: list[dict | None] = [None] * len(planned)
    runnable = []
    off = agent_off()
    with ExitStack() as stack:
        for slot, plan in enumerate(planned):
            if plan.connector.lower() in off:
                # Refused here before any file is staged or the call is sent: it says nothing about the account.
                results[slot], traces[slot].account_unreported = agent_off_result(plan), UNANSWERED_SEND
                continue
            try:
                runnable.append((slot, prepare(client, plan, task, stack)))
            except _FAILURES as exc:
                results[slot] = _prepare_failure(exc, traces[slot])
        if not runnable:
            return results
        for slot, call in runnable:
            traces[slot].staging_answered = call.staged
        try:
            remote = client.execute([call.plan for _, call in runnable], before_send=before_send,
                                    traces=[traces[slot] for slot, _ in runnable], **return_to_args())
        finally:
            if any(call.plan.chat for _, call in runnable):
                _triggers_may_have_changed()
        for (slot, call), result in zip(runnable, remote or ()):
            try:
                saved = save_outputs(client, result, call.target, call.device, task)
                if call.skipped and isinstance(saved.get("data"), dict):
                    saved["data"] = {**saved["data"], "skipped": list(call.skipped[:50])}
                results[slot] = saved
            except _FAILURES as exc:
                # The app already ran the call; only bringing its output here failed. Any repair the failure
                # names (a pull_to, a permitted path) would mean running the call again.
                failed = _failure(exc, "DOWNLOAD_FAILED")
                failed["error"]["hint"] = RAN_OUTPUT_NOT_SAVED_HINT
                results[slot] = failed
    return results