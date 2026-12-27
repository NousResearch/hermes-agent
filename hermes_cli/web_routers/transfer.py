"""Hermes Cloud transfer: carry a backup from one dashboard to another over JSON, then restore it,
or add a computer's agents (profiles) beside the cloud machine's own (the ``/api/ops/transfer/pack``
and ``/api/ops/transfer/profiles`` routes at the end).

A client with JSON-only transport (the Desktop's OAuth connections, the Webapp's relayed ones)
reads a backup off the source in base64 slices and appends each slice to an upload on the
receiving agent, holding one slice at a time. The receiving side restores the finished upload
with ``hermes import --keep-host`` (``hermes_cli.backup_keep_host``).

Every request body is bounded before it is buffered (:func:`_bounded_json`): FastAPI would otherwise
read a JSON body of any size into memory before a model sees it.
"""

import asyncio
import base64
import binascii
import contextlib
import json
import logging
import os
import secrets
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request

from hermes_cli.web_routers._common import destructive_profile

router = APIRouter()
_log = logging.getLogger(__name__)

CHUNK_MAX = 8 * 1024 * 1024
# A whole Hermes home (state.db, media) can be many GB; the managed-file upload cap is 100 MB.
TRANSFER_MAX_BYTES = 32 * 1024 ** 3
# One chunk in base64 plus the JSON around it.
_BODY_MAX = CHUNK_MAX * 4 // 3 + 4096
_UPLOAD_PREFIX = "transfer-upload-"
_UPLOAD_ID_LEN = 24
_UPLOAD_STALE_SECONDS = 3600


def _backups(profile: Optional[str]) -> Path:
    from hermes_cli.web_routers.ops import _dashboard_backup_dir
    return _dashboard_backup_dir(profile)


async def _bounded_json(request: Request) -> dict[str, Any]:
    """The request's JSON object, refused with 413 past :data:`_BODY_MAX` before it is buffered."""
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid Content-Length")
    if declared > _BODY_MAX:
        raise HTTPException(status_code=413, detail="Chunk is too large")
    body = bytearray()
    async for part in request.stream():
        body.extend(part)
        if len(body) > _BODY_MAX:
            raise HTTPException(status_code=413, detail="Chunk is too large")
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        raise HTTPException(status_code=400, detail="Body is not JSON")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Body is not a JSON object")
    return data


def _upload_path(profile: Optional[str], upload_id: str) -> Path:
    if len(upload_id) != _UPLOAD_ID_LEN or not all(c in "0123456789abcdef" for c in upload_id):
        raise HTTPException(status_code=404, detail="Unknown upload")
    return _backups(profile) / f"{_UPLOAD_PREFIX}{upload_id}.zip"


def _read_chunk(target: Path, offset: int, length: int) -> dict[str, Any]:
    size = target.stat().st_size
    with target.open("rb") as handle:
        handle.seek(offset)
        data = handle.read(length)
    return {"data": base64.b64encode(data).decode("ascii"), "offset": offset, "size": size,
            "done": offset + len(data) >= size}


@router.get("/api/ops/backup/chunk")
async def read_dashboard_backup_chunk(archive: str, offset: int = 0, length: int = CHUNK_MAX,
                                      profile: Optional[str] = None):
    """One base64 slice of a backup this dashboard wrote."""
    from hermes_cli.web_routers.ops import _dashboard_backup_path
    if offset < 0 or not 0 < length <= CHUNK_MAX:
        raise HTTPException(status_code=400, detail="offset/length out of range")
    target = _dashboard_backup_path(archive, profile)
    return await asyncio.to_thread(_read_chunk, target, offset, length)


# One writer per upload: a late request for a chunk the client already retried must not interleave.
_UPLOAD_LOCKS: dict[str, threading.Lock] = {}
_UPLOAD_LOCKS_GUARD = threading.Lock()


def _upload_lock(path: Path) -> threading.Lock:
    with _UPLOAD_LOCKS_GUARD:
        return _UPLOAD_LOCKS.setdefault(path.name, threading.Lock())


def _append(path: Path, offset: int, data: bytes, create: bool) -> int:
    """Write ``data`` at ``offset``; return the size. Nothing is ever truncated: a retried chunk
    (offset below the size) must match the bytes already there, so a late duplicate cannot cut
    off the chunks written after it."""
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    with _upload_lock(path), path.open("r+b") as handle:
        received = handle.seek(0, os.SEEK_END)
        if offset > received:
            raise HTTPException(status_code=409, detail={"code": "offset_gap", "received": received,
                                                         "message": f"offset_gap: received {received}"})
        if offset + len(data) > TRANSFER_MAX_BYTES:
            raise HTTPException(status_code=413, detail="The backup is too large to transfer")
        handle.seek(offset)
        held = handle.read(len(data))
        if held != data[:len(held)]:
            raise HTTPException(status_code=409, detail="The chunk differs from the bytes already received")
        handle.write(data[len(held):])
        return max(received, handle.tell())


@router.post("/api/ops/transfer/chunk")
async def append_transfer_chunk(request: Request, profile: Optional[str] = None):
    """Append one base64 chunk to a transfer upload; ``upload_id`` empty at offset 0 starts one."""
    profile = destructive_profile(profile, "POST /api/ops/transfer/chunk")
    body = await _bounded_json(request)
    offset, upload_id = body.get("offset"), str(body.get("upload_id") or "")
    if not isinstance(offset, int) or offset < 0:
        raise HTTPException(status_code=400, detail="offset must be a non-negative integer")
    try:
        data = base64.b64decode(str(body.get("data") or ""), validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="data is not base64")
    if len(data) > CHUNK_MAX:
        raise HTTPException(status_code=413, detail="Chunk is too large")
    create = not upload_id
    if create:
        # The restore at the end would refuse; refuse before a many-GB upload instead.
        from hermes_cli.web_routers.ops import refuse_without_config_file
        refuse_without_config_file("Receiving a transfer")
        if offset:
            raise HTTPException(status_code=400, detail="A new upload starts at offset 0")
        upload_id = secrets.token_hex(_UPLOAD_ID_LEN // 2)
    path = _upload_path(profile, upload_id)
    if not create and not path.is_file():
        raise HTTPException(status_code=404, detail="Unknown upload")
    received = await asyncio.to_thread(_append, path, offset, data, create)
    if create:  # a canceled or failed transfer never reaches restore, which also prunes
        await asyncio.to_thread(_prune_uploads, path)
    return {"upload_id": upload_id, "received": received}


@router.post("/api/ops/transfer/restore")
async def restore_transfer(request: Request, profile: Optional[str] = None):
    """Restore a finished transfer upload with ``hermes import --keep-host --messaging-off
    --routines-paused``: the agent's bots arrive switched off and its scheduled jobs paused, so the
    computer it came from keeps answering and stays the only one running each routine."""
    from hermes_cli.web_routers.ops import _spawn_import
    profile = destructive_profile(profile, "POST /api/ops/transfer/restore")
    body = await _bounded_json(request)
    path, size = _upload_path(profile, str(body.get("upload_id") or "")), body.get("size")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Unknown upload")
    received = path.stat().st_size
    if not isinstance(size, int) or received != size:
        raise HTTPException(status_code=409, detail=f"The upload holds {received} bytes, not {size}")
    if not await asyncio.to_thread(zipfile.is_zipfile, path):
        path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="The upload is not a valid zip file")
    request_key = body.get("request_key")
    started = _spawn_import(str(path), True, profile, keep_host=True, messaging_off=True, routines_paused=True,
                            request_key=request_key if isinstance(request_key, str) else None)
    await asyncio.to_thread(_prune_uploads, path)
    return {**started, "archive": str(path), "keep_host": True}


def _prune_uploads(current: Path) -> None:
    """Drop earlier uploads (restored or abandoned) untouched for an hour; a live one is kept."""
    for path in current.parent.glob(f"{_UPLOAD_PREFIX}*.zip"):
        with contextlib.suppress(OSError):
            if path != current and time.time() - path.stat().st_mtime > _UPLOAD_STALE_SECONDS:
                path.unlink()



# --- agents side by side: /api/ops/transfer/pack on the computer, /api/ops/transfer/profiles on the cloud ---

_PACK_PREFIX = "transfer-profiles-"
_PROFILES_KIND = "profiles"
# What each in-process profile import printed, by action id (the record holds its outcome).
_PROFILE_LINES: dict[str, list[str]] = {}
# The upload each run reads, by action id: a replayed start never deletes it. (After a restart the
# run's worker is gone and its upload with it, so this process's memory is enough.)
_RUN_UPLOADS: dict[str, str] = {}


def _machine_home() -> Path:
    """The default home: its import record is the reservation a replace takes, and agents added
    beside the machine's own are published machine-wide, whatever ``?profile=`` a request names."""
    from hermes_cli.web_routers.import_ops import profile_home
    return profile_home("default")


@router.post("/api/ops/transfer/pack")
async def pack_transfer_profiles(request: Request, profile: Optional[str] = None):
    """This computer's agents *profiles* packed for a cloud machine (``hermes_cli.profile_transfer``),
    written to this dashboard's backups folder; a client reads it with ``/api/ops/backup/chunk``
    and drops it with ``/api/ops/transfer/pack/discard``. Nothing in the profiles changes."""
    from hermes_cli.profile_transfer import pack_profiles
    body = await _bounded_json(request)
    names = body.get("profiles")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise HTTPException(status_code=400, detail="profiles must be a non-empty list of agent names")
    out = _backups(profile) / f"{_PACK_PREFIX}{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(4)}.tar"
    try:
        packed = await asyncio.to_thread(pack_profiles, names, out)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await asyncio.to_thread(_prune_packs, out)
    return {"archive": str(out), "size": out.stat().st_size,
            "profiles": [{"name": p.name, "display_name": p.display_name, "sign_ins": list(p.sign_ins)}
                         for p in packed]}


@router.post("/api/ops/transfer/pack/discard")
async def discard_transfer_pack(request: Request, profile: Optional[str] = None):
    """Delete a pack once it was sent: it holds the agents' API keys."""
    from hermes_cli.web_routers.ops import _dashboard_backup_path
    body = await _bounded_json(request)
    target = _dashboard_backup_path(str(body.get("archive") or ""), profile)
    if not target.name.startswith(_PACK_PREFIX):
        raise HTTPException(status_code=403, detail="Not a transfer pack")
    target.unlink(missing_ok=True)
    return {"ok": True}


def _prune_packs(current: Path) -> None:
    for path in current.parent.glob(f"{_PACK_PREFIX}*.tar"):
        with contextlib.suppress(OSError):
            if path != current and time.time() - path.stat().st_mtime > _UPLOAD_STALE_SECONDS:
                path.unlink()


@router.get("/api/ops/transfer/profiles")
async def list_receivable_names(profile: Optional[str] = None):
    """The names a new agent here cannot take (``default`` and everything under ``profiles/``), and
    this machine's host name as a slug (a sender suggests ``<agent>-<host>`` for a name taken there)."""
    from hermes_cli.profile_transfer import host_slug
    from hermes_cli.profile_transfer_receive import machine_profile_names
    return {"names": await asyncio.to_thread(machine_profile_names), "host": host_slug()}


def _wanted(raw: Any) -> list[tuple[str, str]]:
    """``[(archive_root, canonical name)]`` from a request, refused (400) when a name is invalid,
    ``default``, or used twice."""
    from hermes_cli.profile_transfer import valid_name
    if not isinstance(raw, list) or not raw:
        raise HTTPException(status_code=400, detail="profiles must be a non-empty list")
    wanted: list[tuple[str, str]] = []
    for item in raw:
        root, name = (item.get("archive_root"), item.get("name")) if isinstance(item, dict) else (None, None)
        canon = valid_name(name) if isinstance(name, str) else None
        if not isinstance(root, str) or not root or canon is None:
            raise HTTPException(status_code=400, detail=f"{name!r} cannot name a new agent here")
        if canon in {c for _, c in wanted}:
            raise HTTPException(status_code=400, detail=f"{canon} is chosen for two agents")
        wanted.append((root, canon))
    return wanted


def _run_receive(home: Path, action_id: str, path: Path, wanted: list[tuple[str, str]]) -> None:
    from hermes_cli import import_record
    from hermes_cli.profile_transfer_receive import Received, receive_profiles
    lines = _PROFILE_LINES.setdefault(action_id, [])
    result, code = Received(), 1  # one result for the whole run: what was added survives a later error
    try:
        receive_profiles(path, wanted, lines.append, run_id=action_id, result=result,
                         on_change=lambda now: import_record.update_entry(home, action_id, result=now.as_dict()))
        code = 0  # each agent's own failure is in result.failed; the ones before and after it were added
    except Exception as exc:  # health: allow BLE001 -- the thread's boundary: logged, and reported in its status
        _log.exception("Adding transferred agents failed")
        lines.append(f"The transfer could not be read: {exc}")
    finally:
        import_record.update_entry(home, action_id, result=result.as_dict(), exit_code=code)
        path.unlink(missing_ok=True)


@router.post("/api/ops/transfer/profiles")
async def receive_transfer_profiles(request: Request, profile: Optional[str] = None):
    """Add the agents of a finished transfer upload beside this machine's own, each as a new profile
    under the name the client chose (``hermes_cli.profile_transfer_receive``). It runs in this
    dashboard, holding the one-import-at-a-time reservation (``import_ops``); a repeated
    ``request_key`` answers with the run it started. Poll ``/api/ops/transfer/profiles/status``."""
    import contextvars

    from hermes_cli import import_record
    from hermes_cli.web_routers import import_ops
    profile = destructive_profile(profile, "POST /api/ops/transfer/profiles")
    body = await _bounded_json(request)
    path, size = _upload_path(profile, str(body.get("upload_id") or "")), body.get("size")
    wanted = _wanted(body.get("profiles"))
    request_key = body.get("request_key") if isinstance(body.get("request_key"), str) else None
    home = _machine_home()
    action_id = import_ops._action_id("default", request_key)
    with import_record.record_lock(home):
        if request_key and import_record.find(home, action_id) is not None:
            # A retry of a start whose reply was lost: its run already has its own copy. A NEW upload
            # sent with the retry is redundant (and holds the agents' API keys), so it goes now; the
            # run's own upload (the same id resent) is never touched.
            if _RUN_UPLOADS.get(action_id) != path.name:
                path.unlink(missing_ok=True)
            return {"ok": True, "name": _PROFILES_KIND, "action_id": action_id, "replayed": True}
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Unknown upload")
        if not isinstance(size, int) or path.stat().st_size != size:
            raise HTTPException(status_code=409, detail=f"The upload holds {path.stat().st_size} bytes, not {size}")
        import_ops._refuse_while_running(home)
        _RUN_UPLOADS[action_id] = path.name  # before the run is on record: a replay must see it
        import_record.register_in_process(home, action_id, _PROFILES_KIND)
    thread = threading.Thread(target=contextvars.copy_context().run, args=(_run_receive, home, action_id, path, wanted),
                              name=f"transfer-profiles-{action_id[:8]}", daemon=True)
    thread.start()
    return {"ok": True, "name": _PROFILES_KIND, "action_id": action_id}


def _profiles_entry(home: Path, action_id: str):
    from hermes_cli import import_record
    entry = import_record.find(home, action_id)
    if entry is None or entry.kind != _PROFILES_KIND:
        raise HTTPException(status_code=404, detail={"code": "unknown_action",
                                                     "message": "This agent has no record of that transfer."})
    return entry


@router.get("/api/ops/transfer/profiles/status")
async def transfer_profiles_status(action_id: str, profile: Optional[str] = None):
    entry = _profiles_entry(_machine_home(), action_id)
    return {"name": _PROFILES_KIND, **entry.status(), "result": entry.result or {},
            "lines": list(_PROFILE_LINES.get(action_id, []))[-40:], "line_count": len(_PROFILE_LINES.get(action_id, []))}


@router.post("/api/ops/transfer/profiles/undo")
async def undo_transfer_profiles(request: Request, profile: Optional[str] = None):
    """Remove exactly the agents the transfer *action_id* created, nothing else; refused while any
    import runs here. Agents an earlier undo removed count as removed."""
    from hermes_cli import import_record
    from hermes_cli.profile_transfer_receive import remove_profiles
    from hermes_cli.web_routers import import_ops
    profile = destructive_profile(profile, "POST /api/ops/transfer/profiles/undo")
    body = await _bounded_json(request)
    home, action_id = _machine_home(), str(body.get("action_id") or "")
    undo_id = secrets.token_hex(16)
    with import_record.record_lock(home):
        entry = _profiles_entry(home, action_id)
        import_ops._refuse_while_running(home)
        import_record.register_in_process(home, undo_id, "profiles-undo")
    result = dict(entry.result or {})
    done = [str(name) for name in result.get("undone") or []]
    created = [item for item in result.get("created") or []
               if isinstance(item, dict) and str(item.get("name")) not in done]
    lines: list[str] = []
    try:
        removed, failed = await asyncio.to_thread(remove_profiles, created, lines.append, action_id)
    finally:
        import_record.update_entry(home, undo_id, exit_code=0)
    removed = [*done, *removed]
    import_record.update_entry(home, action_id, result={**result, "undone": removed})
    return {"ok": not failed, "removed": removed, "failed": failed, "lines": lines}
