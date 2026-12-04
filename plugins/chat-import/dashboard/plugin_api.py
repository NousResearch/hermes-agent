from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, BinaryIO

from fastapi import APIRouter, File, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from agent.memory_provider import spawn_context_thread

PLUGIN_DIR = Path(__file__).resolve().parents[1]
# Fixed on purpose: every instance reads chats from Unitalk prod. This is the client-API domain
# (/api/query); actions-prod.unitalk.ai only serves HTTP actions.
CONVEX_URL = "https://api-prod.unitalk.ai"
MAX_KEPT_UPLOADS = 5
MAX_LOGGED_IDS = 20
ZIP_CONTENT_TYPES = ("application/zip", "application/x-zip-compressed")
UNSUPPORTED_FILE = "Please select a ZIP export archive or a Claude JSON manifest file."


def _sibling(name: str) -> Any:
    module_name = f"hermes_chat_import_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, PLUGIN_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


parsers = _sibling("parsers")
archive = _sibling("archive")
importer = _sibling("importer")
unitalk_source = _sibling("unitalk_source")
tracing = _sibling("tracing")
ImportFailure = tracing.ImportFailure

router = APIRouter(route_class=tracing.TracedRoute)

_lock = threading.Lock()
_uploads: OrderedDict[str, dict[str, Any]] = OrderedDict()
_jobs: dict[str, dict[str, Any]] = {}
_stopping: set[str] = set()


class ImportBody(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    upload_id: str = Field(alias="uploadId")
    ids: list[str] | None = None


class UnitalkBody(BaseModel):
    token: str = ""


def _open_store() -> Any:
    from persistence_assembly import open_persistence, profile_scope

    # Runs on the job thread, which carries the request's profile scope.
    return open_persistence(profile_scope())


def _fingerprint(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    source.seek(0)
    for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
    source.seek(0)
    return digest.hexdigest()


def _analyze(source: BinaryIO) -> tuple[Any, list[Any]]:
    try:
        return archive.analyze_zip(source, parsers.detect_parser)
    except ValueError as exc:
        raise ImportFailure(400, str(exc), tracing.STEP_ARCHIVE_READ) from None


def _data_file_required(data: bytes) -> ImportFailure:
    try:
        manifest = parsers.parse_claude_manifest(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        return ImportFailure(400, str(exc), tracing.STEP_MANIFEST_READ)
    data_file = parsers.conversations_data_file(manifest)
    if not data_file:
        return ImportFailure(
            400, "This Claude manifest does not reference a conversations data file.", tracing.STEP_MANIFEST_READ)
    return ImportFailure(409, {
        "error": "data_file_required",
        "filename": data_file["filename"],
        "exportUrl": data_file.get("export_url"),
    }, tracing.STEP_MANIFEST_READ)


def _remember(provider_id: str, provider_name: str, conversations: list[Any], upload_id: str) -> dict[str, Any]:
    with _lock:
        _uploads[upload_id] = {"provider": provider_id, "conversations": conversations}
        _uploads.move_to_end(upload_id)
        while len(_uploads) > MAX_KEPT_UPLOADS:
            _uploads.popitem(last=False)

    return {
        "uploadId": upload_id,
        "provider": provider_id,
        "providerName": provider_name,
        "conversations": [
            {"id": c.id, "title": c.title, "messages": len(c.messages)} for c in conversations
        ],
    }


@router.post("/preview")
async def preview(file: UploadFile = File(...)) -> dict[str, Any]:
    name = (file.filename or "").lower()

    if name.endswith(".json"):
        raise _data_file_required(await file.read())
    if not name.endswith(".zip") and file.content_type not in ZIP_CONTENT_TYPES:
        raise ImportFailure(400, UNSUPPORTED_FILE, tracing.STEP_UPLOAD_READ)

    # No size cap: exports carry the user's media (a Grok export is easily 100+ MB) and only the
    # conversation files are unpacked. Starlette spools the upload to disk, so read it from there.
    upload_id = _fingerprint(file.file)
    parser, conversations = _analyze(file.file)
    return _remember(parser.provider_id, parser.provider_name, conversations, upload_id)


def _log_failed_conversations(job: dict[str, Any], failed: dict[str, str]) -> None:
    tracing.log_failure({
        "step": tracing.STEP_SESSION_IMPORT,
        "jobId": job["id"],
        "provider": job["provider"],
        "failed": len(failed),
        "total": job["total"],
        "conversationIds": list(failed)[:MAX_LOGGED_IDS],
        "message": next(iter(failed.values()))[:tracing.MESSAGE_LIMIT],
    })


def _run_job(job_id: str, conversations: list[Any]) -> None:
    job = _jobs[job_id]

    def on_progress(conversation_id: str) -> None:
        with _lock:
            job["completedIds"].append(conversation_id)

    def should_stop() -> bool:
        with _lock:
            return job_id in _stopping

    try:
        with _open_store() as store:
            result = importer.import_conversations(
                store, conversations, on_progress=on_progress, should_stop=should_stop)
        finished = len(result.imported) + len(result.skipped) + len(result.failed)
        with _lock:
            job.update(
                status="cancelled" if finished < len(conversations) else "completed",
                imported=result.imported,
                skipped=result.skipped,
                failed=result.failed,
            )
        if result.failed:
            _log_failed_conversations(job, result.failed)
    except Exception as exc:  # health: allow BLE001 -- a dead job thread leaves the UI polling "importing" forever
        with _lock:
            job.update(status="failed", error=str(exc), step=tracing.STEP_SESSION_DB)
        tracing.log_failure({
            "step": tracing.STEP_SESSION_DB,
            "jobId": job_id,
            "provider": job["provider"],
            "message": f"{type(exc).__name__}: {exc}"[:tracing.MESSAGE_LIMIT],
        })
    finally:
        with _lock:
            _stopping.discard(job_id)


@router.post("/import")
async def start_import(body: ImportBody) -> dict[str, Any]:
    with _lock:
        upload = _uploads.get(body.upload_id)
    if upload is None:
        raise ImportFailure(404, "Upload not found, analyze the export again", tracing.STEP_UPLOAD_LOOKUP)

    conversations = upload["conversations"]
    if body.ids is not None:
        wanted = set(body.ids)
        conversations = [c for c in conversations if c.id in wanted]

    job_id = uuid.uuid4().hex
    with _lock:
        _jobs[job_id] = {
            "id": job_id,
            "uploadId": body.upload_id,
            "provider": upload["provider"],
            "status": "importing",
            "total": len(conversations),
            "completedIds": [],
            "imported": [],
            "skipped": [],
            "failed": {},
            "error": None,
            "step": None,
            "requestId": tracing.request_id.get(),
        }

    spawn_context_thread(_run_job, name=f"chat-import-{job_id}", args=(job_id, conversations)).start()
    return {"jobId": job_id}


def _job_snapshot(job_id: str) -> dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise ImportFailure(404, "Job not found", tracing.STEP_JOB_LOOKUP)
    return {**job, "completedIds": list(job["completedIds"])}


@router.get("/jobs/{job_id}")
async def job_status(job_id: str) -> dict[str, Any]:
    with _lock:
        return _job_snapshot(job_id)


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    with _lock:
        snapshot = _job_snapshot(job_id)
        if snapshot["status"] == "importing":
            _stopping.add(job_id)
        return snapshot


@router.post("/unitalk/preview")
async def unitalk_preview(body: UnitalkBody) -> dict[str, Any]:
    token = body.token.strip()
    if not token:
        raise ImportFailure(401, "Sign in to Unitalk to import your chats", tracing.STEP_UNITALK_SESSION)

    try:
        threads = await unitalk_source.fetch_threads(CONVEX_URL, token)
    except unitalk_source.UnitalkSourceError as exc:
        raise ImportFailure(
            exc.status_code, exc.detail, tracing.STEP_CONVEX_REQUEST, service="convex", cause=exc.cause) from None

    parser = parsers.UnitalkParser()
    return _remember(parser.provider_id, parser.provider_name, parser.parse(threads), uuid.uuid4().hex)
