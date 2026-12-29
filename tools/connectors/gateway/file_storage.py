from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from gateway.media_policy import media_delivery_strict
from gateway.platforms.base import _media_delivery_allowed_roots, _path_under_denied_prefix
from hermes_constants import CONNECTOR_DOWNLOADS_SUBDIR, get_hermes_home
from agent.memory_provider import ctx_bound
from agent.outbound_files import UploadFile, UploadScan, scan_outbound_directory, scan_outbound_file
from tools.connectors.gateway import wire
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.errors import GatewayUnavailable, ToolGatewayError, after_gateway_answer
from tools.connectors.gateway.file_paths import check_tree_paths

_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def require_storage(url: str) -> None:
    try:
        parsed = urlsplit(url)
        host = parsed.hostname or ""
    except ValueError:
        raise ToolGatewayError("Invalid storage address.", code="FILE_NOT_ALLOWED") from None
    if (not url.startswith("https://") or parsed.netloc.lower() != host or len(host) > 253
            or "." not in host or host.endswith(".localhost") or host.rsplit(".", 1)[1].isdigit()
            or not all(_HOST_LABEL.fullmatch(part) for part in host.split("."))
            or any(c.isspace() or ord(c) < 32 or c in "\\#" for c in url)):
        raise ToolGatewayError("Invalid storage address.", code="FILE_NOT_ALLOWED")


def scan(path: Path, mode: wire.FileMode) -> UploadScan:

    source = path.resolve()
    if _path_under_denied_prefix(source):
        raise ToolGatewayError("Path may not leave this computer.", code="FILE_NOT_ALLOWED")
    if media_delivery_strict():
        downloads = get_hermes_home() / CONNECTOR_DOWNLOADS_SUBDIR
        if source.is_relative_to(downloads.resolve()) or not any(
                source.is_relative_to(root.expanduser().resolve()) for root in _media_delivery_allowed_roots()):
            raise ToolGatewayError("File is outside the allowed upload folders.", code="FILE_NOT_ALLOWED")
    scanned = scan_outbound_directory(path) if mode == "directory" else scan_outbound_file(path)
    # The wire manifest takes NFC only, and a macOS client can hand a scan NFD names. Normalize
    # here so the staged paths, the server's echo, and upload_files' lookup share one spelling.
    files = tuple(sorted(
        (replace(item, path=unicodedata.normalize("NFC", item.path)) for item in scanned.files),
        key=lambda item: item.path.encode(),
    ))
    # stage() checks the manifest, but a device uploads straight from a fresh scan; validate here
    # too so two names that compose to one path cannot reach upload_files' by-path lookup, where
    # one would silently replace the other.
    check_tree_paths([item.path for item in files])
    return UploadScan(files, scanned.skipped)


def entries(result: UploadScan) -> list[wire.StageEntry]:
    return [wire.StageEntry.model_validate(item, from_attributes=True) for item in result.files]


def stage(client: ConnectorClient, request: wire.ConnectorFileStageRequest) -> wire.ConnectorFileStageResponse:
    check_tree_paths([item.path for item in request.files])
    manifest = json.dumps([f.model_dump() for f in sorted(request.files, key=lambda f: f.path)],
                          separators=(",", ":"), ensure_ascii=False).encode()
    digest = hashlib.sha256(manifest).hexdigest()
    try:
        response = client.stage_files(request)
    except GatewayUnavailable as exc:
        if exc.status != 404 or request.mode != "file" or len(request.files) != 1:
            raise
        # The stage route answered 404: however the legacy route then fails (even proven silent),
        # the operation was answered.
        with after_gateway_answer():
            item = request.files[0]
            old = client.stage_file(toolkit=request.toolkit, tool=request.tool, filename=item.path,
                                    mimetype=item.mimetype, size=item.size)
            upload = wire.StageUpload(path=item.path, sha256=item.sha256, uploadUrl=old["upload_url"],
                                      headers=old["headers"])
            return wire.ConnectorFileStageResponse(stageId="legacy", expiresAt=old["expires_at"], uploads=[upload],
                                                   present=[], descriptor=old["descriptor"], manifestSha256=digest)
    expected = {item.sha256 for item in request.files}
    with after_gateway_answer():  # a check of the staging answer's manifest
        if response.manifest_sha256 != digest or expected != set(response.present) | {u.sha256 for u in response.uploads}:
            raise ToolGatewayError("Staging manifest does not match.", code="FILE_CHECKSUM_MISMATCH")
    return response


def _put(client: ConnectorClient, source: UploadFile, upload: wire.StageUpload, storage_client=None) -> None:
    for attempt in range(4):
        try:
            with source.open() as stream:
                client.put_file(upload.upload_url, upload.headers, stream if source.size else b"",
                                storage_client=storage_client)
            return
        except ToolGatewayError as exc:
            transient = exc.code == "TRANSPORT_ERROR" or exc.status == 429 or (exc.status or 0) >= 500
            if not transient or attempt == 3:
                raise
            time.sleep(0.25 * 2 ** attempt)


def upload_files(client: ConnectorClient, source: UploadScan, uploads: list[wire.StageUpload]) -> None:
    by_path = {entry.path: entry for entry in source.files}
    for upload in uploads:
        require_storage(upload.upload_url)
        item = by_path.get(upload.path)
        if item is None or item.sha256 != upload.sha256:
            raise ToolGatewayError("Upload no longer matches the selected files.", code="FILE_CHECKSUM_MISMATCH")
        for key, value in upload.headers.items():
            if key.lower() not in {"content-type", "content-length", "x-amz-checksum-sha256", "x-ms-blob-type"}:
                raise ToolGatewayError("Invalid storage header.", code="FILE_NOT_ALLOWED")
            if key.lower() == "content-length" and value != str(item.size):
                raise ToolGatewayError("Upload length does not match.", code="FILE_CHECKSUM_MISMATCH")
    if not uploads:
        return
    with client.storage_session() as storage_client:
        if len(uploads) == 1:
            _put(client, by_path[uploads[0].path], uploads[0], storage_client)
            return
        with ThreadPoolExecutor(max_workers=min(8, len(uploads)), thread_name_prefix="connector-upload") as pool:
            pending = [pool.submit(ctx_bound(_put), client, by_path[u.path], u, storage_client) for u in uploads]
            try:
                for future in pending:
                    future.result()
            finally:
                for future in pending:
                    future.cancel()