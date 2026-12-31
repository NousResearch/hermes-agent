from __future__ import annotations

import json
import sys
from pathlib import Path

from agent.outbound_files import OutboundFileError
from agent.redaction.exception_text import mask_exception_text
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.downloads import Destination, pull
from tools.connectors.gateway.errors import ToolGatewayError
from tools.connectors.gateway.file_paths import Location
from tools.connectors.gateway.file_storage import entries, scan, upload_files
from tools.user_device.transfer import PullRequest, ScanRequest, encode_transfer_answer, parse_transfer_request


def transfer(payload: dict) -> dict:
    request = parse_transfer_request(payload)
    path = Path(request.path)
    if not path.is_absolute():
        raise ValueError("Expected an absolute device path")
    if isinstance(request, PullRequest):
        return pull(ConnectorClient(), request.files, Destination(Location(request.path, path), request.mode))
    source = scan(path, request.mode)
    if isinstance(request, ScanRequest):
        return {"files": [f.model_dump() for f in entries(source)], "skipped": list(source.skipped[:50])}
    upload_files(ConnectorClient(), source, request.uploads)
    return {"ok": True}


def main(_args) -> None:
    try:
        payload = json.loads(sys.stdin.buffer.read(64 * 1024 * 1024))
        result = transfer(payload)
    except OutboundFileError as exc:
        result = {"error": {"code": exc.code, "message": mask_exception_text(str(exc)), "paths": list(exc.paths[:50])}}
    except ToolGatewayError as exc:
        result = {"error": {"code": exc.code, "message": mask_exception_text(str(exc))}}
    except (OSError, ValueError, RecursionError):
        result = {"error": {"code": "FILE_NOT_ALLOWED", "message": "Invalid transfer or inaccessible path."}}
    print(encode_transfer_answer(result), flush=True)
