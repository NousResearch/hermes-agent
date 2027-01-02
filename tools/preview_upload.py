"""``drive_preview action=upload``: which local files may go to the site the in-app browser shows.

The Desktop puts the files into the page itself, without a file dialog, key presses or focus. It does so only
while the files still have the sha256 and the page still has the origin that were decided on here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from agent.file_safety import deny_path_under, hermes_credential_homes, is_broad_root
from agent.outbound_files import OutboundFileError, UploadFile, scan_outbound_file, validate_outbound_upload_path
from approval.gate import _run_approval_gate
from hermes_cli.config import load_config_readonly
from hermes_cli.sizefmt import format_bytes
from tools.registry import tool_error

MAX_UPLOAD_FILES = 50


def upload_to_preview(target: dict[str, Any], paths: Any, callback: Callable[[dict], Any]) -> Any:
    """Send *paths*, in their order, to the file field or button *target* names. Returns the Desktop's answer, or a
    tool error when nothing was sent."""
    names = [paths] if isinstance(paths, str) else paths
    if not isinstance(names, list) or not names or not all(isinstance(name, str) and name for name in names):
        return tool_error("upload needs paths: a list of absolute file paths.")
    if len(names) > MAX_UPLOAD_FILES:
        return tool_error(f"upload takes at most {MAX_UPLOAD_FILES} files at a time.")
    try:
        files = [_scan(name) for name in names]
    except OutboundFileError as exc:
        return tool_error(f"Nothing was uploaded. {exc}")

    # Where would they go? Asked first, so that a wrong ref does not cost the user a question.
    raw = callback({"action": "upload", **target})
    try:
        found = json.loads(raw)
    except (TypeError, ValueError):
        return raw
    if not isinstance(found, dict) or not found.get("success"):
        return raw
    origin = _web_origin(found.get("url"))
    if origin is None:
        return tool_error("Nothing was uploaded: files only go to http and https pages.")

    outside = [(path, file) for path, file in files if not _may_go_unasked(path)]
    if outside and (refusal := _ask(outside, origin)) is not None:
        return refusal
    return callback({"action": "upload", **target, "upload": {
        "origin": origin, "files": [{"path": str(path), "sha256": file.sha256} for path, file in files]}})


def _scan(name: str) -> tuple[Path, UploadFile]:
    """The resolved path, which is what gets approved and sent, so a symlink cannot name one file and send another."""
    if not os.path.isabs(os.path.expanduser(name)):
        raise OutboundFileError("FILE_NOT_ALLOWED", (name,), "not an absolute path")
    resolved = validate_outbound_upload_path(name)
    if any(deny_path_under(resolved, home) for home in hermes_credential_homes()):
        raise OutboundFileError("FILE_NOT_ALLOWED", (name,), "inside the Hermes home; it may not leave this machine")
    return resolved, scan_outbound_file(resolved).files[0]


def _web_origin(url: Any) -> Optional[str]:
    try:
        parts = urlsplit(url if isinstance(url, str) else "")
        host, port = parts.hostname, parts.port
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    default = 443 if parts.scheme == "https" else 80
    return f"{parts.scheme}://{f'[{host}]' if ':' in host else host}{f':{port}' if port not in (None, default) else ''}"


def _may_go_unasked(path: Path) -> bool:
    """Whether the user listed a folder that holds the resolved *path* in ``desktop.preview_upload_dirs``."""
    listed = ((load_config_readonly() or {}).get("desktop") or {}).get("preview_upload_dirs")
    for folder in listed if isinstance(listed, list) else []:
        expanded = os.path.expanduser(folder) if isinstance(folder, str) else ""
        if os.path.isabs(expanded):
            root = os.path.realpath(expanded)
            if not is_broad_root(root) and path.is_relative_to(root):
                return True
    return False


def _ask(files: list[tuple[Path, UploadFile]], origin: str) -> Optional[str]:
    """None when the user lets *files* go to *origin*, else the tool error."""
    folders = sorted({str(path.parent) for path, _ in files})
    what = f"{files[0][0].name} ({format_bytes(files[0][1].size)})" if len(files) == 1 else (
        f"{len(files)} files ({format_bytes(sum(file.size for _, file in files))})")
    result = _run_approval_gate(
        pattern_key=f"preview_upload:{origin}:{os.pathsep.join(folders)}",
        description=(f"Upload {what} to {origin}? An answer for the session or for always also covers other files "
                     f"from {', '.join(folders)} to this site."),
        display_target="\n".join(f"{path} ({format_bytes(file.size)})" for path, file in files),
        subject=f"uploading {what} to {origin} requires approval", noun="uploads",
        advice="Do not send the files another way; ask the user.",
        autoapprove_log_prefix="in-app browser upload in non-interactive non-gateway context",
        fail_closed_when_no_human=True,
        no_human_block_message=(f"BLOCKED: uploading {what} to {origin} needs approval, and nobody is here to answer. "
                                "The user can list a folder in desktop.preview_upload_dirs to allow it."),
    )
    if result.get("approved"):
        return None
    return tool_error(result.get("message") or "The user declined the upload.",
                      **{key: result[key] for key in ("user_summary", "policy_stop") if result.get(key)})
