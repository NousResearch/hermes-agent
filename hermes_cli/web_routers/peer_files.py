"""``/api/peer/files/<path>``: files in the profile's workspace, served by this process, not forwarded.

GET downloads a file or lists a directory. POST uploads one, as multipart in the field ``file``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile

from hermes_cli.web_routers._common import scoped_to_thread
from hermes_cli.web_routers.files import (
    _fs_regular_file, _io_errors, _refuse_sensitive_write, stream_upload_to_path)
from hermes_cli.web_server_files import _ensure_managed_root, _path_is_under
from hermes_constants import get_hermes_home


def _workspace_target(segments: list[str], writing: bool) -> Path:
    root = _ensure_managed_root(get_hermes_home() / "workspace")
    target = Path(os.path.realpath(root.joinpath(*segments)))
    if not _path_is_under(root, target):
        raise HTTPException(403, "Path outside the workspace")
    if writing:
        _refuse_sensitive_write(target, "/".join(segments), root)
        if target.is_dir():
            raise HTTPException(409, "A directory already exists at that path")
        with _io_errors("Directory is not writable", "Could not create parent directory"):
            target.parent.mkdir(parents=True, exist_ok=True)
    elif not target.is_dir():
        _fs_regular_file(target)
    return target


async def serve(request: Request, profile: Optional[str], segments: list[str]):
    """Answer *request* for the workspace path *segments*."""
    writing = request.method == "POST"
    target = await scoped_to_thread(profile, lambda: _workspace_target(segments, writing))
    if target.is_dir():
        return {"entries": sorted(child.name + "/" * child.is_dir() for child in target.iterdir())}
    if not writing:
        return FileResponse(target, filename=target.name)
    async with request.form() as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(400, "Send the file as multipart form data, in the field 'file'.")
        size = await stream_upload_to_path(
            file, target, too_large="File is too large", not_writable="File is not writable",
            write_failed="Could not write file")
    return {"path": str(target), "size": size}
