"""``/api/peer/files/<path>``: files in the profile's workspace, served by this process, not forwarded.

GET downloads a file or lists a directory. POST uploads one, as multipart in the field ``file``.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Callable, Optional

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile

from hermes_cli.web_routers.files import (
    _fs_regular_file, _io_errors, _refuse_live_database, _refuse_sensitive_write, stream_upload_to_path)
from hermes_cli.web_server_files import _ensure_managed_root, _path_is_under
from hermes_cli.web_server_profiles import _config_profile_scope
from hermes_constants import get_hermes_home


def _workspace_path(segments: list[str]) -> tuple[Path, Path]:
    root = _ensure_managed_root(get_hermes_home() / "workspace")
    target = Path(os.path.realpath(root.joinpath(*segments)))
    if not _path_is_under(root, target):
        raise HTTPException(403, "Path outside the workspace")
    return root, target


def _read(segments: list[str]):
    _root, target = _workspace_path(segments)
    if target.is_dir():
        return {"entries": sorted(child.name + "/" * child.is_dir() for child in target.iterdir())}
    _fs_regular_file(target)
    _refuse_live_database(target)
    return FileResponse(target, filename=target.name)


def _upload_target(segments: list[str]) -> Path:
    root, target = _workspace_path(segments)
    _refuse_sensitive_write(target, "/".join(segments), root)
    if target.is_dir():
        raise HTTPException(409, "A directory already exists at that path")
    with _io_errors("Directory is not writable", "Could not create parent directory"):
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _in_profile(profile: Optional[str], fn: Callable, segments: list[str]):
    # ``named``: a profile in the path is a real one, even when it is called ``current``.
    with _config_profile_scope(profile, named=profile is not None):
        return fn(segments)


async def serve(request: Request, profile: Optional[str], segments: list[str]):
    """Answer *request* for the workspace path *segments*."""
    if request.method == "GET":
        return await asyncio.to_thread(_in_profile, profile, _read, segments)
    target = await asyncio.to_thread(_in_profile, profile, _upload_target, segments)
    async with request.form() as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(400, "Send the file as multipart form data, in the field 'file'.")
        size = await stream_upload_to_path(
            file, target, too_large="File is too large", not_writable="File is not writable",
            write_failed="Could not write file")
    return {"path": str(target), "size": size}
