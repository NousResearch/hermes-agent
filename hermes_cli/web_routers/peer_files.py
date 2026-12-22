"""``/api/peer/files``: the part of the peer route this process serves itself instead of forwarding.

``workspace/<path>`` is the profile's workspace: GET downloads a file or lists a directory, POST
uploads one. ``skills/<skill>/<path>`` takes POST only and goes through the skill writer, so its
validation, ownership and security-scan rules hold. Uploads are multipart, in the field ``file``.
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
from hermes_cli.web_routers.skills import _clear_skills_prompt_cache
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


def _write_skill(skill: str, path: str, data: bytes) -> dict:
    from tools import skill_manager_tool as writer
    try:
        text = data.decode("utf-8")
        with writer._skill_mutation_lock(skill):
            if path != "SKILL.md":
                result = writer._write_file(skill, path, text)
            elif writer._find_skill(skill):
                result = writer._edit_skill(skill, text)
            else:
                result = writer._create_skill(skill, text)
    except (OSError, UnicodeDecodeError) as exc:  # not text, or a directory or binary file is in the way
        raise HTTPException(400, f"Could not write the skill file: {exc}") from exc
    if not result.get("success"):
        raise HTTPException(400, result.get("error", "Could not write the skill file."))
    _clear_skills_prompt_cache()
    return {"ok": True}


async def serve(request: Request, profile: Optional[str], segments: list[str]):
    """Answer *request* for the path *segments* after ``files/``."""
    writing = request.method == "POST"
    if segments[:1] == ["workspace"]:
        target = await scoped_to_thread(profile, lambda: _workspace_target(segments[1:], writing))
        if target.is_dir():
            return {"entries": sorted(child.name + "/" * child.is_dir() for child in target.iterdir())}
        if not writing:
            return FileResponse(target, filename=target.name)
    elif not (writing and segments[:1] == ["skills"] and len(segments) > 2):
        raise HTTPException(404, "Files are under workspace/, and skills/<skill>/ for uploads.")
    async with request.form() as form:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(400, "Send the file as multipart form data, in the field 'file'.")
        if segments[0] == "workspace":
            size = await stream_upload_to_path(
                file, target, too_large="File is too large", not_writable="File is not writable",
                write_failed="Could not write file")
            return {"path": str(target), "size": size}
        data = await file.read()
    return await scoped_to_thread(profile, lambda: _write_skill(segments[1], "/".join(segments[2:]), data))
