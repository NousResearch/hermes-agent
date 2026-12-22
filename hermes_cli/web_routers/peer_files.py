"""Files for a peer pass: ``/api/peer/files/...``, served here rather than forwarded.

Two trees of one profile, named by the first path segment:

* ``workspace/<path>``: plain files under the profile's ``workspace/``, streamed both ways.
* ``skills/<skill>/<path>``: a skill's text files. Writes go through the skill writer, so its name,
  size, ownership and security-scan rules hold, and new skills land where the agent creates its own.

Nothing else of the home is reachable, a link leading out of either tree is refused, and credential
file names are refused as in the dashboard's Files tab. Refusals are ``HTTPException``s, which the
peer route answers in its own shape.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import mimetypes
import os
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.requests import ClientDisconnect

from hermes_cli.web_routers._common import scoped_to_thread
from hermes_cli.web_routers.files import (
    _is_local_sensitive_path, _managed_file_size, _refuse_live_database, _refuse_sensitive_write)
from hermes_cli.web_server_files import _path_is_under

#: Hex SHA-256 of the whole file: checked on an upload that sends it, set on every download.
DIGEST_HEADER = "X-Content-SHA256"
WORKSPACE, SKILLS = "workspace", "skills"


def _max_bytes() -> int:
    from hermes_cli.web_server import _MANAGED_FILE_MAX_BYTES
    return _MANAGED_FILE_MAX_BYTES


def _skill_dir(name: str) -> Path:
    from tools.skill_manager_tool import _find_skill, _validate_name
    if error := _validate_name(name):
        raise HTTPException(400, error)
    found = _find_skill(name)
    if found is None:
        raise HTTPException(404, f"Skill '{name}' not found.")
    return found["path"]


def _resolve(home: Path, segments: list[str]) -> tuple[Path, Path]:
    """``(path as named, resolved path)`` for *segments*, which must stay in their tree."""
    if any("/" in part or "\\" in part for part in segments):
        raise HTTPException(400, "A path segment cannot contain a slash.")
    if segments[:1] == [WORKSPACE]:
        root, rest = home / WORKSPACE, segments[1:]
    elif segments[:1] == [SKILLS] and len(segments) > 1:
        root, rest = _skill_dir(segments[1]), segments[2:]
    else:
        raise HTTPException(404, "Name a path under workspace/ or skills/<skill>/.")
    named = root.joinpath(*rest)
    resolved = Path(os.path.realpath(named))
    if not _path_is_under(Path(os.path.realpath(root)), resolved):
        raise HTTPException(403, "The path leads outside its directory.")
    return named, resolved


def _readable(home: Path, segments: list[str]) -> Path:
    _named, target = _resolve(home, segments)
    if _is_local_sensitive_path(target):
        raise HTTPException(403, "Access to sensitive files is not allowed")
    return target


def _list(home: Path, segments: list[str]) -> dict:
    target = _readable(home, segments)
    if not target.is_dir():
        raise HTTPException(404, "Directory not found")
    entries = []
    for child in sorted(target.iterdir(), key=lambda path: path.name):
        try:
            _readable(home, [*segments, child.name])
            info = child.stat()
        except (HTTPException, OSError):  # refused above, or gone since the listing
            continue
        folder = child.is_dir()
        entries.append({"path": "/".join([*segments, child.name]), "directory": folder,
                        "size": None if folder else info.st_size, "modified": info.st_mtime})
    return {"dir": "/".join(segments), "entries": entries}


def _open_for_download(home: Path, segments: list[str]) -> tuple[Path, str]:
    target = _readable(home, segments)
    if not target.is_file():
        raise HTTPException(404, "File not found")
    _managed_file_size(target, _max_bytes())
    _refuse_live_database(target)
    with target.open("rb") as handle:
        return target, hashlib.file_digest(handle, "sha256").hexdigest()


async def _receive(request: Request, out, limit: int) -> tuple[int, str]:
    """Copy the request body to *out*; ``(size, digest)``, checked against the caller's digest."""
    too_large = HTTPException(413, f"The file is over {limit} bytes.")
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_large
    size, digest = 0, hashlib.sha256()
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise too_large
            digest.update(chunk)
            await asyncio.to_thread(out.write, chunk)
    except ClientDisconnect:
        raise HTTPException(400, "The upload was cut off; nothing was written.") from None
    expected = request.headers.get(DIGEST_HEADER, "").strip().lower()
    if expected and expected != digest.hexdigest():
        raise HTTPException(422, f"The body does not match {DIGEST_HEADER}; nothing was written.")
    return size, digest.hexdigest()


def _workspace_target(home: Path, segments: list[str]) -> Path:
    if len(segments) < 2:
        raise HTTPException(400, "Name a file under workspace/.")
    named, target = _resolve(home, segments)
    _refuse_sensitive_write(target, str(named))
    if target.is_dir():
        raise HTTPException(409, "A directory already exists at that path")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, NotADirectoryError):
        raise HTTPException(409, "A file already exists where the path needs a directory") from None
    return target


async def _put_workspace(request: Request, home: Path, segments: list[str]) -> dict:
    target = await asyncio.to_thread(_workspace_target, home, segments)
    fd, partial = await asyncio.to_thread(
        tempfile.mkstemp, prefix=f".{target.name[:64]}.", suffix=".upload", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            size, digest = await _receive(request, out, _max_bytes())
        await asyncio.to_thread(os.replace, partial, target)
    finally:  # also when the caller hangs up mid-body, so not a thread hop; gone already once renamed
        with contextlib.suppress(FileNotFoundError):
            os.unlink(partial)
    return {"path": "/".join(segments), "file": str(target), "size": size, "sha256": digest}


@contextlib.contextmanager
def _skill_change(name: str):
    """Hold the skill's lock around one writer call. The writer reports its own refusals but raises for
    what is on disk: a directory at the path, a file where one is needed, or a binary file there."""
    from tools.skill_manager_tool import _skill_mutation_lock
    try:
        with _skill_mutation_lock(name):
            yield
    except UnicodeDecodeError:
        raise HTTPException(409, "The file already there is not text. Delete it first.") from None
    except OSError as exc:
        raise HTTPException(409, f"Could not change the skill: {exc.strerror}") from None


def _skill_result(result: dict) -> dict:
    if not result.get("success"):
        error = str(result.get("error") or "The skill was not changed.")
        raise HTTPException(404 if "not found" in error.lower() else 400, error)
    from hermes_cli.web_routers.skills import _clear_skills_prompt_cache
    _clear_skills_prompt_cache()
    return result


def _write_skill(name: str, path: str, text: str) -> dict:
    from tools import skill_manager_tool as writer
    if error := writer._validate_name(name):
        raise HTTPException(400, error)
    with _skill_change(name):
        if path != "SKILL.md":
            return _skill_result(writer._write_file(name, path, text))
        write = writer._edit_skill if writer._find_skill(name) else writer._create_skill
        return _skill_result(write(name, text))


async def _put_skill(request: Request, profile: Optional[str], segments: list[str]) -> dict:
    from tools.skill_manager_tool import MAX_SKILL_FILE_BYTES
    if len(segments) < 3:
        raise HTTPException(400, "Name a file under skills/<skill>/, starting with its SKILL.md.")
    with tempfile.SpooledTemporaryFile(max_size=MAX_SKILL_FILE_BYTES) as body:
        size, digest = await _receive(request, body, MAX_SKILL_FILE_BYTES)
        body.seek(0)
        try:
            text = body.read().decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(415, "A skill's files are UTF-8 text; put binary files in workspace/.") from None
    await scoped_to_thread(profile, lambda: _write_skill(segments[1], "/".join(segments[2:]), text))
    return {"path": "/".join(segments), "size": size, "sha256": digest}


def _delete(home: Path, segments: list[str]) -> None:
    if segments[:1] == [SKILLS] and len(segments) > 1:
        from tools import skill_manager_tool as writer
        _skill_dir(segments[1])
        if segments[2:] == ["SKILL.md"]:
            raise HTTPException(400, "Delete skills/<skill> to remove the whole skill.")
        with _skill_change(segments[1]):
            _skill_result(writer._remove_file(segments[1], "/".join(segments[2:])) if segments[2:]
                          else writer._delete_skill(segments[1]))
        return
    named, target = _resolve(home, segments)
    if len(segments) < 2:
        raise HTTPException(400, "Name a path under workspace/.")
    _refuse_sensitive_write(target, str(named))
    try:
        if named.is_dir() and not named.is_symlink():
            named.rmdir()
        else:
            named.unlink()  # a link goes, never what it points at
    except FileNotFoundError:
        raise HTTPException(404, "Path not found") from None
    except OSError as exc:
        raise HTTPException(409, f"Could not delete the path: {exc.strerror}") from None


async def serve(request: Request, profile: Optional[str], home: Path, segments: list[str]) -> Response:
    """Answer *request* for the path *segments* (after ``files/``) of the profile at *home*."""
    if not segments:
        if request.method != "GET":
            raise HTTPException(405, "Name a file.")
        folder = request.query_params.get("dir", WORKSPACE).strip("/").split("/")
        if any(part in ("", ".", "..") or "\0" in part for part in folder):
            raise HTTPException(400, "dir is not a valid path.")
        return JSONResponse(await scoped_to_thread(profile, lambda: _list(home, folder)))
    if request.method == "GET":
        target, digest = await scoped_to_thread(profile, lambda: _open_for_download(home, segments))
        return FileResponse(
            target, media_type=mimetypes.guess_type(target.name)[0] or "application/octet-stream",
            filename=target.name, headers={DIGEST_HEADER: digest, "X-Content-Type-Options": "nosniff"})
    if request.method == "PUT":
        if segments[0] == SKILLS:
            return JSONResponse(await _put_skill(request, profile, segments))
        return JSONResponse(await _put_workspace(request, home, segments))
    if request.method == "DELETE":
        await scoped_to_thread(profile, lambda: _delete(home, segments))
        return JSONResponse({"path": "/".join(segments), "deleted": True})
    raise HTTPException(405, "Files take GET, PUT and DELETE.")
