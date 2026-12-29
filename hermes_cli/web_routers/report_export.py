"""Export a previewed Markdown report to Markdown, Word and PDF.

The Desktop file preview's Export menu calls these two routes. Both run the
bundled microsoft-office skill's ``report_export.py`` in the profile's shared
``documents`` environment on the host that owns the file:

- ``GET /api/fs/export-report/preflight`` says which formats can be written
  here and why not, before anything is written. It never builds the
  environment: a missing one is reported as the reason Word and PDF are
  unavailable.
- ``POST /api/fs/export-report`` writes selected available formats into a
  ``<stem>-export`` folder beside the report, from the exact text the preview
  showed (the approved snapshot), and returns the helper's reopen check.

A file on an SSH workspace is refused: the helper runs on this host.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, HTTPException

from hermes_cli._subprocess_compat import windows_hide_flags
from hermes_cli.web_deps import late
from hermes_cli.web_models import ReportExportBody
from hermes_cli.web_routers.files import (
    _FS_TEXT_WRITE_MAX_BYTES,
    _fs_backend,
    _fs_download_path,
    _fs_owned_session,
    _fs_profile_home,
    _fs_regular_file,
    _guard_host_write,
    _hosted_fs_read_guard,
    _is_host_file,
)

router = APIRouter()

_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")

FORMATS = ("md", "docx", "pdf")
_HELPER = ("productivity", "microsoft-office", "scripts", "report_export.py")
_TIMEOUT_SECONDS = 300
#: Why a format cannot be written, for formats the helper itself cannot judge.
_DOCUMENTS_MISSING = "documents_env_missing"
_REMOTE_WORKSPACE = "remote_workspace"


def _helper_script() -> Path:
    from hermes_cli._startup_fast import project_root_str
    from hermes_constants import get_bundled_skills_dir

    return get_bundled_skills_dir(Path(project_root_str()) / "skills").joinpath(*_HELPER)


def _documents_python() -> Optional[Path]:
    """The profile's documents interpreter if it is already built; never builds it."""
    from pm import environment_python

    return environment_python("documents")


def _formats(requested: list[str]) -> list[str]:
    bad = [f for f in requested if f not in FORMATS]
    if bad or not requested:
        raise HTTPException(status_code=400, detail=f"formats must be chosen from {list(FORMATS)}")
    return list(dict.fromkeys(requested))


def _run_helper(python: Path, args: list[str]) -> dict:
    from terminal_backends.local import build_subprocess_env

    proc = subprocess.run(
        [str(python), str(_helper_script()), *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=_TIMEOUT_SECONDS,
        env=build_subprocess_env(strip_launch_profile=True, extra={"PYTHONIOENCODING": "utf-8"}),
        stdin=subprocess.DEVNULL, check=False, creationflags=windows_hide_flags(),
    )
    try:
        return json.loads(proc.stdout)
    except ValueError:
        detail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
        raise HTTPException(status_code=500, detail=f"report export helper failed: {detail[0]}")


def _preflight(formats: list[str]) -> dict:
    python = _documents_python()
    if python is None:
        missing = {f: _DOCUMENTS_MISSING for f in formats if f != "md"}
        return {"ready": [f for f in formats if f not in missing], "unavailable_codes": missing}
    return _run_helper(python, ["--preflight", "--formats", ",".join(formats)])


def _availability(formats: list[str], preflight: dict) -> dict:
    codes = preflight.get("unavailable_codes") or {}
    return {f: {"available": f not in codes, **({"reason": codes[f]} if f in codes else {})} for f in formats}


def _export_backend(path: str, profile: Optional[str]):
    """The SSH workspace that owns *path*, or None when this host does. An export is built from the
    preview the app already shows and lands beside a file on this host, which the Desktop app may have
    opened from its own disk, so it keeps answering for a plugin backend the file routes refuse."""
    return None if _is_host_file(path, profile) else _fs_backend(profile)


@router.get("/api/fs/export-report/preflight")
async def export_report_preflight(path: str, profile: Optional[str] = None, session_id: Optional[str] = None):
    formats = list(FORMATS)
    await _fs_owned_session(session_id, profile)
    if await asyncio.to_thread(_export_backend, path, profile) is not None:
        return {"formats": {f: {"available": False, "reason": _REMOTE_WORKSPACE} for f in formats}}
    with _config_profile_scope(profile):
        preflight = await asyncio.to_thread(_preflight, formats)
    return {"formats": _availability(formats, preflight)}


async def _delivery_folder(source, names, session, session_id, profile):
    """Check each final path. A retry never reuses a previous export's files."""
    folder = source.parent / f"{source.stem}-export"
    for name in names:
        target = folder / name
        await _guard_host_write(target, str(target), session, session_id, profile)
    if folder.is_symlink() or (folder.exists() and not folder.is_dir()):
        raise HTTPException(status_code=403, detail="Export destination is not a plain folder")
    if folder.exists():
        folder = source.parent / f"{source.stem}-export-{uuid4().hex[:10]}"
        for name in names:
            target = folder / name
            await _guard_host_write(target, str(target), session, session_id, profile)
    return folder


@router.post("/api/fs/export-report")
async def export_report(payload: ReportExportBody, profile: Optional[str] = None):
    formats = _formats(payload.formats)
    if len(payload.content.encode("utf-8")) > _FS_TEXT_WRITE_MAX_BYTES:
        raise HTTPException(status_code=413, detail="Content too large")
    session = await _fs_owned_session(payload.session_id, profile)
    if await asyncio.to_thread(_export_backend, payload.path, profile) is not None:
        raise HTTPException(status_code=409, detail=_REMOTE_WORKSPACE)
    # Resolve like the spot editor's save: the session's own copy only, so a missing one can never
    # redirect the export into another workspace's folder.
    source = await _fs_download_path(
        payload.path, profile, payload.session_id, session=session, decode_fallback=False, own_sandbox_only=True,
    )
    if not source.parent.is_dir():
        raise HTTPException(status_code=400, detail="Parent directory does not exist")
    with _config_profile_scope(profile):
        documents = await asyncio.to_thread(_documents_python)
        python = documents or Path(sys.executable)
        # The report's directory is not a scratch space: only the final guarded
        # delivery belongs there. Planning reads no image bytes.
        with tempfile.TemporaryDirectory(prefix=".hermes-export-") as staging:
            snapshot = Path(staging) / f"{source.stem}.md"
            snapshot.write_bytes(payload.content.encode("utf-8"))
            args = [str(snapshot), "--base-dir", str(source.parent), "--formats", ",".join(formats), "--fresh"]
            if documents is None:
                args.append("--without-documents")
            plan = await asyncio.to_thread(_run_helper, python, [*args, "--plan"])
            if not plan.get("ok"):  # dangling citation, unexportable image: refused before any write
                raise HTTPException(status_code=422, detail=plan.get("error") or "report cannot be exported")
            # Every image the helper will read passes the same checks as a file preview read (regular
            # file, not a credential store or .env, inside the hosted files root), so an export can never
            # copy a protected file under an image's name, even in Markdown-only mode.
            profile_home = _fs_profile_home(profile)
            for name in plan.get("reads") or []:
                image = source.parent / name
                if not await asyncio.to_thread(_is_host_file, str(image), profile):
                    await asyncio.to_thread(_hosted_fs_read_guard, image)
                await asyncio.to_thread(_fs_regular_file, image, profile_home)
            out_dir = await _delivery_folder(source, plan["writes"], session, payload.session_id, profile)
            result = await asyncio.to_thread(_run_helper, python, [*args, "--out-dir", str(out_dir)])
            if not result.get("ok"):
                raise HTTPException(status_code=422, detail=result.get("error") or "report cannot be exported")
    result.pop("source", None)  # the staging copy, gone by now
    return {**result, "formats": _availability(formats, result)}