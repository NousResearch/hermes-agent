"""The Desktop preview's Publish menu: hosts and audiences, release, status readback, withdraw.

- ``GET /api/fs/publication`` lists installed publish hosts with the audiences each enforces, what
  would be uploaded, and this preview's record (draft versus live).
- ``POST /api/fs/publication/publish`` releases (first time, or to the same link again).
- ``POST /api/fs/publication/refresh`` reads the host's status back into the record.
- ``POST /api/fs/publication/withdraw`` withdraws, believed only after the host reports it gone.

The source is the previewed file, or for an HTML page the folder that holds it (an app's assets
sit beside its page). It resolves through the same owned-session checks as a file preview. A file
on an SSH workspace is refused: uploads run on this host. Rules: :mod:`agent.publications`.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from agent import publications
from hermes_cli.web_deps import late
from hermes_cli.web_routers.files import _fs_download_path, _fs_owned_session, _remote_fs_backend

router = APIRouter()

_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_HTML_SUFFIXES = frozenset({".html", ".htm"})


class PublicationTarget(BaseModel):
    path: str
    session_id: Optional[str] = None


class PublicationRelease(PublicationTarget):
    host: str
    audience: str
    viewers: list[str] = []


async def _source(path: str, session_id: Optional[str], profile: Optional[str]) -> Path:
    session = await _fs_owned_session(session_id, profile)
    if await asyncio.to_thread(_remote_fs_backend, path, profile) is not None:
        raise HTTPException(status_code=409, detail="remote_workspace")
    file = await _fs_download_path(path, profile, session_id, session=session, decode_fallback=False,
                                   own_sandbox_only=True)
    return file.parent if file.suffix.lower() in _HTML_SUFFIXES else file


async def _run(profile: Optional[str], fn, *args, **kwargs):
    with _config_profile_scope(profile):
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        except publications.PublicationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/api/fs/publication")
async def publication_view(path: str, session_id: Optional[str] = None, profile: Optional[str] = None):
    source = await _source(path, session_id, profile)
    return await _run(profile, publications.view, session_id or "", source)


@router.post("/api/fs/publication/publish")
async def publication_publish(body: PublicationRelease, profile: Optional[str] = None):
    source = await _source(body.path, body.session_id, profile)
    record = await _run(profile, publications.publish, body.session_id or "", source,
                        host_name=body.host, audience=body.audience, viewers=body.viewers)
    return {"record": record}


@router.post("/api/fs/publication/refresh")
async def publication_refresh(body: PublicationTarget, profile: Optional[str] = None):
    source = await _source(body.path, body.session_id, profile)
    return {"record": await _run(profile, publications.refresh, body.session_id or "", source)}


@router.post("/api/fs/publication/withdraw")
async def publication_withdraw(body: PublicationTarget, profile: Optional[str] = None):
    source = await _source(body.path, body.session_id, profile)
    return {"record": await _run(profile, publications.withdraw, body.session_id or "", source)}
