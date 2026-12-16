"""``/api/image-brief``: Desktop's door to a profile's draft-only image brief (``/image brief``).

Thin HTTP over :mod:`agent.image_brief`, scoped to ``?profile=`` like the tools routes (the
active image backend and the brief file are both per profile). Nothing here generates an image
or calls a provider: reads resolve the brief against the backend's shape table, edits keep it a
draft, and confirm pins the resolved target only when the caller's displayed intent and target
still match what the server resolves now (409 with the fresh state otherwise). Every edit and
confirm is one locked read-modify-write shared with the CLI; a damaged brief file answers 409
``brief_unreadable`` on everything except DELETE, which always clears it.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict

from agent import image_brief
from agent.image_gen_provider import VALID_ASPECT_RATIOS
from hermes_cli.web_routers._common import _config_profile_scope, destructive_profile

router = APIRouter()

_FIELD_BY_KEY = {key: field for field, key in image_brief.FIELDS.items()}


class BriefPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: Optional[str] = None
    preserve_text: Optional[str] = None
    reference: Optional[str] = None
    starter: Optional[str] = None


class BriefFields(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shape: str = ""
    preserve_text: str = ""
    reference: str = ""
    starter: str = ""


class BriefTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider: str
    model: str
    shape: str
    size: str
    provider_id: Optional[str] = None  # stable backend id, present only when the backend reports one


class BriefConfirm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brief: BriefFields
    target: BriefTarget


async def _brief_thread(profile: Optional[str], fn: Callable[[], dict]) -> dict:
    # The Desktop picker supplies literal names, including a profile called "current".
    def run() -> dict:
        with _config_profile_scope(profile, named=bool(profile and profile.strip())):
            return fn()

    return await asyncio.to_thread(run)


@contextmanager
def _readable() -> Iterator[None]:
    """Map a damaged brief file to 409 ``brief_unreadable`` and a held lock to 503 ``brief_busy``."""
    try:
        yield
    except image_brief.BriefUnreadable as exc:
        raise HTTPException(status_code=409, detail={
            "code": "brief_unreadable", "error": str(exc),
            "message": "The saved image brief could not be read. Clear it to start over."}) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail={"code": "brief_busy", "message": str(exc)}) from exc


def _state(brief: dict[str, Any]) -> dict[str, Any]:
    from tools.image_generation_tool import active_image_shapes

    caps = active_image_shapes()
    return {"brief": image_brief.fields(brief), "exists": bool(brief),
            "backend": caps, "plan": image_brief.plan(brief, caps), "confirmed": image_brief.pinned_target(brief),
            "choices": {"shapes": list(VALID_ASPECT_RATIOS), "starters": list(image_brief.STARTERS)}}


@router.get("/api/image-brief")
async def get_image_brief(profile: Optional[str] = None) -> dict:
    def _read():
        with _readable():
            return _state(image_brief.load_brief())

    return await _brief_thread(profile, _read)


@router.patch("/api/image-brief")
async def patch_image_brief(body: BriefPatch, profile: Optional[str] = None) -> dict:
    profile = destructive_profile(profile, "PATCH /api/image-brief")
    changes = body.model_dump(exclude_unset=True)
    if not changes or any(v is None for v in changes.values()):
        raise HTTPException(status_code=400, detail={"code": "empty_patch", "fields": list(_FIELD_BY_KEY)})

    def _apply():
        with _readable(), image_brief.editing() as brief:
            for key, value in changes.items():
                error = image_brief.set_field(brief, _FIELD_BY_KEY[key], value)
                if error:  # raising inside editing() saves none of this patch
                    choices = VALID_ASPECT_RATIOS if key == "shape" else image_brief.STARTERS
                    raise HTTPException(status_code=400, detail={"code": error, "field": key, "choices": list(choices)})
        return _state(brief)

    return await _brief_thread(profile, _apply)


@router.delete("/api/image-brief")
async def delete_image_brief(profile: Optional[str] = None) -> dict:
    profile = destructive_profile(profile, "DELETE /api/image-brief")

    def _clear():
        with _readable():
            image_brief.clear_brief()
        return _state({})

    return await _brief_thread(profile, _clear)


@router.post("/api/image-brief/confirm")
async def confirm_image_brief(body: BriefConfirm, profile: Optional[str] = None) -> dict:
    """Pin the resolved target, only for exactly the intent and target the user was shown."""
    profile = destructive_profile(profile, "POST /api/image-brief/confirm")

    def _confirm():
        from tools.image_generation_tool import active_image_shapes

        with _readable(), image_brief.editing() as brief:
            if not brief:
                raise HTTPException(status_code=404, detail={"code": "no_brief"})
            caps = active_image_shapes()
            if (image_brief.fields(brief) != body.brief.model_dump()
                    or image_brief.plan(brief, caps)["target"] != body.target.model_dump(exclude_none=True)):
                raise HTTPException(status_code=409, detail={
                    "code": "stale", "state": _state(brief),
                    "message": "The brief or the image backend changed since it was shown; review it and confirm again."})
            image_brief.confirm(brief, caps)
        return _state(brief)

    return await _brief_thread(profile, _confirm)
