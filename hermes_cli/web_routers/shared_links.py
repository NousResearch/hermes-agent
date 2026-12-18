"""``/api/shared-links``: list, check, revoke and forget the conversations a profile shared.

Thin HTTP over :mod:`hermes_cli.shared_links`. Every request resolves ONE profile home (the
``profile`` query parameter, else the request's own profile) and reads and writes only that
home's records, so one profile can neither see nor revoke another's links. Provider calls run
per item: an unreachable provider fails its own items and leaves them retryable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from hermes_cli import shared_links
from hermes_cli.web_deps import late

router = APIRouter()

_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")

_MAX_ITEMS = 100


class SharedLinkRef(BaseModel):
    provider: str = Field(min_length=1, max_length=64)
    remote_id: str = Field(min_length=1, max_length=128)


class SharedLinksBody(BaseModel):
    items: list[SharedLinkRef] = Field(min_length=1, max_length=_MAX_ITEMS)


def _home(profile: Optional[str]) -> Path:
    from hermes_constants import get_hermes_home

    with _config_profile_scope(profile):
        return get_hermes_home()


def _refs(body: SharedLinksBody) -> list[dict]:
    return [ref.model_dump() for ref in body.items]


@router.get("/api/shared-links")
def list_shared_links(profile: Optional[str] = None) -> dict:
    return shared_links.list_links(_home(profile))


@router.post("/api/shared-links/revoke")
def revoke_shared_links(body: SharedLinksBody, profile: Optional[str] = None) -> dict:
    return shared_links.revoke(_home(profile), _refs(body))


@router.post("/api/shared-links/verify")
def verify_shared_links(body: SharedLinksBody, profile: Optional[str] = None) -> dict:
    return shared_links.verify(_home(profile), _refs(body))


@router.post("/api/shared-links/forget")
def forget_shared_links(body: SharedLinksBody, profile: Optional[str] = None) -> dict:
    return shared_links.forget(_home(profile), _refs(body))
