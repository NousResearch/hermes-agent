"""Hosted Artifacts for the Library: the signed-in person's list and its thumbnails, kept on disk.

The kept list answers first. Hermes asks the Artifacts service only when a person gives a cue (the Library opens,
the window comes back, Refresh) or this Hermes has just published, never on a timer, and at most once a minute
unless the ask is forced. An unchanged list costs one conditional request that answers 304.

Hermes signs in with the pass the Portal gives its own sign-in. That pass only views: sharing, copying and
deleting stay in the Portal. Only an account whose sign-in carries the ``hosted-artifacts`` feature reaches any
route here; for everyone else they answer 404 and nothing is asked or kept.
"""

from __future__ import annotations

import base64
import hashlib
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit

import requests
from fastapi import APIRouter, HTTPException, Request, Response

from hermes_cli.nous_account import resolve_nous_portal_base_url
from hermes_cli.web_routers._common import config_scoped_to_thread, log as _log
from hermes_cli.web_routers.sessions import _conditional_list_response
from hermes_constants import get_hermes_home, mkdir_under_hermes_home
from tools.gateway_skills import account_claims, token_flags
from tools.managed_tool_gateway import read_nous_access_token
from utils import atomic_json_write, read_json_or_empty

router = APIRouter()

FEATURE = "hosted-artifacts"
#: An ask that is not forced is answered from what is kept until the last ask is this old.
ASK_EVERY_SECONDS = 60
_PAGE_SIZE = 48
_TIMEOUT_SECONDS = 15
_THUMBNAIL_TYPES = {"image/jpeg": "jpg", "image/webp": "webp", "image/png": "png"}

_lock = threading.Lock()
#: When the service last had no picture for an artifact version: it is not asked again within the minute.
_no_picture: dict[str, float] = {}
#: The viewer's pass, by Portal and account. Memory only: it is a credential, and a new one costs one request.
_passes: dict[str, dict[str, Any]] = {}


class _Refused(Exception):
    """The Portal or the Artifacts service would not answer this sign-in: its access is gone."""


def _account() -> str:
    """Which kept list is this person's, without asking anyone: the Portal and the account the sign-in names."""
    if FEATURE not in token_flags():
        # The feature left this account: nothing kept for it stays either.
        shutil.rmtree(get_hermes_home() / "cache" / "hosted-artifacts", ignore_errors=True)
        raise HTTPException(status_code=404)
    claims = account_claims()
    named = "\0".join(str(part) for part in (resolve_nous_portal_base_url(), claims.get("sub"), claims.get("org_id")))
    return hashlib.sha256(named.encode("utf-8")).hexdigest()[:16]


def _kept_dir(account: str) -> Path:
    return get_hermes_home() / "cache" / "hosted-artifacts" / account


def _viewer_pass(account: str, *, fresh: bool = False) -> dict[str, Any]:
    """The five-minute pass the Artifacts service accepts, exchanged for the Hermes sign-in and reused while it
    has a minute left."""
    with _lock:
        held = _passes.get(account)
        if held and not fresh and held["until"] - time.monotonic() > 60:
            return held
        token = read_nous_access_token()
        if not token:
            raise _Refused("signed out")
        portal = resolve_nous_portal_base_url().rstrip("/")
        answer = requests.post(f"{portal}/api/artifacts/native-token", headers={"Authorization": f"Bearer {token}"},
                               timeout=_TIMEOUT_SECONDS)
        if answer.status_code in (401, 403):
            raise _Refused(f"the Portal answered {answer.status_code}")
        answer.raise_for_status()
        grant = answer.json()
        origin = urlsplit(str(grant.get("apiOrigin") or ""))
        if not grant.get("token") or not (origin.scheme == "https" or origin.hostname in ("127.0.0.1", "localhost")):
            raise requests.RequestException("The Portal named no Artifacts service")
        _passes[account] = {
            "token": grant["token"], "api": f"{origin.scheme}://{origin.netloc}", "view_only": bool(grant.get("viewOnly")),
            "until": time.monotonic() + max(0, int(grant.get("expiresAt", 0)) - time.time()),
        }
        return _passes[account]


def _ask(account: str, path: str, *, validator: Optional[str] = None) -> requests.Response:
    """One GET to the Artifacts service as the viewer. A 401 means the pass lapsed early: ask once more with a new one."""
    for fresh in (False, True):
        held = _viewer_pass(account, fresh=fresh)
        headers = {"Authorization": f"Bearer {held['token']}"}
        if validator:
            headers["If-None-Match"] = validator
        answer = requests.get(f"{held['api']}{path}", headers=headers, timeout=_TIMEOUT_SECONDS)
        if answer.status_code != 401:
            break
    if answer.status_code in (401, 403):
        raise _Refused(f"the Artifacts service answered {answer.status_code}")
    return answer


def _thumbnail_path(account: str, artifact_id: str, version: int) -> Optional[Path]:
    return next(iter((_kept_dir(account) / "thumbs").glob(f"{artifact_id}_v{version}.*")), None)


def _drop_stale_thumbnails(account: str, items: list[dict[str, Any]]) -> None:
    """Keep one picture per listed artifact, of the version the list names; a suspended one keeps none."""
    current = {f"{item['id']}_v{item['head_version']}" for item in items if not item.get("suspended")}
    for kept in (_kept_dir(account) / "thumbs").glob("*"):
        if kept.stem not in current:
            kept.unlink(missing_ok=True)


def _sync(account: str, kept: dict[str, Any]) -> dict[str, Any]:
    """Ask whether the list changed and keep the answer. Raises ``_Refused`` or ``requests.RequestException``."""
    first = _ask(account, f"/v1/artifacts?scope=all&limit={_PAGE_SIZE}", validator=kept.get("validator"))
    if first.status_code == 304:
        listed = {**kept, "checked_at": int(time.time() * 1000)}
    else:
        first.raise_for_status()
        page = first.json()
        items = list(page["items"])
        cursor = page.get("next_cursor")
        while cursor:
            more = _ask(account, f"/v1/artifacts?scope=all&limit={_PAGE_SIZE}&cursor={cursor}")
            more.raise_for_status()
            items.extend(more.json()["items"])
            cursor = more.json().get("next_cursor")
        listed = {"items": items, "counts": page.get("counts"), "validator": first.headers.get("ETag"),
                  "checked_at": int(time.time() * 1000)}
        _drop_stale_thumbnails(account, items)
    mkdir_under_hermes_home(_kept_dir(account))
    atomic_json_write(_kept_dir(account) / "list.json", listed, indent=None, mode=0o600)
    return listed


def _list(check: bool, force: bool) -> dict[str, Any]:
    account = _account()
    kept = read_json_or_empty(_kept_dir(account) / "list.json")
    recent = time.time() * 1000 - (kept.get("checked_at") or 0) < ASK_EVERY_SECONDS * 1000
    problem = None
    if force or (check and not recent):
        try:
            kept = _sync(account, kept)
        except _Refused as refused:
            # Access is gone: so is everything kept for it, pictures included.
            _log.info("hosted artifacts: %s", refused)
            shutil.rmtree(_kept_dir(account), ignore_errors=True)
            with _lock:
                _passes.pop(account, None)
            kept, problem = {}, "refused"
        except (requests.RequestException, ValueError, KeyError):
            _log.warning("hosted artifacts: the list could not be refreshed", exc_info=True)
            problem = "offline"
    held = _passes.get(account) or {}
    return {
        "items": kept.get("items") or [], "counts": kept.get("counts"), "checked_at": kept.get("checked_at"),
        "portal_url": resolve_nous_portal_base_url().rstrip("/"), "view_only": held.get("view_only", True),
        "problem": problem,
    }


@router.get("/api/hosted-artifacts")
async def get_hosted_artifacts(request: Request, check: bool = False, force: bool = False, profile: Optional[str] = None):
    """The person's artifacts as kept. ``check`` asks the service when the last ask is a minute old; ``force`` asks
    now. ``problem`` says why an ask failed: ``offline`` keeps the list, ``refused`` means access is gone."""
    return _conditional_list_response(request, await config_scoped_to_thread(profile, lambda: _list(check, force)))


def _thumbnail(artifact_id: str, version: int) -> Optional[bytes]:
    account = _account()
    listed = read_json_or_empty(_kept_dir(account) / "list.json").get("items") or []
    # Only a picture of what the kept list names is fetched or served: nothing for an artifact whose access went.
    if not any(item.get("id") == artifact_id and item.get("head_version") == version and not item.get("suspended")
               for item in listed):
        raise HTTPException(status_code=404)
    kept = _thumbnail_path(account, artifact_id, version)
    if kept is not None:
        return kept.read_bytes()
    asked = f"{account}/{artifact_id}/{version}"
    if time.monotonic() - _no_picture.get(asked, -ASK_EVERY_SECONDS) < ASK_EVERY_SECONDS:
        return None
    try:
        answer = _ask(account, f"/v1/artifacts/{artifact_id}/thumbnail?v={version}")
    except (_Refused, requests.RequestException):
        return None
    ending = _THUMBNAIL_TYPES.get(answer.headers.get("Content-Type", "").split(";")[0].strip())
    if answer.status_code != 200 or not ending:
        _no_picture[asked] = time.monotonic()
        return None  # not drawn yet, or not for this viewer: the card keeps its cover
    target = _kept_dir(account) / "thumbs" / f"{artifact_id}_v{version}.{ending}"
    mkdir_under_hermes_home(target.parent)
    pending = target.with_name(f".{target.name}.{threading.get_ident()}")
    pending.write_bytes(answer.content)
    pending.chmod(0o600)
    pending.replace(target)
    return answer.content


@router.get("/api/hosted-artifacts/{artifact_id}/thumbnail")
async def get_hosted_artifact_thumbnail(artifact_id: str, v: int, profile: Optional[str] = None):
    """The artifact's picture at version ``v`` as a data URL, from disk once fetched. 204: it has none yet."""
    picture = await config_scoped_to_thread(profile, lambda: _thumbnail(artifact_id, v))
    if picture is None:
        return Response(status_code=204)
    kind = "image/webp" if picture[:4] == b"RIFF" else "image/png" if picture[:4] == b"\x89PNG" else "image/jpeg"
    return {"data_url": f"data:{kind};base64,{base64.b64encode(picture).decode('ascii')}"}


@router.post("/api/hosted-artifacts/pass")
async def post_hosted_artifact_pass(profile: Optional[str] = None):
    """The viewer's pass, for the app to sign the embedded viewer's requests with. It lives five minutes."""

    def _held() -> dict[str, Any]:
        try:
            held = _viewer_pass(_account())
        except (_Refused, requests.RequestException) as refused:
            raise HTTPException(status_code=503, detail="The artifact viewer could not sign in.") from refused
        return {"token": held["token"], "api_origin": held["api"], "view_only": held["view_only"],
                "expires_in": max(0, int(held["until"] - time.monotonic()))}

    return await config_scoped_to_thread(profile, _held)
