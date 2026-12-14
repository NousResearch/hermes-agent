"""Authenticated Settings operations, separate from the signed worker transport."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sqlite3
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from hermes_cli import projects_db
from hermes_cli.config import get_config_path, is_managed
from hermes_cli.config_backend import write_config_key
from hermes_cli.web_deps import late
from hermes_cli.web_routers import device_worker
from hermes_cli.web_routers._common import config_scoped_to_thread, config_write_scope, destructive_profile, http_failure
from hermes_cli.web_server_surface import surface

router = APIRouter()
router.include_router(device_worker.router)
_require_token = late("_require_token")


class Offer(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(max_length=48)
    peer: str = Field(max_length=48)
    url: str = Field(max_length=512)
    project: str = Field(max_length=48)
    root: str = Field(max_length=4096)
    terminal: StrictBool
    invitation: str | None = Field(default=None, max_length=256)


class Device(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    code: str = Field(max_length=256)


class Exchange(Device):
    other: str = Field(max_length=256)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class LinkRequest(_Strict):
    connection_id: str = Field(alias="connectionId", min_length=1, max_length=128)
    root: str = Field(min_length=1, max_length=4096)
    terminal: StrictBool


class RequestRef(_Strict):
    request_id: str = Field(alias="id", pattern="^[a-f0-9]{64}$")


class Approval(RequestRef):
    root: str = Field(min_length=1, max_length=4096)
    terminal: StrictBool


class Balance(_Strict):
    enabled: StrictBool


class Info(_Strict):
    action: Literal["info"]


class Incoming(_Strict):
    action: Literal["offer"]
    code: str = Field(max_length=256, pattern=r"^[a-zA-Z0-9._-]+$")
    revision: str = Field(pattern="^[a-f0-9]{40}([a-f0-9]{24})?$")
    commitment: str = Field(pattern="^[a-f0-9]{64}$")


class Status(RequestRef):
    action: Literal["status"]


class Withdraw(RequestRef):
    action: Literal["withdraw"]
    proof: str = Field(pattern="^[a-f0-9]{64}$")


def _projects():
    from hermes_cli.boot_bootstrap import read_git_head

    if not projects_db.projects_db_path().is_file():
        return None, []
    try:
        with projects_db.connect_closing() as db:
            active = projects_db.get_active_id(db)
            projects = projects_db.list_projects(db)
    except (OSError, sqlite3.Error):
        return None, []  # Missing hints must not prevent revocation.
    suggestion, choices = None, []
    for project in sorted(projects, key=lambda item: item.id != active):
        root = project.primary_path
        if not root:
            continue
        item = {"project": project.slug, "root": root}
        if project.id == active:
            suggestion = item
        # Only a hint: don't run filters/status on every project when Settings polls.
        # The chosen root, revision AND cleanliness are checked on request and approval.
        if Path(root).is_absolute() and (Path(root) / ".git").exists() and (head := read_git_head(Path(root))):
            choices.append(dict(item, revision=head))
        if len(choices) == 16:
            break
    return suggestion, choices


def _blocked() -> bool:
    from agent.subagents.config import _load_config
    from agent.safe_worker_policy import safe_worker_enabled

    return is_managed() or safe_worker_enabled() or _load_config().get("cluster") != {}


def _list(owner: bool, blocked: bool) -> dict:
    from agent.subagents.cluster import pairing, saved, transport
    from agent.subagents.config import _load_config

    devices = pairing.state()
    suggestion, projects = (None, []) if blocked else _projects()
    return {"blocked": blocked, "devices": devices, "suggestion": None if devices else suggestion,
            "balance": _load_config().get("balance_linked_devices") is True, "machine": saved.machine_name(),
            "connections": transport.connections() if owner and not blocked else [],
            "requests": saved.state() if owner else [], "projects": projects if owner else []}


def _apply(action: str, body: BaseModel | None, owner: bool):
    from agent.subagents.cluster import pairing, saved

    blocked = _blocked()
    try:
        if body is None:
            return _list(owner, blocked)
        if blocked and action not in {"remove", "dismiss", "withdraw"}:
            raise HTTPException(status_code=409, detail="managed")
        if action == "info":
            return {"machine": saved.machine_name()}
        operations = {"offer": pairing.offer, "link": pairing.link, "remove": pairing.remove, "check": pairing.check,
                      "request": saved.request, "approve": saved.approve, "refresh": saved.refresh,
                      "dismiss": saved.dismiss, "receive": saved.receive, "status": saved.receipt,
                      "withdraw": saved.receipt}
        return operations[action](**body.model_dump(exclude={"action"}))
    except ValueError as exc:
        reasons = {"offline", "expired", "mismatch", "names", "address", "checkout", "conflict"}
        detail = str(exc) if str(exc) in reasons else "mismatch"
        raise HTTPException(status_code=400, detail=detail) from None
    except (OSError, sqlite3.Error):
        raise HTTPException(status_code=409, detail="storage") from None


def _owner(request: Request) -> bool:
    """Machine exchange credentials are not the receiving owner's approval gesture."""
    from hermes_cli import web_server
    from hermes_cli.web_server_boundary import loopback_browser_token

    if getattr(request.state, "native_http_principal", None):
        return True
    if surface(request.app.state) != "webapp":
        return False
    if getattr(request.app.state, "auth_required", False):
        return bool(getattr(request.state, "webapp_sign_in", None))
    return bool(web_server._has_valid_session_token(request) and loopback_browser_token(
        request, web_server._SESSION_TOKEN, web_server._SESSION_HEADER_NAME))


async def _device_request(request: Request, profile: str | None, action: str, body: BaseModel | None = None):
    _require_token(request)
    target = destructive_profile(profile, "/api/delegation/devices")
    owner = _owner(request)
    if not owner and (action in {"request", "approve", "dismiss", "refresh"}
                      or (action != "list" and surface(request.app.state) == "webapp")):
        raise HTTPException(status_code=403, detail="owner")
    return await config_scoped_to_thread(target, lambda: _apply(action, body, owner))


@router.get("/api/delegation/devices")
async def list_devices(request: Request, profile: str | None = None):
    return await _device_request(request, profile, "list")


@router.post("/api/delegation/devices/offer")
async def offer(request: Request, body: Offer, profile: str | None = None):
    return await _device_request(request, profile, "offer", body)


@router.post("/api/delegation/devices/link")
async def link(request: Request, body: Exchange, profile: str | None = None):
    return await _device_request(request, profile, "link", body)


@router.post("/api/delegation/devices/check")
async def check(request: Request, body: Device, profile: str | None = None):
    return await _device_request(request, profile, "check", body)


@router.post("/api/delegation/devices/remove")
async def remove(request: Request, body: Device, profile: str | None = None):
    return await _device_request(request, profile, "remove", body)


@router.post("/api/delegation/devices/request")
async def request_link(request: Request, body: LinkRequest, profile: str | None = None):
    return await _device_request(request, profile, "request", body)


@router.post("/api/delegation/devices/approve")
async def approve(request: Request, body: Approval, profile: str | None = None):
    return await _device_request(request, profile, "approve", body)


@router.post("/api/delegation/devices/refresh")
async def refresh(request: Request, body: RequestRef, profile: str | None = None):
    return await _device_request(request, profile, "refresh", body)


@router.post("/api/delegation/devices/dismiss")
async def dismiss(request: Request, body: RequestRef, profile: str | None = None):
    return await _device_request(request, profile, "dismiss", body)


@router.post("/api/delegation/devices/exchange")
async def exchange(request: Request, body: Info | Incoming | Status | Withdraw, profile: str | None = None):
    _require_token(request)
    if profile != "default":
        raise HTTPException(status_code=400, detail="profile")
    # Never forward a remote action into the owner operation table by name.
    action = {"info": "info", "offer": "receive", "status": "status", "withdraw": "withdraw"}[body.action]
    return await config_scoped_to_thread(profile, lambda: _apply(action, body, False))


@router.post("/api/delegation/devices/balance")
async def balance(request: Request, body: Balance, profile: str | None = None):
    _require_token(request)
    if not _owner(request):
        raise HTTPException(status_code=403, detail="owner")
    target = destructive_profile(profile, "/api/delegation/devices/balance")

    def save():
        with config_write_scope(target), http_failure("Cannot update device preference", 409, detail="storage"):
            if _blocked():
                raise HTTPException(status_code=409, detail="managed")
            write_config_key(get_config_path(), "delegation.balance_linked_devices", body.enabled)
            return {"balance": body.enabled}

    return await asyncio.to_thread(save)
