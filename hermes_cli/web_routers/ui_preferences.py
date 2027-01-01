"""``/api/ui-preferences``: the Webapp's door to this machine's UI preferences store (#145213).

Thin HTTP over :mod:`hermes_cli.ui_preferences`. The store belongs to the machine serving the
Webapp, so every browser and origin that opens it reads and writes the same document native
Desktop on this machine uses (through its preload capability, not this route). Mounted only on
surfaces whose policy names ``ui_preferences`` (404 elsewhere) and, like every ``/api/`` route,
only past the session-token / sign-in gate.

The sidebar order is the one part that belongs to an account (#170471): connected machines exchange
it, so one person's order must not become another's. Hermes has one owner, and the session token,
the password and the Portal sign-in all mean that owner; only a provider that can admit several
accounts (``single_account`` unset) has its accounts kept apart here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from hermes_cli import ui_preferences

router = APIRouter()

_ORDER = "hermes.desktop.portalSidebar."
#: The keys kept per account, with the value one without an order of its own reads: stated, not
#: left out, so a browser that changes accounts neither keeps nor uploads the previous one's.
_ACCOUNT_KEYS = {
    f"{_ORDER}agentChatOrder.v1": "{}",
    f"{_ORDER}agentOrderByMachine.v1": "{}",
    f"{_ORDER}machineOrder.v1": "[]",
    f"{_ORDER}projectOrderByAgent.v1": "{}",
    f"{_ORDER}sectionOrder.v1": "[]",
}
_ACCOUNT_MARK = ".account."


def _account_suffix(request: Request) -> str:
    """Where this request's account keeps its order: "" for the owner."""
    session = getattr(request.state, "session", None)
    if session is None:
        return ""
    from hermes_cli.dashboard_auth.registry import get_provider

    provider = get_provider(session.provider)
    if provider is not None and provider.single_account:
        return ""
    account = "\0".join((session.provider, session.issuer, session.user_id))
    return _ACCOUNT_MARK + hashlib.sha256(account.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def _stored(values: Mapping[str, Optional[str]], suffix: str) -> dict[str, Optional[str]]:
    """A client's keys as the store names them for this account."""
    if any(_ACCOUNT_MARK in key for key in values):
        raise HTTPException(status_code=400, detail="unsupported preference key")
    return {key + suffix if key in _ACCOUNT_KEYS else key: value for key, value in values.items()}


def _served(snapshot: dict, suffix: str) -> dict:
    """The store as this account sees it: its own order, and no sign of another's."""
    stored = snapshot["values"]
    values = {key: value for key, value in stored.items() if _ACCOUNT_MARK not in key}
    if suffix:
        values.update({key: stored.get(key + suffix, empty) for key, empty in _ACCOUNT_KEYS.items()})
    return {**snapshot, "values": values, "orderAccount": suffix.removeprefix(_ACCOUNT_MARK) or "owner"}


class PreferencesPatch(BaseModel):
    #: Per-key changes; ``null`` deletes the key (the renderer's "back to default").
    values: dict[str, Optional[str]] = Field(default_factory=dict)
    #: Last store values the caller knew before editing JSON list/record keys, for lock-atomic rebase.
    bases: dict[str, Optional[str]] = Field(default_factory=dict)
    #: This browser's first contact with the store generation: adds only the keys the store
    #: lacks, never overwriting or deleting one.
    seed: bool = False


@router.get("/api/ui-preferences")
def get_ui_preferences(request: Request) -> dict:
    try:
        return _served(ui_preferences.read_preferences(), _account_suffix(request))
    except ui_preferences.PreferencesBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.patch("/api/ui-preferences")
def patch_ui_preferences(body: PreferencesPatch, request: Request) -> dict:
    suffix = _account_suffix(request)
    values, bases = _stored(body.values, suffix), _stored(body.bases, suffix)
    try:
        return _served(ui_preferences.write_preferences(values, seed=body.seed, bases=bases or None), suffix)
    except ui_preferences.PreferencesError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ui_preferences.PreferencesBusy as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
