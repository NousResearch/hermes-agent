"""Kept apps (``apps.*``): generated HTML previews kept as personal apps in the profile's home
(``hermes_cli/kept_apps.py``). Every method is profile-scoped, so a Desktop window keeps and
reopens apps in the focused agent's profile."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import Result
from .common import OkResult, ProfileParams
from .registry import method


class KeptAppAction(Result):
    """An owner-approved, host-rendered action: each run proposes one item on ``target``."""

    id: str
    kind: Literal["propose_item"]
    label: str
    target: str
    approved_at: int


class KeptAppReceipt(Result):
    id: str
    action: str
    label: str
    target: str
    value: str
    at: int
    profile: str
    repeated: bool = False


class KeptApp(Result):
    """``hermes_cli/kept_apps.py::_meta``: one kept app's stored metadata."""

    id: str
    title: str
    upkeep: Literal["static", "stateful"]
    network: bool
    source: str | None = None
    revision: int
    created_at: int
    updated_at: int
    source_path: str
    actions: list[KeptAppAction] = Field(default_factory=list)


class KeptAppsPayload(Result):
    apps: list[KeptApp]


class KeptAppResult(Result):
    app: KeptApp


class KeptAppGetResult(Result):
    app: KeptApp
    html: str
    data: dict[str, str] = Field(default_factory=dict)


class KeptAppIdParams(ProfileParams):
    id: str


class KeptAppKeepParams(ProfileParams):
    """``source`` names the preview the page came from; keeping it again adds a revision."""

    title: str
    html: str
    upkeep: Literal["static", "stateful"]
    network: bool = False
    source: str | None = None


class KeptAppDataParams(KeptAppIdParams):
    entries: dict[str, str]


class KeptAppActionResult(Result):
    action: KeptAppAction


class KeptAppActionApproveParams(KeptAppIdParams):
    label: str
    target: str


class KeptAppActionParams(KeptAppIdParams):
    action: str


class KeptAppActionRunParams(KeptAppActionParams):
    """``request_id`` is minted once per confirmation; a repeat returns the first receipt."""

    value: str
    request_id: str


class KeptAppReceiptResult(Result):
    receipt: KeptAppReceipt


class KeptAppProposalsResult(Result):
    items: list[KeptAppReceipt]


class KeptAppSnapshotStamp(Result):
    source: str | None = None
    revision: int | None = None
    identity: str
    taken_at: int
    live: bool


class KeptAppSnapshotPanel(KeptAppSnapshotStamp):
    panel: str
    keys: list[str]


class KeptAppSnapshotResult(Result):
    html: str
    snapshot: KeptAppSnapshotStamp
    panels: list[KeptAppSnapshotPanel]


method("apps.list", params=ProfileParams, result=KeptAppsPayload,
       doc="Every kept app of the profile, most recently kept first.")
method("apps.keep", params=KeptAppKeepParams, result=KeptAppResult,
       doc="Keep a page as an app, or as the next revision of the app kept from the same source.")
method("apps.get", params=KeptAppIdParams, result=KeptAppGetResult,
       doc="One kept app with its current source and saved entries (5082 when the id is unknown).")
method("apps.data.set", params=KeptAppDataParams, result=OkResult,
       doc="Replace a stateful app's saved entries; refused (5083) for a static app.")
method("apps.remove", params=KeptAppIdParams, result=OkResult,
       doc="Delete a kept app, its revisions and its saved entries.")
method("apps.action.approve", params=KeptAppActionApproveParams, result=KeptAppActionResult,
       doc="Owner approves a host-rendered action; each run proposes one item on its target list.")
method("apps.action.revoke", params=KeptAppActionParams, result=OkResult,
       doc="Withdraw an approved action; later runs are refused (5083).")
method("apps.action.run", params=KeptAppActionRunParams, result=KeptAppReceiptResult,
       doc="Run an approved action once per request id; a repeat returns the first receipt.")
method("apps.proposals", params=KeptAppIdParams, result=KeptAppProposalsResult,
       doc="Items approved actions proposed for this app, oldest first.")
method("apps.snapshot", params=KeptAppIdParams, result=KeptAppSnapshotResult,
       doc="One offline read-only HTML file of the app and its entries, without actions or live data.")
