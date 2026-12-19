"""Kept apps (``apps.*``): generated HTML previews kept as personal apps in the profile's home
(``hermes_cli/kept_apps.py``). Every method is profile-scoped, so a Desktop window keeps and
reopens apps in the focused agent's profile."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from .base import Result
from .common import OkResult, ProfileParams
from .registry import canonical_method, method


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


# -- Routine buttons: the authority serves these only, for the owner on this machine ----------


class KeptAppRoutineView(Result):
    """What the owner reads before approving: the routine as it is now."""

    id: str
    name: str
    schedule: str
    destination: str | None = None
    prompt: str
    script: bool
    skills: list[str] = Field(default_factory=list)
    model: str | None = None


class KeptAppRoutinePreviewParams(KeptAppIdParams):
    routine: str


class KeptAppRoutinePreviewResult(Result):
    """``fingerprint``, ``agent`` and ``app_revision`` are the pins an approval echoes back."""

    routine: KeptAppRoutineView
    fingerprint: str
    agent: str
    app_revision: int


class KeptAppRoutineBinding(Result):
    id: str
    label: str
    routine: str
    routine_name: str
    fingerprint: str
    destination: str | None = None
    agent: str
    app_revision: int
    approved_at: int


class KeptAppRoutineBindingStatus(KeptAppRoutineBinding):
    """``status`` is ``ready`` or the refusal a run would get now (``routine_changed`` ...)."""

    status: str


class KeptAppRoutineBindParams(KeptAppRoutinePreviewParams):
    label: str
    fingerprint: str
    app_revision: int


class KeptAppRoutineBindResult(Result):
    binding: KeptAppRoutineBinding


class KeptAppRoutineParams(KeptAppIdParams):
    binding: str


class KeptAppRoutineRunParams(KeptAppRoutineParams):
    """No value, prompt or destination: the button runs the approved routine exactly as pinned."""

    request_id: str


class KeptAppRoutineListResult(Result):
    bindings: list[KeptAppRoutineBindingStatus]


class KeptAppRoutineReceipt(Result):
    id: str
    binding: str
    routine: str
    routine_name: str
    destination: str | None = None
    agent: str
    at: int
    repeated: bool


class KeptAppRoutineRunResult(Result):
    receipt: KeptAppRoutineReceipt


canonical_method("apps.routine.preview", params=KeptAppRoutinePreviewParams, result=KeptAppRoutinePreviewResult,
                 doc="Owner only: an existing routine as it is now, with the pins an approval binds to.")
canonical_method("apps.routine.bind", params=KeptAppRoutineBindParams, result=KeptAppRoutineBindResult,
                 doc="Owner only: approve a button for that routine exactly as previewed "
                     "(routine_changed / app_changed when it moved since).")
canonical_method("apps.routine.unbind", params=KeptAppRoutineParams, result=OkResult,
                 doc="Owner only: withdraw a routine button.")
canonical_method("apps.routine.list", params=KeptAppIdParams, result=KeptAppRoutineListResult,
                 doc="Owner only: the app's routine buttons, each with whether a run would go ahead now.")
canonical_method("apps.routine.run", params=KeptAppRoutineRunParams, result=KeptAppRoutineRunResult,
                 doc="Owner only: run the approved routine once per request id; refuses a changed, deleted "
                     "or paused routine, another agent, a changed app and a run already pending.")


# -- Issue buttons: a narrowly typed connector, owner on this machine only ---------------------


class KeptAppIssueBindParams(KeptAppIdParams):
    """The repository is chosen here, outside the page; issues always go to GitHub."""

    label: str
    repo: str
    app_revision: int


class KeptAppIssueBinding(Result):
    id: str
    label: str
    api: str
    repo: str
    agent: str
    app_revision: int
    approved_at: int


class KeptAppIssueBindingStatus(KeptAppIssueBinding):
    status: str


class KeptAppIssueBindResult(Result):
    binding: KeptAppIssueBinding


class KeptAppIssueParams(KeptAppIdParams):
    binding: str


class KeptAppIssueFileParams(KeptAppIssueParams):
    """Title and body are typed in the host dialog; ``request_id`` is minted once per confirmation."""

    title: str
    body: str | None = None
    request_id: str


class KeptAppIssueReceipt(Result):
    id: str
    binding: str
    repo: str
    api: str
    title: str
    status: Literal["pending", "filed", "unknown"]
    number: int | None = None
    url: str = ""
    agent: str
    at: int
    repeated: bool = False


class KeptAppIssueListResult(Result):
    """``api``, ``agent`` and ``app_revision`` are what a new button would bind to now."""

    bindings: list[KeptAppIssueBindingStatus]
    filed: list[KeptAppIssueReceipt]
    api: str
    agent: str
    app_revision: int


class KeptAppIssueFileResult(Result):
    receipt: KeptAppIssueReceipt


canonical_method("apps.issue.bind", params=KeptAppIssueBindParams, result=KeptAppIssueBindResult,
                 doc="Owner only: approve a button that files one issue per confirmation in one repo.")
canonical_method("apps.issue.unbind", params=KeptAppIssueParams, result=OkResult,
                 doc="Owner only: withdraw an issue button; filed receipts stay.")
canonical_method("apps.issue.list", params=KeptAppIdParams, result=KeptAppIssueListResult,
                 doc="Owner only: the app's issue buttons with their status, and issues they filed.")
canonical_method("apps.issue.file", params=KeptAppIssueFileParams, result=KeptAppIssueFileResult,
                 doc="Owner only: file one issue per request id; a repeat returns the first receipt.")
