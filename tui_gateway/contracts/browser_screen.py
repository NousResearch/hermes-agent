"""Cross-platform CDP Browser Screen (``methods_browser_screen.py``): list, watch, and take over
the agent's live browser tabs on every OS (macOS, Linux, Windows).

Every RPC is profile-scoped (``ProfileParams``) and answers only for that profile's browsers and
control lease. ``viewer_id`` is minted server-side per connection and acts as a capability for
control acquisition, release, input, and tab actions; snapshots and broadcasts redact it to
``viewer_hash``.
"""

from __future__ import annotations

from pydantic import Field

from .base import Params, Payload, Result, WireEnum
from .common import ProfileParams
from .display import LeaseHolder
from .registry import event, method


# ── shapes ────────────────────────────────────────────────────────────────────────────────────


class BrowserBackendKind(WireEnum):
    local = "local"
    real_profile = "real_profile"
    cloud = "cloud"
    cdp_override = "cdp_override"


class BrowserInputKind(WireEnum):
    click = "click"
    mouse = "mouse"
    wheel = "wheel"
    key = "key"
    text = "text"


class BrowserMouseAction(WireEnum):
    down = "down"
    move = "move"
    hover = "hover"
    up = "up"


class BrowserActionKind(WireEnum):
    resize = "resize"
    clear_resize = "clear_resize"
    reload = "reload"
    focused_field = "focused_field"


class BrowserFieldKind(WireEnum):
    text = "text"
    username = "username"
    password = "password"
    code = "code"


class BrowserLease(Result):
    """``browser/screen/lease.py::BrowserLease`` redacted for clients: raw ``viewer_id`` stays on
    the gateway while ``viewer_hash`` lets the holder recognize itself."""

    holder: LeaseHolder
    viewer_id: None = None
    viewer_hash: str | None = None
    target_id: str | None = None
    since: float
    last_activity: float
    idle_timeout_s: float
    epoch: int
    reason: str = ""


class BrowserTabInfo(Result):
    """One streamable page target on a live browser belonging to this profile."""

    target_id: str
    url: str = ""
    title: str = ""
    session_id: str | None = None
    owned: bool = False
    driven: bool = False
    execution_closed: bool = False
    resizable: bool = False
    backend: BrowserBackendKind = BrowserBackendKind.local


# ── methods ───────────────────────────────────────────────────────────────────────────────────


class BrowserTabsParams(ProfileParams):
    session_id: str | None = None
    only_owned: bool | None = None
    viewer_id: str | None = None


class BrowserTabsResult(Result):
    profile_key: str
    running: bool
    lease: BrowserLease
    tabs: list[BrowserTabInfo] = Field(default_factory=list)


method("browser.tabs", params=BrowserTabsParams, result=BrowserTabsResult,
       doc="List streamable open page targets on this profile's live browsers without launching one.")


class BrowserObserveParams(ProfileParams):
    session_id: str | None = None
    target_id: str
    viewer_id: str | None = None
    max_width: int | None = None
    max_height: int | None = None
    quality: int | None = None


class BrowserObserveResult(Result):
    ticket: str
    path: str
    viewer_id: str
    profile_key: str
    tab: BrowserTabInfo
    lease: BrowserLease


method("browser.observe", params=BrowserObserveParams, result=BrowserObserveResult,
       doc="Mint a single-use ticket for /api/browser/ws and a connection-bound viewer id.")


class BrowserControlStatusParams(ProfileParams):
    viewer_id: str | None = None


class BrowserControlResult(Result):
    profile_key: str
    lease: BrowserLease
    by_you: bool
    viewer_id: str | None = None


method("browser.control.status", params=BrowserControlStatusParams, result=BrowserControlResult,
       doc="Read who currently holds control of this profile's browser.")


class BrowserControlAcquireParams(ProfileParams):
    session_id: str | None = None
    viewer_id: str | None = None
    target_id: str
    reason: str | None = None


method("browser.control.acquire", params=BrowserControlAcquireParams, result=BrowserControlResult,
       doc="Take human control of this profile's browser, fencing agent browser calls until release.")


class BrowserControlReleaseParams(ProfileParams):
    viewer_id: str
    target_id: str
    epoch: int


method("browser.control.release", params=BrowserControlReleaseParams, result=BrowserControlResult,
       doc="Hand control back to the agent and restore any viewport override set by this viewer.")


class BrowserInputEvent(Params):
    kind: BrowserInputKind
    x: float | None = None
    y: float | None = None
    button: str | None = None
    click_count: int | None = None
    action: BrowserMouseAction | None = None
    t: float | None = None
    delta_x: float | None = None
    delta_y: float | None = None
    key: str | None = None
    text: str | None = None


class BrowserInputParams(ProfileParams):
    epoch: int
    target_id: str
    viewer_id: str
    events: list[BrowserInputEvent]
    check_focus: bool | None = None


class BrowserInputResult(Result):
    sent: int
    navigated: bool = False
    blocked_by_dialog: bool = False
    focused_field: BrowserFieldKind | None = None
    focus_read: bool = False


method("browser.input", params=BrowserInputParams, result=BrowserInputResult,
       doc="Send lease-gated mouse, wheel, keyboard, or text events to a browser tab over CDP.")


class BrowserActionParams(ProfileParams):
    epoch: int
    target_id: str
    viewer_id: str
    action: BrowserActionKind
    width: int | None = None
    height: int | None = None


class BrowserActionResult(Result):
    ok: bool = True
    width: int | None = None
    height: int | None = None
    field: BrowserFieldKind | None = None


method("browser.action", params=BrowserActionParams, result=BrowserActionResult,
       doc="Run a lease-gated tab action (resize, clear_resize, reload, focused_field).")


# ── events ────────────────────────────────────────────────────────────────────────────────────


class BrowserLeasePayload(Payload):
    profile_key: str
    lease: BrowserLease


event("browser.lease", BrowserLeasePayload,
      doc="The browser screen control lease changed hands; connected clients refresh.")
