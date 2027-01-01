"""Persistent CDP supervisor for browser dialog + frame detection.

One ``CDPSupervisor`` per Hermes ``task_id`` with a reachable CDP endpoint: one
persistent WebSocket, ``Page`` / ``Runtime`` / ``Target`` events on every attached
session (top page + auto-attached OOPIF / worker targets), pending dialogs + frame
tree exposed via a thread-safe snapshot. Not in the tool schema — output reaches the
agent via ``browser_dialog``. Dialog capture and frame tracking
are mixins (``browser_supervisor_dialogs`` / ``browser_supervisor_frames``).
Design spec: ``apps/docs/content/en/developer-guide/browser-supervisor.md``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple, TYPE_CHECKING
from urllib.parse import urlsplit

from browser.supervisor_dialogs import (
    DEFAULT_DIALOG_POLICY, DEFAULT_DIALOG_TIMEOUT_S, RECENT_DIALOGS_MAX, _VALID_POLICIES, DialogRecord,
    DialogSupervisionMixin, PendingDialog,
)
from browser.supervisor_frames import FrameInfo, FrameTrackingMixin
from hermes_constants import hermes_home_key

# ``websockets`` costs ~22 ms at import and is only needed once a supervisor connects.
if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

    from browser.supervisor_capture import CapturedCDP

logger = logging.getLogger(__name__)

# Browserbase can transiently drop a CDP socket while a short-lived client
# reconnects.  A locally owned browser endpoint, however, is gone for good
# once its process exits; leave enough room for the former without leaking a
# supervisor thread and warnings forever for the latter.
MAX_POST_ATTACH_RECONNECT_FAILURES = 5


def _redact_cdp_error_text(exc: object) -> str:
    """Redact CDP endpoint credentials from an exception's (or URL's) string form.
    ``websockets`` bakes the raw URL (``?token=`` / ``user:pass@``) into its exception
    messages, so every egress point turning one into log/re-raise text MUST route through
    here; falls back to a fixed sentinel if redaction itself raises (err toward masking)."""
    try:
        from agent.redaction.cdp_path import redact_cdp_url

        return redact_cdp_url(str(exc))
    except Exception:
        return "<error redacted>"


class _LoopUnavailable(RuntimeError):
    """The supervisor loop refused new work (closed / shutting down)."""


def _schedule(coro, loop, *, timeout: float):
    """Run ``coro`` on the supervisor loop from a sync caller and wait for its result."""
    from agent.async_utils import safe_schedule_threadsafe

    fut = safe_schedule_threadsafe(coro, loop)
    if fut is None:
        raise _LoopUnavailable("Browser supervisor loop unavailable")
    return fut.result(timeout=timeout)


def _frame_in_tree(tree: dict[str, Any], frame_id: str) -> Optional[dict[str, Any]]:
    """The raw ``Page.getFrameTree`` node for ``frame_id`` at any depth, or None."""
    frame = tree.get("frame") or {}
    if frame.get("id") == frame_id:
        return frame
    for child in tree.get("childFrames") or []:
        if (found := _frame_in_tree(child, frame_id)) is not None:
            return found
    return None


def _touch_activity(task_id: str) -> None:
    """Refresh the idle reaper's clock while a browser TOOL holds ``task_id``'s supervisor. A standalone
    ``browser.cdp_url`` supervisor has no session record, so this is the only activity mark keeping the
    reaper from stopping it mid-turn. Never call it from a background sweep: those read the registry
    every 30 s and would reset the clock of a session nobody uses."""
    try:
        # health: allow PLC0415 -- browser.session_lifecycle imports this module; the mark is call-time only
        from browser import session_lifecycle
        session_lifecycle.update_session_activity(task_id)
    except Exception:  # health: allow BLE001 -- an activity mark must never break a browser call
        logger.debug("CDP supervisor: activity mark for %s failed", task_id)


def _origin_of(url: str) -> str:
    """``scheme://host:port`` of ``url`` ("" when it carries no host)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else ""


def _fail(error: str, *, code: str = "") -> dict[str, Any]:
    return {"ok": False, "error": error, **({"code": code} if code else {})}


_SESSION_CHANGED = "the page session changed since it was validated"


def _err(exc: BaseException) -> dict[str, Any]:
    return _fail(f"{type(exc).__name__}: {exc}")


@dataclass(frozen=True)
class SupervisorSnapshot:
    """Read-only snapshot of supervisor state for tool handlers."""

    pending_dialogs: tuple[PendingDialog, ...]
    recent_dialogs: tuple[DialogRecord, ...]
    frame_tree: dict[str, Any]
    active: bool  # False if supervisor is detached/stopped
    cdp_url: str
    task_id: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize for inclusion in tool output."""
        out: dict[str, Any] = {"pending_dialogs": [d.to_dict() for d in self.pending_dialogs], "frame_tree": self.frame_tree}
        if self.recent_dialogs:
            out["recent_dialogs"] = [d.to_dict() for d in self.recent_dialogs]
        return out


class CDPSupervisor(DialogSupervisionMixin, FrameTrackingMixin):
    """One supervisor per (task_id, cdp_url) pair. ``start()`` spawns a daemon thread
    running its own asyncio loop, connects, attaches to the first page target, enables
    domains and auto-attach. ``snapshot()`` / ``respond_to_dialog()`` / ``evaluate_runtime()``
    are sync, thread-safe bridges onto that loop; all CDP I/O lives on the loop."""

    def __init__(self, task_id: str, cdp_url: str, *, dialog_policy: str = DEFAULT_DIALOG_POLICY,
                 dialog_timeout_s: float = DEFAULT_DIALOG_TIMEOUT_S) -> None:
        if dialog_policy not in _VALID_POLICIES:
            raise ValueError(f"Invalid dialog_policy {dialog_policy!r}; must be one of {sorted(_VALID_POLICIES)}")
        self.task_id = task_id
        self.cdp_url = cdp_url
        self.dialog_policy = dialog_policy
        self.dialog_timeout_s = float(dialog_timeout_s)

        # State protected by ``_state_lock`` for cross-thread reads.
        self._state_lock = threading.Lock()
        self._pending_dialogs: dict[str, PendingDialog] = {}
        self._recent_dialogs: list[DialogRecord] = []
        self._frames: dict[str, FrameInfo] = {}
        self._active = False
        # Supervisor loop machinery — populated in start().
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready_event = threading.Event()
        self._start_error: Optional[BaseException] = None
        self._stop_requested = False
        # CDP call tracking (runs on supervisor loop only).
        self._next_call_id = 1
        self._pending_calls: dict[int, asyncio.Future] = {}
        self._ws: Optional[ClientConnection] = None
        self._page_session_id: Optional[str] = None
        # Page session id → the page target it was attached on: an event names the session it came
        # from, so a frame (and its children) is attributed to its own page, never to the initial tab.
        self._page_sessions: dict[str, str] = {}
        # Targets an owner probe is temporarily attached to: their attach/detach events must not
        # rewrite the frames we already track (``attach_frame``'s nested-OOPIF walk).
        self._probing_targets: dict[str, int] = {}  # ref-counted: concurrent probes share one target
        # Per page session: how many top-level documents it has committed (``Page.frameNavigated``).
        # ``evaluate_runtime`` reports the count its script was sent under; ``insert_text`` refuses
        # once it moved, so a keystroke checked on one document never lands in the next one.
        self._documents: dict[str, int] = {}
        # The tab the task's browser_exec daemon last drove (``set_driven_target``); ``focus_page`` prefers it.
        self._driven_target_id: Optional[str] = None
        # The same tab as recorded by browser_exec only: a targeted ``browser_cdp`` may widen
        # ``_driven_target_id`` to an unrelated page it inspected, but ``focus_page`` keeps returning to
        # the tab browser_exec drives whenever it is one of the candidate pages.
        self._exec_target_id: Optional[str] = None
        # True once browser_exec (or a targeted ``browser_cdp``) recorded the tab this task drives; an
        # on-demand attach for a dialog/frame probe alone must not count as a page of this task's own.
        self._has_driven_page = False
        # Dialog auto-dismiss watchdog handles (per dialog id) + id generator.
        self._dialog_watchdogs: dict[str, asyncio.TimerHandle] = {}
        self._dialog_seq = 0

    # ── Public sync API ──────────────────────────────────────────────────────

    def start(self, timeout: float = 15.0) -> None:
        """Launch the background loop and block until attachment completes; raises what attach failed with (redacted)."""
        if self._thread and self._thread.is_alive():
            return
        self._ready_event.clear()
        self._start_error, self._stop_requested = None, False
        self._thread = threading.Thread(target=self._thread_main, name=f"cdp-supervisor-{self.task_id}", daemon=True)
        self._thread.start()
        if not self._ready_event.wait(timeout=timeout):
            self.stop()
            raise TimeoutError(f"CDP supervisor did not attach within {timeout}s "
                               f"(cdp_url={_redact_cdp_error_text(self.cdp_url)[:80]}...)")
        if (err := self._start_error) is not None:
            self.stop()
            # ``err`` is a raw ``websockets`` exception embedding the full cdp_url (token /
            # userinfo): re-raise redacted, ``from None`` so the traceback chain leaks nothing.
            raise RuntimeError(f"CDP supervisor failed to start: {_redact_cdp_error_text(err)}") from None

    def stop(self, timeout: float = 5.0) -> None:
        """Cancel the supervisor task and join the thread."""
        self._stop_requested = True
        loop = self._loop
        if loop is not None and loop.is_running():
            # Close the WebSocket from inside the loop so ``async for raw in self._ws``
            # returns cleanly, ``_run`` hits its ``finally``, THEN the thread exits.
            with contextlib.suppress(Exception):  # loop already shutting down / close timed out
                _schedule(self._close_ws(), loop, timeout=2.0)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._set_active(False)

    def _set_active(self, value: bool) -> None:
        with self._state_lock:
            self._active = value

    def snapshot(self) -> SupervisorSnapshot:
        """Return an immutable snapshot of current state."""
        with self._state_lock:
            return SupervisorSnapshot(
                pending_dialogs=tuple(self._pending_dialogs.values()),
                recent_dialogs=tuple(self._recent_dialogs[-RECENT_DIALOGS_MAX:]),
                frame_tree=self._build_frame_tree_locked(),
                active=self._active, cdp_url=self.cdp_url, task_id=self.task_id,
            )

    def respond_to_dialog(self, action: str, *, prompt_text: Optional[str] = None,
                          dialog_id: Optional[str] = None, timeout: float = 10.0) -> dict[str, Any]:
        """Accept/dismiss a pending dialog (sync bridge onto the supervisor loop). Returns
        ``{"ok": True, "dialog"}`` or ``{"ok": False, "error"}`` for recoverable errors."""
        if action not in {"accept", "dismiss"}:
            return _fail(f"action must be 'accept' or 'dismiss', got {action!r}")
        with self._state_lock:
            if not self._active:
                return _fail("supervisor is not active")
            pending = list(self._pending_dialogs.values())
            if not pending:
                return _fail("no dialog is currently open")
            if dialog_id:
                dialog = self._pending_dialogs.get(dialog_id)
                if dialog is None:
                    return _fail(f"dialog_id {dialog_id!r} not found (known: {sorted(self._pending_dialogs)})")
            elif len(pending) > 1:
                return _fail(f"{len(pending)} pending dialogs; specify dialog_id. Candidates: {[d.id for d in pending]}")
            else:
                dialog = pending[0]
        loop = self._loop
        if loop is None:
            return _fail("supervisor loop is not running")
        try:
            coro = self._handle_dialog_cdp(dialog, accept=(action == "accept"), prompt_text=prompt_text or "")
            _schedule(coro, loop, timeout=timeout)
        except _LoopUnavailable as e:
            return _fail(str(e))
        except Exception as e:
            return _err(e)
        return {"ok": True, "dialog": dialog.to_dict()}

    def evaluate_runtime(self, expression: str, *, return_by_value: bool = True,
                         await_promise: bool = True, timeout: float = 10.0,
                         session_id: Optional[str] = None) -> dict[str, Any]:
        """Evaluate ``expression`` in the page's Runtime context over the live WS.
        Returns ``{"ok": True, "result", "result_type", "document"}`` or ``{"ok": False, "error"}``;
        ``document`` names the top-level document the script was sent to (see ``insert_text``).
        ``return_by_value=True`` JSON-serializes the result (DevTools-console
        semantics); non-serializable objects come back as a description string.

        ``session_id`` pins the call to a page session the caller validated
        (``current_page_session``), as ``insert_text`` does: it is refused once the supervisor
        has moved to another session. None = the session the supervisor is on now."""
        loop = self._loop
        if loop is None or not loop.is_running():
            return _fail("supervisor loop is not running")
        with self._state_lock:
            active, current = self._active, self._page_session_id
        if not active:
            return _fail("supervisor is not active")
        if not current:
            return _fail("supervisor has no attached page session")
        if session_id is not None and session_id != current:
            return _fail(_SESSION_CHANGED, code="session_changed")
        session_id = current

        async def _eval(params: dict[str, Any]) -> tuple[dict[str, Any], int]:
            # The document count is read on the loop BEFORE the script is sent: a navigation whose
            # event lands later (before or after the script ran) moves the count past it.
            document = self._document_of(session_id)
            return await self._cdp("Runtime.evaluate", params, session_id=session_id, timeout=timeout), document

        def _run_eval(by_value: bool) -> tuple[dict[str, Any], int]:
            # userGesture: clipboard / fullscreen APIs need user activation.
            params = {"expression": expression, "returnByValue": by_value,
                      "awaitPromise": await_promise, "userGesture": True}
            return _schedule(_eval(params), loop, timeout=timeout + 1)

        try:
            response, document = _run_eval(return_by_value)
        except Exception as exc:
            # Deep-serializing live DOM nodes / NodeLists / Window can blow past
            # CDP's recursion guard (``Object reference chain is too long``).
            # Retry once with returnByValue=False so Chrome returns the description.
            if not (return_by_value and "reference chain is too long" in str(exc).lower()):
                return _err(exc)
            try:
                response, document = _run_eval(False)
            except Exception as exc2:
                return _err(exc2)

        # Response: {"result": {"result": {"type", "value", ...}, "exceptionDetails"?}}
        result_payload = response.get("result", {}) if isinstance(response, dict) else {}
        exception_details = result_payload.get("exceptionDetails")
        if exception_details:
            exc_text = exception_details.get("text") or "JavaScript exception"
            description = (exception_details.get("exception") or {}).get("description")
            return _fail(f"{exc_text}: {description}" if description else exc_text)

        result_obj = result_payload.get("result", {})
        result_type = result_obj.get("type", "undefined")
        if "value" in result_obj:
            value = result_obj["value"]
        elif result_type == "undefined":
            value = None
        else:
            # Non-serializable (functions, DOM nodes…) — give the model the browser's description.
            value = result_obj.get("description") or result_obj.get("unserializableValue")
        return {"ok": True, "result": value, "result_type": result_type, "document": document}

    def _document_of(self, session_id: Optional[str]) -> int:
        with self._state_lock:
            return self._documents.get(session_id or "", 0)

    def current_page_session(self) -> Optional[str]:
        """The CDP session id of the page the supervisor is attached to now (None: none attached).

        A caller that validates a page (``insert_text``'s focus check) pins this id and passes it
        back, so a later ``focus_page`` or reconnect cannot silently move the keystrokes elsewhere.
        """
        with self._state_lock:
            return self._page_session_id if self._active else None

    def insert_text(self, text: str, *, session_id: str, document: int, timeout: float = 5.0) -> dict[str, Any]:
        """Type ``text`` into the element that holds focus in page session ``session_id``, as TRUSTED
        browser input.

        ``Input.insertText`` is the CDP-level equivalent of a user keystroke: the page sees the
        same ``input`` events a human would trigger, so framework-controlled inputs (React/Vue/MUI)
        accept the value instead of reverting it — and a page cannot tell the value apart from
        a human typing it.

        TRUSTED INPUT IS ADDRESSED TO WHATEVER HOLDS FOCUS. This method does not know which
        element that is and does not check: the caller MUST assert focus first (see
        ``agent.vault_login_classifier.build_focus_js``) and abort if the focus is not the
        intended field. Typing a secret into the wrong focused element leaks it.

        ``session_id`` is the page session the caller validated (``current_page_session``). The
        frame is sent on that session only, and refused when the supervisor has since moved to
        another page session: the focus check no longer describes the page that would get the text.
        ``document`` is what the focus check's ``evaluate_runtime`` reported: once that session has
        committed another top-level document (a redirect, a submit) the text is refused too. Both are
        checked on the supervisor loop immediately before the frame is sent. What remains is the
        browser's side of the socket: a navigation that commits after the frame left, or whose event is
        still in flight, is not seen here; the caller's read-back (origin-guarded) reports it after.

        Returns ``{"ok": True}`` or ``{"ok": False, "error": <str>, "code"?}`` (``session_changed`` /
        ``document_changed`` when the page moved). Never raises.
        """
        loop = self._loop
        if loop is None or not loop.is_running():
            return _fail("supervisor loop is not running")
        with self._state_lock:
            active, current = self._active, self._page_session_id
        if not active:
            return _fail("supervisor is not active")
        if not session_id or session_id != current:
            return _fail(_SESSION_CHANGED, code="session_changed")

        async def _type() -> Optional[dict[str, Any]]:
            with self._state_lock:
                moved = self._page_session_id != session_id or self._documents.get(session_id, 0) != document
            if moved:
                return None
            return await self._cdp("Input.insertText", {"text": text}, session_id=session_id, timeout=timeout)

        try:
            response = _schedule(_type(), loop, timeout=timeout + 1)
            if response is None:
                return _fail("the page navigated or moved since it was checked", code="document_changed")
        except Exception as exc:  # health: allow BLE001 -- trusted typing must report failure, never raise into a fill
            return _err(exc)
        if isinstance(response, dict) and response.get("error"):
            return _fail(f"Input.insertText failed: {response['error']}")
        return {"ok": True}

    @property
    def has_driven_page(self) -> bool:
        """Whether this task recorded the tab it drives (``set_driven_target``): a supervisor attached on
        demand only for a dialog/frame probe never did, so it must not count as the task's own page."""
        with self._state_lock:
            return self._has_driven_page

    def set_driven_target(self, target_id: Optional[str], *, by_exec: bool = True) -> None:
        """Record the CDP target the task's browser_exec session drives (None: unknown), mark the task as
        owning a driven page, and mark it active: this is browser_exec COMPLETING, so its idle clock
        restarts here, not at launch. A targeted ``browser_cdp`` call records what it inspected with
        ``by_exec=False``: that page is still the task's, but it must never displace the tab browser_exec
        keeps returning to."""
        with self._state_lock:
            if by_exec:
                self._driven_target_id = target_id
                self._exec_target_id = target_id
            else:
                self._driven_target_id = target_id
            self._has_driven_page = True
        _touch_activity(self.task_id)

    def focus_page(self, origin: str | tuple[str, ...], *, accept: Optional[str] = None,
                   timeout: float = 10.0) -> dict[str, Any]:
        """Re-attach the supervisor's page session to an open page target on ``origin``
        (``scheme://host[:port]``, or a tuple of them for an item saved for several sites). The
        initial attach picks the FIRST page target, but tools that open their own tabs (browser_exec)
        put the login form somewhere else. With ``accept`` (a JS expression) the first matching tab
        where it evaluates truthy wins, so a login and a checkout tab on one site resolve to the right
        one. When the tab browser_exec drives (``set_driven_target``) is on one of the origins it is the
        only candidate, probe or not: on a shared CDP browser another matching tab can be another
        session's or a stale one, and that holds across all the origins at once (a tab on the first
        saved site never outranks the driven tab on the second). Returns
        ``{"ok": True, "url", "session_id"}`` (the session it attached, for the caller to pin) or
        ``{"ok": False, "error"}``; on failure the previous session stays."""
        wanted = (origin,) if isinstance(origin, str) else tuple(origin)
        loop = self._loop
        if loop is None or not loop.is_running():
            return _fail("supervisor loop is not running")

        async def _attach(target_id: str) -> str:
            attach = await self._cdp("Target.attachToTarget", {"targetId": target_id, "flatten": True}, timeout=timeout)
            sid = attach["result"]["sessionId"]
            # Record the page BEFORE enabling domains: setAutoAttach then reports the tab's
            # pre-existing OOPIFs on this session, and their events must find their page.
            self._page_sessions[sid] = target_id
            try:
                await self._enable_page_domains(sid, timeout=timeout)
                await self._install_dialog_bridge(sid)
            except BaseException:
                self._page_sessions.pop(sid, None)
                raise
            return sid

        async def _focus() -> dict[str, Any]:
            from agent.vault_store import normalize_origin
            targets = (await self._cdp("Target.getTargets", timeout=timeout)).get("result", {}).get("targetInfos", [])
            candidates = []
            for t in targets:
                url = str(t.get("url") or "")
                try:
                    # origin="" = any http(s) page (used to FIND the login tab before its origin is known)
                    if t.get("type") == "page" and url.startswith(("http://", "https://")) \
                            and ("" in wanted or normalize_origin(url) in wanted):
                        candidates.append((t["targetId"], url))
                except Exception:
                    continue
            with self._state_lock:
                driven = self._driven_target_id
                # browser_cdp inspecting an unrelated page widened ``driven``; the tab browser_exec
                # drives still wins whenever it is one of the candidate pages.
                if any(tid == self._exec_target_id for tid, _ in candidates):
                    driven = self._exec_target_id
            probe = accept
            if own := [c for c in candidates if c[0] == driven]:
                # Focus our own tab even before its form renders (the fill then finds no field) rather
                # than let the probe fall through to another session's tab on the same origin.
                candidates, probe = own, None
            for target_id, url in candidates:
                sid = await _attach(target_id)
                if probe:
                    probed = await self._cdp("Runtime.evaluate", {"expression": probe, "returnByValue": True},
                                             session_id=sid, timeout=timeout)
                    if not probed.get("result", {}).get("result", {}).get("value"):
                        self._page_sessions.pop(sid, None)
                        await self._cdp("Target.detachFromTarget", {"sessionId": sid}, timeout=timeout)
                        continue
                with self._state_lock:
                    self._page_session_id = sid
                return {"ok": True, "url": url, "session_id": sid}
            return _fail(f"no open page on {', '.join(o for o in wanted if o) or 'any site'}" + (" with the expected form" if accept and candidates else ""))

        try:
            return _schedule(_focus(), loop, timeout=timeout + 1)
        except Exception as exc:
            return _err(exc)

    def _reset_page_session(self) -> None:
        """Forget the per-connection page session and invalidate every cached frame's session id: the
        socket they were attached on is gone. Frame metadata (parent, origin, url, name) stays, so
        ``frame_tree.children`` survives the reconnect and routing re-attaches on demand."""
        self._page_session_id = None
        self._page_sessions.clear()
        self._probing_targets.clear()
        with self._state_lock:
            for fid, info in self._frames.items():
                self._frames[fid] = replace(info, cdp_session_id=None)

    def _hold_probe(self, target_id: str) -> None:
        """Ref-count a probe attach: concurrent probes on one target must never clear each other's
        guard early (``_on_target_attached`` skips targets held here)."""
        self._probing_targets[target_id] = self._probing_targets.get(target_id, 0) + 1

    def _release_probe(self, target_id: str) -> None:
        if (count := self._probing_targets.get(target_id, 0) - 1) > 0:
            self._probing_targets[target_id] = count
        else:
            self._probing_targets.pop(target_id, None)

    def attach_frame(self, frame_id: str, *, timeout: float = 10.0) -> Optional[dict[str, Any]]:
        """Discover and attach the target holding ``frame_id`` when it is not one the supervisor tracks:
        the initial attach picks the FIRST page target, so a frame in a second tab is unknown (#179925).
        An OOPIF's frame id IS its iframe target id, so that target is attached directly and its child
        session recorded for ``browser_cdp(frame_id=...)`` routing; an other-frame is located in a page's
        frame tree (no dedicated session) and returned without one. None when no open target holds it."""
        loop = self._loop
        if loop is None or not loop.is_running():
            return None

        async def _lookup() -> Optional[dict[str, Any]]:
            targets = (await self._cdp("Target.getTargets", timeout=timeout)).get("result", {}).get("targetInfos", [])

            page_targets = [t for t in targets if t.get("type") == "page"]
            page_ids = {t["targetId"] for t in page_targets}
            iframe_ids = {t["targetId"] for t in targets if t.get("type") == "iframe"}

            async def _parent_of(session_id: str) -> Optional[str]:
                """``frameTree.frame.parentId`` on an attached session; None when that probe fails."""
                try:
                    tree = (await self._cdp("Page.getFrameTree", session_id=session_id, timeout=timeout)).get(
                        "result", {}).get("frameTree") or {}
                except Exception:  # health: allow BLE001 -- a probe must never discard the attached OOPIF
                    return None
                return str((tree.get("frame") or {}).get("parentId") or "") or None

            async def _parent_of_iframe(target_id: str) -> Optional[str]:
                """Walk up through a nested OOPIF: reuse the session we already hold (or the parent we
                already know); only an untracked one is attached to read its own parentId and released.
                A probe's attach/detach events must never rewrite the frame we track (see
                ``_probing_targets``)."""
                with self._state_lock:
                    tracked = self._frames.get(target_id)
                if tracked is not None and tracked.cdp_session_id:
                    if parent := await _parent_of(tracked.cdp_session_id):
                        return parent
                if tracked is not None and tracked.parent_frame_id:
                    return tracked.parent_frame_id
                probe = None
                try:
                    self._hold_probe(target_id)
                    attach = await self._cdp("Target.attachToTarget", {"targetId": target_id, "flatten": True},
                                             timeout=timeout)
                    probe = attach["result"]["sessionId"]
                    return await _parent_of(probe)
                except Exception:  # health: allow BLE001 -- a probe must never discard the attached OOPIF
                    return None
                finally:
                    if probe:
                        try:
                            await self._cdp("Target.detachFromTarget", {"sessionId": probe}, timeout=timeout)
                        except Exception:  # health: allow BLE001 -- releasing a probe is best effort
                            logger.debug("CDP supervisor %s: probe detach failed", self.task_id)
                    self._release_probe(target_id)

            async def _probe_page_for(parent_frame_id: str) -> Optional[str]:
                """The page target holding a non-OOPIF frame id (probe only: every attach is released)."""
                for page in page_targets:
                    probe = None
                    try:
                        attach = await self._cdp("Target.attachToTarget", {"targetId": page["targetId"], "flatten": True},
                                                 timeout=timeout)
                        probe = attach["result"]["sessionId"]
                        tree = (await self._cdp("Page.getFrameTree", session_id=probe, timeout=timeout)).get(
                            "result", {}).get("frameTree") or {}
                        if _frame_in_tree(tree, parent_frame_id) is not None:
                            return page["targetId"]
                    except Exception:  # health: allow BLE001 -- a closing unrelated tab must not fail the lookup
                        continue
                    finally:
                        if probe:
                            try:
                                await self._cdp("Target.detachFromTarget", {"sessionId": probe}, timeout=timeout)
                            except Exception:  # health: allow BLE001 -- releasing a probe is best effort
                                logger.debug("CDP supervisor %s: probe detach failed", self.task_id)
                return None

            async def _owner_of(session_id: str) -> Optional[str]:
                """The page target owning the OOPIF attached as ``session_id``. Chromium's page frame trees
                skip OOPIF children, so the OOPIF's OWN tree gives the parent: a page's main frame id IS its
                target id (returned with no extra attach), a nested OOPIF is walked up, and a same-origin
                child frame is located by probing page frame trees."""
                parent = await _parent_of(session_id)
                seen: set[str] = set()
                while parent and parent not in seen:
                    seen.add(parent)
                    if parent in page_ids:
                        return parent
                    if parent in iframe_ids:
                        parent = await _parent_of_iframe(parent)
                        continue
                    return await _probe_page_for(parent)
                return None

            if (iframe := next((t for t in targets if t.get("targetId") == frame_id and t.get("type") == "iframe"),
                               None)) is not None:
                with self._state_lock:
                    old = self._frames.get(frame_id)
                # Chrome emits Target.attachedToTarget for this target BEFORE the call's reply: hold
                # the probe guard so that event cannot record a stub frame while _owner_of yields.
                self._hold_probe(frame_id)
                try:
                    attach = await self._cdp("Target.attachToTarget", {"targetId": frame_id, "flatten": True},
                                             timeout=timeout)
                finally:
                    self._release_probe(frame_id)
                sid = attach["result"]["sessionId"]
                with self._state_lock:
                    fresh = self._frames.get(frame_id)  # an already-tracked version, when one exists
                # The iframe may have navigated while detached: prefer the target's current URL.
                frame_url = str(iframe.get("url") or "") or getattr(fresh, "url", "") or getattr(old, "url", "")
                known_origin = getattr(old, "origin", "")
                moved_origin = _origin_of(frame_url)
                frame = FrameInfo(
                    frame_id=frame_id,
                    url=frame_url,
                    # keep the tracked origin unless that URL moved the frame to another site
                    origin=(moved_origin if moved_origin and moved_origin != known_origin else known_origin)
                    or getattr(fresh, "origin", ""),
                    parent_frame_id=getattr(old, "parent_frame_id", None) or getattr(fresh, "parent_frame_id", None),
                    is_oopif=True, cdp_session_id=sid,
                    name=getattr(old, "name", "") or str(iframe.get("title") or ""),
                    page_target_id=await _owner_of(sid) or getattr(old, "page_target_id", None),
                )
                self._set_frame(frame)
                # Page domains enable nested auto-attach: a nested OOPIF attached on this session must
                # inherit this frame's owner, so the frame is recorded before the attach is enabled.
                await self._enable_page_domains(sid, timeout=timeout)
                await self._install_dialog_bridge(sid)
                return frame.to_dict()
            for target in page_targets:
                probe = None
                try:
                    attach = await self._cdp("Target.attachToTarget", {"targetId": target["targetId"], "flatten": True},
                                             timeout=timeout)
                    probe = attach["result"]["sessionId"]
                    tree = (await self._cdp("Page.getFrameTree", session_id=probe, timeout=timeout)).get(
                        "result", {}).get("frameTree") or {}
                    frame = _frame_in_tree(tree, frame_id)
                except Exception:  # health: allow BLE001 -- a closing unrelated tab must not fail the lookup
                    continue
                finally:  # a probe only: the page the supervisor drives stays the one it already had
                    if probe:
                        try:
                            await self._cdp("Target.detachFromTarget", {"sessionId": probe}, timeout=timeout)
                        except Exception:  # health: allow BLE001 -- releasing a probe is best effort
                            logger.debug("CDP supervisor %s: probe detach failed", self.task_id)
                if frame is None:
                    continue
                return {"frame_id": frame_id, "url": str(frame.get("url") or ""),
                        "origin": str(frame.get("securityOrigin") or frame.get("origin") or ""), "is_oopif": False,
                        "page_target_id": target["targetId"]}
            return None

        try:
            return _schedule(_lookup(), loop, timeout=timeout + 1)
        except Exception as exc:  # health: allow BLE001 -- discovery is best effort; the caller refuses
            logger.debug("CDP supervisor %s: frame lookup for %s failed: %s", self.task_id, frame_id,
                         _redact_cdp_error_text(exc))
            return None

    # ── Supervisor loop internals ────────────────────────────────────────────

    def _thread_main(self) -> None:
        """Entry point for the supervisor's dedicated thread."""
        loop = asyncio.new_event_loop()
        self._loop = loop
        try:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self._run())
        except BaseException as e:
            if not self._fail_start(e):
                logger.warning("CDP supervisor %s crashed: %s", self.task_id, e)
        finally:
            # Cancel + flush remaining tasks before closing the loop to avoid
            # "Task was destroyed but it is pending" warnings.
            with contextlib.suppress(Exception):
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for t in pending:
                    t.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            with contextlib.suppress(Exception):
                loop.close()
            self._set_active(False)

    def _fail_start(self, e: BaseException) -> bool:
        """Propagate ``e`` to ``start()`` if we never got ready; True if it was consumed."""
        if self._ready_event.is_set():
            return False
        self._start_error = e
        self._ready_event.set()
        return True

    async def _close_ws(self) -> None:
        """Detach and close the current WebSocket, swallowing close errors."""
        ws, self._ws = self._ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

    def _reconnect_budget_spent(self, failures: int, e: BaseException) -> bool:
        """True once ``failures`` consecutive post-attach reconnects failed: log ONE final line
        and drop this supervisor from the registry so a dead endpoint (its Chrome exited with
        the task) leaves neither a retrying thread nor a stale registry entry behind. A later
        browser call for the task starts a fresh supervisor via ``get_or_start``."""
        if failures < MAX_POST_ATTACH_RECONNECT_FAILURES:
            return False
        logger.warning("CDP supervisor %s: stopped after %s failed reconnect attempts: %s",
                       self.task_id, failures, _redact_cdp_error_text(e))
        if SUPERVISOR_REGISTRY.get(self.task_id) is self:
            SUPERVISOR_REGISTRY._pop(self.task_id)
        return True

    async def _run(self) -> None:
        """Top-level reconnecting supervisor coroutine. Browserbase tears down the CDP
        socket whenever a short-lived client (a per-call browser_cdp or harness CDP connection)
        disconnects, so on drop we reset per-session ids, re-attach, and keep going.
        A failure before the first successful attach is fatal for ``start()``."""
        reconnect_failures, last_success_at, backoff = 0, 0.0, 0.5
        import websockets  # deferred: only supervisors that connect pay the import
        from agent.proxy_bypass import loopback_connect_kwargs
        connect_kwargs = {"max_size": 50 * 1024 * 1024, **loopback_connect_kwargs(self.cdp_url)}
        while not self._stop_requested:
            try:
                self._ws = await asyncio.wait_for(websockets.connect(self.cdp_url, **connect_kwargs), timeout=10.0)
            except Exception as e:
                if self._fail_start(e):
                    return
                reconnect_failures += 1
                if self._reconnect_budget_spent(reconnect_failures, e):
                    return
                logger.warning("CDP supervisor %s: connect failed (attempt %s/%s): %s",
                               self.task_id, reconnect_failures, MAX_POST_ATTACH_RECONNECT_FAILURES,
                               _redact_cdp_error_text(e))
                await asyncio.sleep(min(backoff, 10.0))
                backoff = min(backoff * 2, 10.0)
                continue

            reader_task = asyncio.create_task(self._read_loop(), name="cdp-reader")
            try:
                # Reset the per-connection state. ``_pending_dialogs`` are deliberately kept — they
                # reconcile as fresh events arrive (worst case a stale dialog entry is rejected with
                # "no dialog is showing", logged only). Cached frames keep their metadata but lose the
                # dead socket's session id, so their routing re-attaches on demand.
                self._reset_page_session()
                await self._attach_initial_page()
                self._set_active(True)
                last_success_at = time.time()
                reconnect_failures = 0
                backoff = 0.5  # reset after a successful attach
                self._ready_event.set()
                await reader_task
            except BaseException as e:
                if self._fail_start(e):
                    raise
                reconnect_failures += 1
                if self._reconnect_budget_spent(reconnect_failures, e):
                    return
                logger.warning("CDP supervisor %s: session dropped after %.1fs (attempt %s/%s): %s",
                               self.task_id, time.time() - last_success_at, reconnect_failures,
                               MAX_POST_ATTACH_RECONNECT_FAILURES, _redact_cdp_error_text(e))
            finally:
                self._set_active(False)
                if not reader_task.done():
                    reader_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await reader_task
                for handle in self._dialog_watchdogs.values():
                    handle.cancel()
                self._dialog_watchdogs.clear()
                await self._close_ws()
                # Replies to calls still in flight died with the socket: fail them now
                # instead of letting each caller sit out its full timeout.
                for fut in self._pending_calls.values():
                    if not fut.done():
                        fut.set_exception(ConnectionError("CDP connection closed before reply"))
                self._pending_calls.clear()

            if self._stop_requested:
                return
            logger.debug("CDP supervisor %s: reconnecting in %.1fs...", self.task_id, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 10.0)

    async def _attach_initial_page(self) -> None:
        """Find (or create) a page target, attach flattened, enable domains, install dialog bridge."""
        targets = (await self._cdp("Target.getTargets")).get("result", {}).get("targetInfos", [])
        page_target = next((t for t in targets if t.get("type") == "page"), None)
        if page_target is None:
            page_target = (await self._cdp("Target.createTarget", {"url": "about:blank"}))["result"]
        attach = await self._cdp("Target.attachToTarget", {"targetId": page_target["targetId"], "flatten": True})
        self._page_session_id = sid = attach["result"]["sessionId"]
        self._page_sessions[sid] = page_target["targetId"]
        await self._enable_page_domains(sid, timeout=10.0)
        await self._install_dialog_bridge(sid)

    async def _cdp(self, method: str, params: Optional[dict[str, Any]] = None, *,
                   session_id: Optional[str] = None, timeout: Optional[float] = 10.0) -> dict[str, Any]:
        """Send a CDP command and await its response."""
        if self._ws is None:
            raise RuntimeError("supervisor WebSocket is not connected")
        call_id, self._next_call_id = self._next_call_id, self._next_call_id + 1
        payload: dict[str, Any] = {"id": call_id, "method": method}
        payload.update({k: v for k, v in (("params", params), ("sessionId", session_id)) if v})
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending_calls[call_id] = fut
        await self._ws.send(json.dumps(payload))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_calls.pop(call_id, None)

    async def _read_loop(self) -> None:
        """Continuously dispatch incoming CDP frames (responses → futures, events → handlers)."""
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if self._stop_requested:
                    break
                try:
                    msg = json.loads(raw)
                except Exception:
                    logger.debug("CDP supervisor: non-JSON frame dropped")
                    continue
                if "id" in msg:
                    fut = self._pending_calls.pop(msg["id"], None)
                    if fut is None or fut.done():
                        continue
                    if "error" in msg:
                        fut.set_exception(RuntimeError(f"CDP error on id={msg['id']}: {msg['error']}"))
                    else:
                        fut.set_result(msg)
                elif handler := self._EVENT_HANDLERS.get(msg.get("method")):
                    result = handler(self, msg.get("params", {}), msg.get("sessionId"))
                    if result is not None:
                        await result
        except Exception as e:
            logger.debug("CDP read loop exited: %s", e)

    # CDP event → handler(self, params, session_id). Async handlers return an
    # awaitable that ``_read_loop`` awaits; sync handlers return None.
    _EVENT_HANDLERS: dict[str, Callable[..., Any]] = {
        **DialogSupervisionMixin.EVENT_HANDLERS, **FrameTrackingMixin.EVENT_HANDLERS
    }


class _SupervisorRegistry:
    """Process-global (task_id → supervisor) map with idempotent start/stop (``SUPERVISOR_REGISTRY``)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_task: dict[str, CDPSupervisor] = {}
        self._home_by_task: dict[str, str] = {}  # profile home that started it (``stop_home``)
        # Tasks whose socket was closed on idle while KEEPING the tab they drove:
        # task_id → (home, cdp_url, driven_target_id, exec_target_id). Bounded: a stale selection is not
        # worth an unbounded map (a later ``get_or_start`` on the same endpoint restores it, others drop it).
        self._idle_tabs: dict[str, tuple[str, str, Optional[str], Optional[str]]] = {}

    def get(self, task_id: str, *, touch: bool = False) -> Optional[CDPSupervisor]:
        """The running supervisor for ``task_id``, read-only by default: the janitor's sweeps
        (``cleanup_inactive_sessions`` → ``_sweep_shared_browser_tabs`` → ``_supervisor_driven_target``),
        ``defer_browser_cleanup`` and shutdown all read it every 30 s, so refreshing the idle clock here
        would keep an unused session alive forever. Only a browser tool actually using it passes
        ``touch=True``."""
        with self._lock:
            supervisor = self._by_task.get(task_id)
        if supervisor is not None and touch:
            _touch_activity(task_id)
        return supervisor

    def _pop(self, task_id: str) -> Optional[CDPSupervisor]:
        with self._lock:
            self._home_by_task.pop(task_id, None)
            return self._by_task.pop(task_id, None)

    def has_idle_tab(self, task_id: str) -> bool:
        """Fast, no-I/O answer to "did this task keep a tab across an idle close?": the per-turn
        ``defer_browser_cleanup`` may not block. It says nothing about that browser still being alive —
        ``has_live_idle_tab`` is the verified answer a page-choosing call wants."""
        with self._lock:
            saved = self._idle_tabs.get(task_id)
        return saved is not None and saved[0] == hermes_home_key()

    def has_live_idle_tab(self, task_id: str) -> bool:
        """Whether a saved idle selection still names a LIVE page of the CURRENT CDP override: the external
        browser may have closed, the override may have changed or been removed, and the tab itself may be
        gone. None of those can become valid again, so a stale selection is discarded and reported as no
        page. Does I/O: only page-choosing callers (browser_vault's preview default), never the per-turn
        deferral."""
        with self._lock:
            saved = self._idle_tabs.get(task_id)
        if saved is None or saved[0] != hermes_home_key():
            return False
        # health: allow PLC0415 -- the config helper; keeps this low-level module off the session layer
        from browser.session_cdp import get_cdp_override
        if get_cdp_override() != saved[1]:
            return self._drop_idle_tab(task_id, saved)
        # health: allow PLC0415 -- tools.browser_cdp_tool imports this module, so this is call-time only
        from tools.browser_cdp_tool import _cdp_call, _run_async
        try:
            infos = _run_async(_cdp_call(saved[1], "Target.getTargets", {}, None, 1.0)).get("targetInfos") or []
        except TimeoutError:  # incl. asyncio.TimeoutError, and BEFORE OSError: TimeoutError subclasses it
            # A slow browser is not a closed one: dropping the selection would erase the user's tab AND
            # silently send the next fill to the Desktop preview. Keep it; the retry finds the tab.
            logger.debug("idle-tab probe timed out for task=%s", task_id)
            return True
        except Exception as exc:  # health: allow BLE001 -- a closed browser means no page; never raise into a tool call
            logger.debug("idle-tab probe failed for task=%s: %s", task_id, type(exc).__name__)
            return self._drop_idle_tab(task_id, saved)
        pages = {t.get("targetId") for t in infos if t.get("type") == "page"}
        wanted = {tid for tid in saved[2:4] if tid}
        if not pages or (wanted and not wanted & pages):
            return self._drop_idle_tab(task_id, saved)
        return True

    def _drop_idle_tab(self, task_id: str, saved: tuple[str, str, Optional[str], Optional[str]]) -> bool:
        """Forget a selection that can never become valid again, unless it was replaced meanwhile."""
        with self._lock:
            if self._idle_tabs.get(task_id) == saved:
                del self._idle_tabs[task_id]
        return False

    def retire_idle_tab(self, task_id: str) -> bool:
        """Stop ``task_id``'s supervisor on idle WITHOUT losing the tab it drove: its selection is kept in
        ``_idle_tabs`` (``get_or_start`` restores it on the same endpoint) and the socket closes. Returns
        ``False`` when the supervisor drove no page (nothing worth keeping) or is not ours to retire, so
        the janitor falls back to a full session cleanup."""
        with self._lock:
            supervisor = self._by_task.get(task_id)
            if not isinstance(supervisor, CDPSupervisor) or not supervisor.has_driven_page:
                return False
            home = self._home_by_task.pop(task_id, None)
            if not home:
                return False
            self._idle_tabs[task_id] = (home, supervisor.cdp_url,
                                        supervisor._driven_target_id, supervisor._exec_target_id)
            while len(self._idle_tabs) > 128:  # FIFO: drop the oldest selection
                self._idle_tabs.pop(next(iter(self._idle_tabs)), None)
            del self._by_task[task_id]
        supervisor.stop()
        return True

    def capture(self, task_id: str, *, timeout: float = 10.0) -> CapturedCDP:
        """Public CDP seam for trusted in-process plugins: a handle pinned to this task's
        current connection and default page session (``browser.supervisor_capture``)."""
        from browser.supervisor_capture import capture

        return capture(self, task_id, timeout=timeout)

    def get_or_start(self, task_id: str, cdp_url: str, *, dialog_policy: str = DEFAULT_DIALOG_POLICY,
                     dialog_timeout_s: float = DEFAULT_DIALOG_TIMEOUT_S, start_timeout: float = 15.0) -> CDPSupervisor:
        """Idempotently ensure a supervisor runs for ``(task_id, cdp_url)``; one bound to a
        different ``cdp_url`` or unhealthy (dead thread / stopped loop) is stopped and replaced."""
        _touch_activity(task_id)  # a browser tool just attached/used it: keep the reaper off it
        home = hermes_home_key()
        with self._lock:
            existing = self._by_task.get(task_id)
            if existing is not None:
                thread, loop = existing._thread, existing._loop
                healthy = thread is not None and thread.is_alive() and loop is not None and loop.is_running()
                if existing.cdp_url == cdp_url and healthy:
                    return existing
                self._by_task.pop(task_id, None)
        if existing is not None:
            existing.stop()

        supervisor = CDPSupervisor(task_id=task_id, cdp_url=cdp_url,
                                   dialog_policy=dialog_policy, dialog_timeout_s=dialog_timeout_s)
        supervisor.start(timeout=start_timeout)
        with self._lock:
            # Guard against a concurrent get_or_start from another thread.
            already = self._by_task.get(task_id)
            if already is not None and already.cdp_url == cdp_url:
                supervisor.stop()
                return already
            saved = self._idle_tabs.pop(task_id, None)  # its idle selection, if this is the same browser
            if saved is not None and saved[:2] == (home, cdp_url):
                supervisor._driven_target_id, supervisor._exec_target_id = saved[2], saved[3]
                supervisor._has_driven_page = True
            self._by_task[task_id] = supervisor
            self._home_by_task[task_id] = home
        return supervisor

    def stop(self, task_id: str) -> None:
        supervisor = self._pop(task_id)
        with self._lock:
            self._idle_tabs.pop(task_id, None)  # an explicit stop drops the kept selection too
        if supervisor is not None:
            supervisor.stop()

    def stop_home(self, home_key: str) -> None:
        """Stop the supervisors one profile home started (``/browser connect`` on a multiplexed gateway)."""
        with self._lock:
            tasks = [task for task, home in self._home_by_task.items() if home == home_key]
            self._idle_tabs = {task: saved for task, saved in self._idle_tabs.items() if saved[0] != home_key}
        for task_id in tasks:
            self.stop(task_id)

    def stop_all(self) -> None:
        """Stop every supervisor and drop every kept selection. For shutdown / test teardown."""
        with self._lock:
            items = list(self._by_task.values())
            self._by_task.clear()
            self._home_by_task.clear()
            self._idle_tabs.clear()
        for supervisor in items:
            supervisor.stop()


SUPERVISOR_REGISTRY = _SupervisorRegistry()


__all__ = ["SUPERVISOR_REGISTRY", "CDPSupervisor", "SupervisorSnapshot", "_SupervisorRegistry"]
