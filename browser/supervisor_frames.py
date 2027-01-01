"""Frame / OOPIF target tracking half of the CDP supervisor.

Maintains ``CDPSupervisor._frames`` from ``Page.frame*`` and ``Target.*``
events and renders the bounded ``frame_tree`` snapshot payload. ``FrameInfo``
entries for OOPIFs carry the child CDP session id so ``browser_cdp(frame_id=)``
can route calls into the iframe over the supervisor's live socket.
``FrameAttacher`` lives here too: finding the target that holds a frame id needs the
supervisor's loop, ``_cdp`` bridge and this frame bookkeeping, but none of it belongs in
the per-connection supervisor.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from browser.session_cdp import _redact_cdp_error_text, _schedule

if TYPE_CHECKING:
    from browser.supervisor import CDPSupervisor

# Logger-name parity with the origin module (records must look unchanged).
logger = logging.getLogger("browser.supervisor")

# Snapshot caps for frame_tree — keep payloads bounded on ad-heavy pages.
FRAME_TREE_MAX_ENTRIES = 30
FRAME_TREE_MAX_OOPIF_DEPTH = 2

_AUTO_ATTACH_PARAMS = {"autoAttach": True, "waitForDebuggerOnStart": False, "flatten": True}


def _frame_in_tree(tree: dict[str, Any], frame_id: str) -> Optional[dict[str, Any]]:
    """The raw ``Page.getFrameTree`` node for ``frame_id`` at any depth, or None."""
    frame = tree.get("frame") or {}
    if frame.get("id") == frame_id:
        return frame
    for child in tree.get("childFrames") or []:
        if (found := _frame_in_tree(child, frame_id)) is not None:
            return found
    return None


def _origin_of(url: str) -> str:
    """``scheme://host:port`` of ``url`` ("" when it carries no host)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else ""


@dataclass
class FrameInfo:
    """One frame in the page's frame tree. ``is_oopif`` frames have their own CDP
    target (reachable via ``cdp_session_id``); same-origin / srcdoc iframes share
    the parent process (``is_oopif=False``, ``cdp_session_id=None``)."""

    frame_id: str
    url: str
    origin: str
    parent_frame_id: Optional[str]
    is_oopif: bool
    cdp_session_id: Optional[str] = None
    name: str = ""
    page_target_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        d = {"frame_id": self.frame_id, "url": self.url, "origin": self.origin, "is_oopif": self.is_oopif}
        optional = (("session_id", self.cdp_session_id), ("parent_frame_id", self.parent_frame_id), ("name", self.name),
                    ("page_target_id", self.page_target_id))
        d.update({k: v for k, v in optional if v})
        return d


class FrameTrackingMixin:
    """Frame-tree bookkeeping for ``CDPSupervisor`` (event handlers run on its loop)."""

    # State ``CDPSupervisor.__init__`` owns; declared so the handlers type-check on their own.
    _frames: dict[str, FrameInfo]
    _documents: dict[str, int]
    _page_sessions: dict[str, str]
    _probing_targets: dict[str, int]
    _state_lock: Any

    async def _enable_page_domains(self, session_id: Optional[str], *, timeout: float) -> None:
        """Page.enable + Runtime.enable + nested auto-attach on one session."""
        await self._cdp("Page.enable", session_id=session_id, timeout=timeout)
        await self._cdp("Runtime.enable", session_id=session_id, timeout=timeout)
        await self._cdp("Target.setAutoAttach", _AUTO_ATTACH_PARAMS, session_id=session_id, timeout=timeout)

    def _on_frame_attached(self, params: dict[str, Any], session_id: Optional[str]) -> None:
        frame_id = params.get("frameId")
        if not frame_id:
            return
        # cdp_session_id stays None: the event's session is the emitting (parent)
        # process's session, and only a real OOPIF target has a session that can
        # route calls into the frame's own context (_on_target_attached records it).
        with self._state_lock:
            old = self._frames.get(frame_id)
        self._set_frame(FrameInfo(frame_id=frame_id, url="", origin="", parent_frame_id=params.get("parentFrameId"),
                                  is_oopif=False,
                                  page_target_id=self._page_for_session(session_id)
                                  or (old.page_target_id if old else None)))

    def _set_frame(self, frame: FrameInfo) -> None:
        with self._state_lock:
            self._frames[frame.frame_id] = frame

    def _page_for_session(self, session_id: Optional[str]) -> Optional[str]:
        """The page target an event that names ``session_id`` belongs to: the tab that session was
        attached on, else the page recorded for the OOPIF frame holding it (None: unknown)."""
        if not session_id:
            return None
        if page := self._page_sessions.get(session_id):
            return page
        with self._state_lock:
            return next((f.page_target_id for f in self._frames.values()
                         if f.cdp_session_id == session_id and f.page_target_id), None)

    def _on_frame_navigated(self, params: dict[str, Any], session_id: Optional[str]) -> None:
        frame = params.get("frame") or {}
        frame_id = frame.get("id")
        if not frame_id:
            return
        page = self._page_for_session(session_id)  # before the lock: _page_for_session takes it
        with self._state_lock:
            old = self._frames.get(frame_id) or FrameInfo(frame_id, "", "", None, False)
            self._frames[frame_id] = FrameInfo(
                frame_id=frame_id, url=str(frame.get("url") or ""),
                origin=str(frame.get("securityOrigin") or frame.get("origin") or ""),
                parent_frame_id=frame.get("parentId") or old.parent_frame_id, is_oopif=old.is_oopif,
                cdp_session_id=old.cdp_session_id, name=str(frame.get("name") or old.name),
                page_target_id=page or old.page_target_id,
            )
            if session_id and not frame.get("parentId"):
                # A new top-level document on this session: a check made on the previous one no
                # longer describes the page (``CDPSupervisor.insert_text``).
                self._documents[session_id] = self._documents.get(session_id, 0) + 1

    def _on_frame_detached(self, params: dict[str, Any], session_id: Optional[str]) -> None:
        """Drop a frame only when it's truly gone. ``reason="swap"`` = migrating processes
        (e.g. promoted to an OOPIF) — dropping would hide the iframe. Even with ``remove``
        the parent only knows the child left ITS process; a live child session means it's
        still alive, so keep it until Target.detached + a later frameDetached clear it."""
        frame_id = params.get("frameId")
        if not frame_id or str(params.get("reason") or "remove").lower() == "swap":
            return
        with self._state_lock:
            old = self._frames.get(frame_id)
            if not (old and old.is_oopif and old.cdp_session_id):
                self._frames.pop(frame_id, None)

    async def _on_target_attached(self, params: dict[str, Any], session_id: Optional[str] = None) -> None:
        info = params.get("targetInfo") or {}
        sid = params.get("sessionId")
        target_type = info.get("type")
        if not sid or target_type not in {"iframe", "worker"}:
            return
        target_id = str(info.get("targetId") or "")
        if not target_id or target_id in self._probing_targets:
            # A probe attach (owner discovery walking nested OOPIFs) is not a real attachment:
            # recording it would overwrite a tracked frame's live session and origin.
            return
        if target_type == "iframe":
            # Record the frame with its OOPIF session id for attribution and interaction routing;
            # origin is filled by frameNavigated on the child session.
            page = self._page_for_session(session_id)
            with self._state_lock:
                old = self._frames.get(target_id)
                self._frames[target_id] = FrameInfo(
                    frame_id=target_id, url=str(info.get("url") or ""), origin="", is_oopif=True, cdp_session_id=sid,
                    parent_frame_id=old.parent_frame_id if old else None, name=str(info.get("title") or (old.name if old else "")),
                    page_target_id=page or (old.page_target_id if old else None),
                )
        # Enable child domains off-loop: awaiting the replies here would deadlock
        # because only the reader can resolve those Futures.
        asyncio.create_task(self._enable_child_domains(sid))

    async def _enable_child_domains(self, sid: str) -> None:
        """Enable Page+Runtime (+nested setAutoAttach) and the dialog bridge on a child session."""
        try:
            await self._enable_page_domains(sid, timeout=3.0)
        except Exception as e:
            logger.debug("child session %s setup failed: %s", sid[:16], e)
        await self._install_dialog_bridge(sid)

    def _on_target_detached(self, params: dict[str, Any], session_id: Optional[str] = None) -> None:
        """Clear the session binding of frames on a detached child session. Frames are
        deliberately NOT dropped: Browserbase fires transient detaches during page transitions
        while the iframe is still visible; ``Page.frameDetached`` cleans up if it truly goes away."""
        sid = params.get("sessionId")
        if not sid or params.get("targetId") in self._probing_targets:
            return
        with self._state_lock:
            self._page_sessions.pop(sid, None)
            self._frames.update({fid: replace(f, cdp_session_id=None) for fid, f in self._frames.items()
                                 if f.cdp_session_id == sid})

    def _build_frame_tree_locked(self) -> dict[str, Any]:
        """Capped frame_tree payload (must hold state lock). Top frame = one with
        no parent, preferring oopif=False; BFS from it, capped by
        FRAME_TREE_MAX_ENTRIES and FRAME_TREE_MAX_OOPIF_DEPTH for OOPIF branches."""
        frames = self._frames
        tops = [f for f in frames.values() if not f.parent_frame_id]
        top = next((f for f in tops if not f.is_oopif), tops[0] if tops else None)
        if top is None:
            return {"top": None, "children": [], "truncated": False}

        children: list[dict[str, Any]] = []
        truncated = False
        queue: list[tuple[FrameInfo, int]] = [(f, 1) for f in frames.values() if f.parent_frame_id == top.frame_id]
        visited = {top.frame_id}
        while queue and len(children) < FRAME_TREE_MAX_ENTRIES:
            frame, depth = queue.pop(0)
            if frame.frame_id in visited:
                continue
            visited.add(frame.frame_id)
            if frame.is_oopif and depth > FRAME_TREE_MAX_OOPIF_DEPTH:
                truncated = True
                continue
            children.append(frame.to_dict())
            queue.extend((f, depth + 1) for f in frames.values()
                         if f.parent_frame_id == frame.frame_id and f.frame_id not in visited)
        return {"top": top.to_dict(), "children": children, "truncated": truncated or bool(queue)}

    # CDP event → handler(self, params, session_id); merged into CDPSupervisor._EVENT_HANDLERS.
    EVENT_HANDLERS: dict[str, Callable[..., Any]] = {
        "Page.frameAttached": _on_frame_attached,
        "Page.frameNavigated": _on_frame_navigated,
        "Page.frameDetached": _on_frame_detached,
        "Target.attachedToTarget": _on_target_attached,
        "Target.detachedFromTarget": _on_target_detached,
    }


class FrameAttacher:
    """Attach the target holding one frame id on the supervisor's live connection.

    An object collaborator, not a mixin: the supervisor stays the authority for its loop, its
    connection and its frames, and this object only drives the probes that find a frame's owner.
    """

    def __init__(self, supervisor: CDPSupervisor) -> None:
        self._sup = supervisor

    def attach_frame(self, frame_id: str, *, timeout: float = 10.0) -> Optional[dict[str, Any]]:
        """Discover and attach the target holding ``frame_id`` when it is not one the supervisor
        tracks: the initial attach picks the FIRST page target, so a frame in a second tab is unknown
        (#179925). An OOPIF's frame id IS its iframe target id, so that target is attached directly
        and its child session recorded for ``browser_cdp(frame_id=...)`` routing; an other-frame is
        located in a page's frame tree (no dedicated session) and returned without one. None when no
        open target holds it."""
        sup = self._sup
        loop = sup._loop
        if loop is None or not loop.is_running():
            return None

        async def _lookup() -> Optional[dict[str, Any]]:
            targets = (await sup._cdp("Target.getTargets", timeout=timeout)).get("result", {}).get("targetInfos", [])

            page_targets = [t for t in targets if t.get("type") == "page"]
            page_ids = {t["targetId"] for t in page_targets}
            iframe_targets = [t for t in targets if t.get("type") == "iframe"]
            iframe_ids = {t["targetId"] for t in iframe_targets}
            by_id = {t["targetId"]: t for t in targets if t.get("targetId")}

            async def _parent_of(session_id: str) -> Optional[str]:
                """``frameTree.frame.parentId`` on an attached session; None when that probe fails."""
                try:
                    tree = (await sup._cdp("Page.getFrameTree", session_id=session_id, timeout=timeout)).get(
                        "result", {}).get("frameTree") or {}
                except Exception:  # health: allow BLE001 -- a probe must never discard the attached OOPIF
                    return None
                return str((tree.get("frame") or {}).get("parentId") or "") or None

            _iframe_trees: dict[str, dict[str, Any]] = {}

            def _tracked(target_id: str) -> Optional[FrameInfo]:
                with sup._state_lock:
                    return sup._frames.get(target_id)

            async def _tree_of_iframe(target_id: str) -> Optional[dict[str, Any]]:
                """One OOPIF's own frame tree: reuse the session the supervisor already holds, otherwise
                attach around the tracked-frame guard and release again. Probed at most once per lookup
                (an outer OOPIF is read to find a wrapper AND to find its own parent). A probe's
                attach/detach events must never rewrite the frame we track (``_probing_targets``)."""
                if (cached := _iframe_trees.get(target_id)) is not None:
                    return cached
                session_id = getattr(_tracked(target_id), "cdp_session_id", None)
                probe = None
                held = False
                try:
                    if not session_id:
                        sup._hold_probe(target_id)
                        held = True
                        attach = await sup._cdp("Target.attachToTarget",
                                                {"targetId": target_id, "flatten": True}, timeout=timeout)
                        probe = session_id = attach["result"]["sessionId"]
                    tree = (await sup._cdp("Page.getFrameTree", session_id=session_id, timeout=timeout)).get(
                        "result", {}).get("frameTree") or {}
                except Exception:  # health: allow BLE001 -- a probe must never discard the attached OOPIF
                    return None
                finally:
                    if probe:
                        try:
                            await sup._cdp("Target.detachFromTarget", {"sessionId": probe}, timeout=timeout)
                        except Exception:  # health: allow BLE001 -- releasing a probe is best effort
                            logger.debug("CDP supervisor %s: probe detach failed", sup.task_id)
                    if held:
                        sup._release_probe(target_id)
                _iframe_trees[target_id] = tree
                return tree

            async def _parent_of_iframe(target_id: str) -> Optional[str]:
                """Walk up through a nested OOPIF: reuse the session we already hold (or the parent we
                already know); only an untracked one is attached to read its own parentId and released."""
                tree = await _tree_of_iframe(target_id)
                if tree is not None and (parent := str((tree.get("frame") or {}).get("parentId") or "")):
                    return parent
                return getattr(_tracked(target_id), "parent_frame_id", None)

            async def _iframe_holding(frame_in_tree: str, skip: str) -> Optional[str]:
                """The OOPIF whose own frame tree holds ``frame_in_tree``: a same-process wrapper frame
                inside an outer OOPIF never appears in any page's tree, only in that outer OOPIF's."""
                for target in iframe_targets:
                    if target["targetId"] == skip:
                        continue
                    tree = await _tree_of_iframe(target["targetId"])
                    if tree is not None and _frame_in_tree(tree, frame_in_tree) is not None:
                        return target["targetId"]
                return None

            async def _probe_page_for(parent_frame_id: str) -> Optional[str]:
                """The page target holding a non-OOPIF frame id (probe only: every attach is released)."""
                for page in page_targets:
                    probe = None
                    try:
                        attach = await sup._cdp("Target.attachToTarget", {"targetId": page["targetId"], "flatten": True},
                                                timeout=timeout)
                        probe = attach["result"]["sessionId"]
                        tree = (await sup._cdp("Page.getFrameTree", session_id=probe, timeout=timeout)).get(
                            "result", {}).get("frameTree") or {}
                        if _frame_in_tree(tree, parent_frame_id) is not None:
                            return page["targetId"]
                    except Exception:  # health: allow BLE001 -- a closing unrelated tab must not fail the lookup
                        continue
                    finally:
                        if probe:
                            try:
                                await sup._cdp("Target.detachFromTarget", {"sessionId": probe}, timeout=timeout)
                            except Exception:  # health: allow BLE001 -- releasing a probe is best effort
                                logger.debug("CDP supervisor %s: probe detach failed", sup.task_id)
                return None

            async def _owner_of(session_id: str, target: dict[str, Any]) -> Optional[str]:
                """The page target owning the OOPIF attached as ``session_id``. Chromium's page frame trees
                skip OOPIF children, so the OOPIF's OWN tree gives the parent: a page's main frame id IS its
                target id (returned with no extra attach), a nested OOPIF is walked up, and a same-origin
                child frame is located by probing page frame trees. ``TargetInfo.parentId`` names the outer
                OOPIF (or page) directly, skipping a same-process wrapper frame, so that chain is followed
                first — with no probe at all when the endpoint reports it."""
                target_id = str(target.get("targetId") or "")
                seen = {target_id}
                parent = str(target.get("parentId") or "") or await _parent_of(session_id)
                while parent and parent not in seen:
                    seen.add(parent)
                    if parent in page_ids:
                        return parent
                    if parent in iframe_ids:
                        parent = (str((by_id.get(parent) or {}).get("parentId") or "")
                                  or await _parent_of_iframe(parent))
                        continue
                    # A same-process frame: its page's tree holds it, or an outer OOPIF wraps it.
                    if (page := await _probe_page_for(parent)) is not None:
                        return page
                    parent = await _iframe_holding(parent, target_id)
                return None

            if (iframe := next((t for t in targets if t.get("targetId") == frame_id and t.get("type") == "iframe"),
                               None)) is not None:
                with sup._state_lock:
                    old = sup._frames.get(frame_id)
                # Chrome emits Target.attachedToTarget for this target BEFORE the call's reply: hold
                # the probe guard so that event cannot record a stub frame while _owner_of yields.
                sup._hold_probe(frame_id)
                try:
                    attach = await sup._cdp("Target.attachToTarget", {"targetId": frame_id, "flatten": True},
                                            timeout=timeout)
                finally:
                    sup._release_probe(frame_id)
                sid = attach["result"]["sessionId"]
                with sup._state_lock:
                    fresh = sup._frames.get(frame_id)  # an already-tracked version, when one exists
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
                    page_target_id=await _owner_of(sid, iframe) or getattr(old, "page_target_id", None),
                )
                sup._set_frame(frame)
                # Page domains enable nested auto-attach: a nested OOPIF attached on this session must
                # inherit this frame's owner, so the frame is recorded before the attach is enabled.
                await sup._enable_page_domains(sid, timeout=timeout)
                await sup._install_dialog_bridge(sid)
                return frame.to_dict()
            for target in page_targets:
                probe = None
                try:
                    attach = await sup._cdp("Target.attachToTarget", {"targetId": target["targetId"], "flatten": True},
                                            timeout=timeout)
                    probe = attach["result"]["sessionId"]
                    tree = (await sup._cdp("Page.getFrameTree", session_id=probe, timeout=timeout)).get(
                        "result", {}).get("frameTree") or {}
                    frame = _frame_in_tree(tree, frame_id)
                except Exception:  # health: allow BLE001 -- a closing unrelated tab must not fail the lookup
                    continue
                finally:  # a probe only: the page the supervisor drives stays the one it already had
                    if probe:
                        try:
                            await sup._cdp("Target.detachFromTarget", {"sessionId": probe}, timeout=timeout)
                        except Exception:  # health: allow BLE001 -- releasing a probe is best effort
                            logger.debug("CDP supervisor %s: probe detach failed", sup.task_id)
                if frame is None:
                    continue
                return {"frame_id": frame_id, "url": str(frame.get("url") or ""),
                        "origin": str(frame.get("securityOrigin") or frame.get("origin") or ""), "is_oopif": False,
                        "page_target_id": target["targetId"]}
            return None

        try:
            return _schedule(_lookup(), loop, timeout=timeout + 1)
        except Exception as exc:  # health: allow BLE001 -- discovery is best effort; the caller refuses
            logger.debug("CDP supervisor %s: frame lookup for %s failed: %s", sup.task_id, frame_id,
                         _redact_cdp_error_text(exc))
            return None
