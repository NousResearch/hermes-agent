"""Frame / OOPIF target tracking half of the CDP supervisor.

Maintains ``CDPSupervisor._frames`` from ``Page.frame*`` and ``Target.*``
events and renders the bounded ``frame_tree`` snapshot payload. ``FrameInfo``
entries for OOPIFs carry the child CDP session id so ``browser_cdp(frame_id=)``
can route calls into the iframe over the supervisor's live socket. Vault fills use
isolated frame contexts collected from the pinned tab and its child targets.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Tuple

# Logger-name parity with the origin module (records must look unchanged).
logger = logging.getLogger("browser.supervisor")

# Snapshot caps for frame_tree — keep payloads bounded on ad-heavy pages.
FRAME_TREE_MAX_ENTRIES = 30
FRAME_TREE_MAX_OOPIF_DEPTH = 2

_AUTO_ATTACH_PARAMS = {"autoAttach": True, "waitForDebuggerOnStart": False, "flatten": True}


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

    def to_dict(self) -> dict[str, Any]:
        d = {"frame_id": self.frame_id, "url": self.url, "origin": self.origin, "is_oopif": self.is_oopif}
        optional = (("session_id", self.cdp_session_id), ("parent_frame_id", self.parent_frame_id), ("name", self.name))
        d.update({k: v for k, v in optional if v})
        return d


@dataclass(frozen=True)
class FrameContext:
    """Isolated world for a frame under one pinned top-level CDP session."""

    frame_id: str
    session_id: str
    context_id: int
    is_top: bool


def _frame_ids(tree: dict[str, Any]) -> Iterator[str]:
    yield tree["frame"]["id"]
    for child in tree.get("childFrames") or ():
        yield from _frame_ids(child)


class FrameTrackingMixin:
    """Frame-tree bookkeeping for ``CDPSupervisor`` (event handlers run on its loop)."""

    if TYPE_CHECKING:
        _iframe_sessions: dict[str, str]

        async def _cdp(self, method: str, params: dict[str, Any] | None = None, *,
                       session_id: str | None = None, timeout: float | None = 10.0) -> dict[str, Any]: ...

    async def _enable_page_domains(self, session_id: Optional[str], *, timeout: float) -> None:
        """Page.enable + Runtime.enable + nested auto-attach on one session."""
        await self._cdp("Page.enable", session_id=session_id, timeout=timeout)
        await self._cdp("Runtime.enable", session_id=session_id, timeout=timeout)
        await self._cdp("Target.setAutoAttach", _AUTO_ATTACH_PARAMS, session_id=session_id, timeout=timeout)

    async def _frame_contexts(self, page_session: str, *, timeout: float) -> list[FrameContext]:
        # An OOPIF's subtree is reported by its own target. Follow only auto-attachments
        # descended from this tab's session, even if other tabs have live frame entries.
        sessions = [page_session]
        for parent in sessions:
            sessions.extend(sid for sid, owner in self._iframe_sessions.items() if owner == parent)

        async def tree(session_id: str) -> dict:
            try:
                reply = await self._cdp("Page.getFrameTree", session_id=session_id, timeout=timeout)
            except (RuntimeError, TimeoutError):
                return {}  # A frame target may detach while its tree is being read.
            return reply.get("result", {}).get("frameTree") or {}

        async def world(session_id: str, frame_id: str, is_top: bool) -> FrameContext | None:
            try:
                reply = await self._cdp("Page.createIsolatedWorld",
                                        {"frameId": frame_id, "worldName": "hermes-vault"},
                                        session_id=session_id, timeout=timeout)
            except (RuntimeError, TimeoutError):
                return None  # Remote placeholders and frames that navigated have no world here.
            return FrameContext(frame_id, session_id, reply["result"]["executionContextId"], is_top)

        sessions = sessions[:FRAME_TREE_MAX_ENTRIES]
        trees = await asyncio.gather(*(tree(sid) for sid in sessions))
        # Process roots take priority over same-process descendants. Reserve each remote
        # root for its own session even if the parent's tree also includes a placeholder.
        roots = {node["frame"]["id"]: (sid, sid == page_session) for sid, node in zip(sessions, trees) if node}
        targets = dict(roots)
        for sid, node in zip(sessions, trees):
            if node:
                for fid in _frame_ids(node):
                    if len(targets) >= FRAME_TREE_MAX_ENTRIES:
                        break
                    targets.setdefault(fid, (sid, False))
        results = await asyncio.gather(*(world(sid, fid, is_top) for fid, (sid, is_top) in targets.items()))
        return [ctx for ctx in results if ctx is not None]

    async def _probe_child_frames(self, page_session: str, expression: str, *, timeout: float) -> bool:
        for frame in await self._frame_contexts(page_session, timeout=timeout):
            if frame.is_top:
                continue
            try:
                reply = await self._cdp("Runtime.evaluate",
                                        {"expression": expression, "contextId": frame.context_id, "returnByValue": True},
                                        session_id=frame.session_id, timeout=timeout)
            except (RuntimeError, TimeoutError):
                continue
            if reply.get("result", {}).get("result", {}).get("value"):
                return True
        return False

    def _on_frame_attached(self, params: dict[str, Any], session_id: Optional[str]) -> None:
        frame_id = params.get("frameId")
        if frame_id:
            self._set_frame(FrameInfo(frame_id=frame_id, url="", origin="", parent_frame_id=params.get("parentFrameId"),
                                      is_oopif=False, cdp_session_id=session_id))

    def _set_frame(self, frame: FrameInfo) -> None:
        with self._state_lock:
            self._frames[frame.frame_id] = frame

    def _on_frame_navigated(self, params: dict[str, Any], session_id: Optional[str]) -> None:
        frame = params.get("frame") or {}
        frame_id = frame.get("id")
        if not frame_id:
            return
        with self._state_lock:
            old = self._frames.get(frame_id) or FrameInfo(frame_id, "", "", None, False, session_id)
            self._frames[frame_id] = FrameInfo(
                frame_id=frame_id, url=str(frame.get("url") or ""),
                origin=str(frame.get("securityOrigin") or frame.get("origin") or ""),
                parent_frame_id=frame.get("parentId") or old.parent_frame_id, is_oopif=old.is_oopif,
                cdp_session_id=old.cdp_session_id, name=str(frame.get("name") or old.name),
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
        if target_type == "iframe":
            # Record the frame with its OOPIF session id for interaction routing;
            # origin is filled by frameNavigated on the child session.
            target_id = info.get("targetId")
            if session_id:
                self._iframe_sessions[sid] = session_id
            with self._state_lock:
                old = self._frames.get(target_id)
                self._frames[target_id] = FrameInfo(
                    frame_id=target_id, url=str(info.get("url") or ""), origin="", is_oopif=True, cdp_session_id=sid,
                    parent_frame_id=old.parent_frame_id if old else None, name=str(info.get("title") or (old.name if old else "")),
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
        if not sid:
            return
        self._iframe_sessions.pop(sid, None)
        with self._state_lock:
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
