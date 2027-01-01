"""Frame discovery for the CDP supervisor: find and attach the target holding a frame id.

``CDPSupervisor.attach_frame`` delegates here. Discovery needs the supervisor's loop, ``_cdp``
bridge and frame bookkeeping, but none of that belongs in the per-connection supervisor: a frame
id reported by ``browser_cdp`` / ``browser_dialog`` may live in ANY open tab, so finding its
owning page means probing targets and reading their session frame trees.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlsplit

from browser.supervisor_frames import FrameInfo

if TYPE_CHECKING:
    from browser.supervisor import CDPSupervisor

# Logger-name parity with the supervisor module (records must look unchanged).
logger = logging.getLogger("browser.supervisor")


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
        # health: allow PLC0415 -- browser.supervisor imports this module for delegation; call-time only
        from browser.supervisor import _redact_cdp_error_text, _schedule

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


__all__ = ["FrameAttacher"]
