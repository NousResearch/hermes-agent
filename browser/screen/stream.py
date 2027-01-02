"""Stream Chromium screencast frames, with a screenshot fallback for hidden pages."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import struct
import time
from typing import Any, Awaitable, Callable, Optional

from agent.proxy_bypass import loopback_connect_kwargs
from agent.redaction.cdp_path import redact_cdp_url

logger = logging.getLogger(__name__)

_SCREENCAST_MAX_DIM = 2000
_SCREENCAST_MIN_DIM = 320
_SCREENCAST_DEFAULT_W = 1280
_SCREENCAST_DEFAULT_H = 900
_SCREENCAST_DEFAULT_QUALITY = 70
_INITIAL_CAPTURE_TIMEOUT_S = 3.0


class TabClosedError(RuntimeError):
    """Raised when the watched browser tab closes or its browser exits."""


def clamp_screencast_options(
    max_width: Optional[int],
    max_height: Optional[int],
    quality: Optional[int],
) -> tuple[int, int, int]:
    w = _SCREENCAST_DEFAULT_W if max_width is None else int(max_width)
    h = _SCREENCAST_DEFAULT_H if max_height is None else int(max_height)
    q = _SCREENCAST_DEFAULT_QUALITY if quality is None else int(quality)
    return (
        max(_SCREENCAST_MIN_DIM, min(_SCREENCAST_MAX_DIM, w)),
        max(_SCREENCAST_MIN_DIM, min(_SCREENCAST_MAX_DIM, h)),
        max(30, min(90, q)),
    )


def encode_frame(
    jpeg: bytes,
    *,
    css_width: float,
    css_height: float,
    url: Optional[str] = None,
    scroll_x: float = 0.0,
    scroll_y: float = 0.0,
    ts: Optional[float] = None,
) -> bytes:
    """Pack one screencast frame as ``[4-byte big-endian header len][UTF-8 JSON header][JPEG]``."""
    header = {
        "url": url or "",
        "css_width": round(float(css_width), 2),
        "css_height": round(float(css_height), 2),
        "scroll_x": round(float(scroll_x), 2),
        "scroll_y": round(float(scroll_y), 2),
        "ts": round(time.time() if ts is None else float(ts), 3),
    }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + jpeg


async def _cdp_call_async(
    ws: Any,
    pending: dict[int, asyncio.Future],
    next_id: list[int],
    method: str,
    params: Optional[dict[str, Any]] = None,
    *,
    session_id: Optional[str] = None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    call_id = next_id[0]
    next_id[0] += 1
    payload: dict[str, Any] = {"id": call_id, "method": method}
    if params:
        payload["params"] = params
    if session_id:
        payload["sessionId"] = session_id
    fut: asyncio.Future = asyncio.get_running_loop().create_future()
    pending[call_id] = fut
    await ws.send(json.dumps(payload))
    try:
        return await asyncio.wait_for(fut, timeout=timeout)
    finally:
        pending.pop(call_id, None)


def _extract_viewport_metrics(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    vp = metrics.get("cssVisualViewport") or metrics.get("visualViewport") or {}
    layout = metrics.get("cssLayoutViewport") or metrics.get("layoutViewport") or {}
    width = float(vp.get("clientWidth") or layout.get("clientWidth") or 1280)
    height = float(vp.get("clientHeight") or layout.get("clientHeight") or 720)
    scroll_x = float(vp.get("pageX") or layout.get("pageX") or 0.0)
    scroll_y = float(vp.get("pageY") or layout.get("pageY") or 0.0)
    return width, height, scroll_x, scroll_y


async def stream_target(
    cdp_url: str,
    target_id: str,
    *,
    max_width: int,
    max_height: int,
    quality: int,
    on_ready: Callable[[dict[str, Any], Optional[int]], Awaitable[None]],
    on_meta: Callable[[dict[str, Any], Optional[int]], Awaitable[None]],
    on_frame: Callable[[bytes, Optional[int]], Awaitable[None]],
    stop_event: asyncio.Event,
    capture_epoch: Optional[Callable[[], Awaitable[Optional[int]]]] = None,
) -> None:
    """Attach to *target_id* over CDP and stream JPEG frames until *stop_event* or tab close."""
    import websockets

    pending: dict[int, asyncio.Future] = {}
    next_id = [1]
    meta_state = {"url": "", "title": ""}
    tab_closed = asyncio.Event()
    # Latest-frame-wins and latest-meta-wins queues decouple downstream viewer backpressure from
    # the CDP reader loop so Page.screencastFrameAck is never stalled.
    out_queue: asyncio.Queue[tuple[str, Any, Optional[int]]] = asyncio.Queue(maxsize=2)
    page_sid_box: list[Optional[str]] = [None]

    async def cdp(method: str, params: Optional[dict[str, Any]] = None, *, session_id: Optional[str] = None, timeout: float = 10.0) -> dict[str, Any]:
        return await _cdp_call_async(ws, pending, next_id, method, params, session_id=session_id, timeout=timeout)

    def _enqueue_out(kind: str, payload: Any, epoch: Optional[int]) -> None:
        if out_queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                out_queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            out_queue.put_nowait((kind, payload, epoch))

    async def _current_capture_epoch() -> tuple[bool, Optional[int]]:
        if capture_epoch is None:
            return True, None
        epoch = await capture_epoch()
        return (epoch is not None), epoch

    hidden = asyncio.Event()

    async def _on_visibility(params: dict[str, Any], sid: Optional[str]) -> None:
        if sid == page_sid_box[0]:
            if params.get("visible") is False:
                hidden.set()
            else:
                hidden.clear()

    async def _on_screencast_frame(params: dict[str, Any], sid: Optional[str]) -> None:
        if sid != page_sid_box[0]:
            return
        raw_b64 = params.get("data")
        ack_id = params.get("sessionId")
        md = params.get("metadata") or {}
        if isinstance(ack_id, int):
            task = asyncio.create_task(_ack_frame(ack_id))
            ack_tasks.add(task)
            task.add_done_callback(ack_tasks.discard)
        allowed, cap_epoch = await _current_capture_epoch()
        if not allowed:
            return
        if isinstance(raw_b64, str) and raw_b64:
            jpeg = base64.b64decode(raw_b64)
            w = float(md.get("deviceWidth") or max_width)
            h = float(md.get("deviceHeight") or max_height)
            packet = encode_frame(
                jpeg,
                css_width=w,
                css_height=h,
                url=meta_state["url"],
                scroll_x=float(md.get("scrollOffsetX") or 0.0),
                scroll_y=float(md.get("scrollOffsetY") or 0.0),
                ts=md.get("timestamp"),
            )
            _enqueue_out("frame", packet, cap_epoch)

    async def _on_frame_navigated(params: dict[str, Any], sid: Optional[str]) -> None:
        if sid != page_sid_box[0]:
            return
        frame = params.get("frame") or {}
        if not frame.get("parentId"):
            new_url = str(frame.get("url") or "")
            if new_url and new_url != meta_state["url"]:
                meta_state["url"] = new_url
                allowed, cap_epoch = await _current_capture_epoch()
                if allowed:
                    _enqueue_out("meta", {"type": "meta", "url": meta_state["url"], "title": meta_state["title"]}, cap_epoch)

    async def _on_target_info_changed(params: dict[str, Any], _sid: Optional[str]) -> None:
        info = params.get("targetInfo") or {}
        if info.get("targetId") == target_id:
            new_url = str(info.get("url") or meta_state["url"])
            new_title = str(info.get("title") or "")
            if new_url != meta_state["url"] or new_title != meta_state["title"]:
                meta_state["url"], meta_state["title"] = new_url, new_title
                allowed, cap_epoch = await _current_capture_epoch()
                if allowed:
                    _enqueue_out("meta", {"type": "meta", "url": new_url, "title": new_title}, cap_epoch)

    async def _on_target_destroyed(params: dict[str, Any], _sid: Optional[str]) -> None:
        if params.get("targetId") == target_id:
            tab_closed.set()

    async def _on_target_detached(params: dict[str, Any], _sid: Optional[str]) -> None:
        if params.get("sessionId") == page_sid_box[0]:
            tab_closed.set()

    event_handlers = {
        "Page.screencastFrame": _on_screencast_frame,
        "Page.screencastVisibilityChanged": _on_visibility,
        "Page.frameNavigated": _on_frame_navigated,
        "Target.targetInfoChanged": _on_target_info_changed,
        "Target.targetDestroyed": _on_target_destroyed,
        "Target.detachedFromTarget": _on_target_detached,
    }

    async def _handle_event(method: str, params: dict[str, Any], sid: Optional[str]) -> None:
        if handler := event_handlers.get(method):
            await handler(params, sid)

    ack_tasks: set[asyncio.Task] = set()

    async def _ack_frame(frame_session_id: int) -> None:
        try:
            if page_sid_box[0]:
                await cdp("Page.screencastFrameAck", {"sessionId": frame_session_id}, session_id=page_sid_box[0], timeout=5.0)
        except Exception as exc:  # health: allow BLE001 -- ack after close/detach is harmless
            logger.debug("screencastFrameAck skipped: %s", redact_cdp_url(exc))

    async def _reader() -> None:
        try:
            async for raw in ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = pending.pop(msg["id"], None)
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(str(msg["error"])))
                        else:
                            fut.set_result(msg.get("result") or {})
                elif method := msg.get("method"):
                    await _handle_event(method, msg.get("params") or {}, msg.get("sessionId"))
        except Exception:  # health: allow BLE001 -- socket closed or dropped ends stream cleanly
            tab_closed.set()
        finally:
            for fut in pending.values():
                if not fut.done():
                    fut.set_exception(TabClosedError("CDP socket closed"))
            pending.clear()
            tab_closed.set()

    async def _sender() -> None:
        while not stop_event.is_set() and not tab_closed.is_set():
            get_task = asyncio.create_task(out_queue.get())
            stop_task = asyncio.create_task(stop_event.wait())
            closed_task = asyncio.create_task(tab_closed.wait())
            wait_set = {get_task, stop_task, closed_task}
            try:
                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for t in wait_set:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*wait_set, return_exceptions=True)
            if get_task not in done or get_task.cancelled():
                return
            kind, payload, cap_epoch = get_task.result()
            if kind == "meta":
                await on_meta(payload, cap_epoch)
            else:
                await on_frame(payload, cap_epoch)

    connect_kwargs = {"max_size": 32 * 1024 * 1024, **loopback_connect_kwargs(cdp_url)}
    async with websockets.connect(cdp_url, open_timeout=8.0, **connect_kwargs) as ws:
        reader_task = asyncio.create_task(_reader(), name="browser-screen-cdp-reader")
        sender_task: Optional[asyncio.Task] = None
        wait_tasks: set[asyncio.Task] = set()
        try:
            try:
                attach = await cdp("Target.attachToTarget", {"targetId": target_id, "flatten": True})
            except RuntimeError as exc:
                raise TabClosedError(f"target {target_id} unavailable: {exc}") from exc
            sid = attach.get("sessionId")
            if not isinstance(sid, str) or not sid:
                raise TabClosedError(f"target {target_id} returned no sessionId")
            page_sid_box[0] = sid
            await cdp("Page.enable", session_id=sid)
            with contextlib.suppress(RuntimeError, TimeoutError):
                await cdp("Target.setDiscoverTargets", {"discover": True})
            ready_ok, ready_epoch = await _current_capture_epoch()
            info_res = await cdp("Target.getTargetInfo", {"targetId": target_id})
            tinfo = info_res.get("targetInfo") or {}
            meta_state["url"] = str(tinfo.get("url") or "")
            meta_state["title"] = str(tinfo.get("title") or "")
            if ready_ok:
                await on_ready(
                    {"type": "ready", "target_id": target_id, "url": meta_state["url"], "title": meta_state["title"]},
                    ready_epoch,
                )

            sender_task = asyncio.create_task(_sender(), name="browser-screen-sender")
            await cdp(
                "Page.startScreencast",
                {
                    "format": "jpeg",
                    "quality": quality,
                    "maxWidth": max_width,
                    "maxHeight": max_height,
                    "everyNthFrame": 1,
                },
                session_id=sid,
            )
            # Chromium stops reporting repaints on background tabs. Only sample a hidden
            # target, on the same connection, without activating the page. A capture
            # itself can toggle visibility, so always wait between successive samples.
            async def _capture() -> None:
                while True:
                    with contextlib.suppress(RuntimeError, TimeoutError, ValueError):
                        shot_ok, shot_epoch = await _current_capture_epoch()
                        if shot_ok:
                            metrics = await cdp("Page.getLayoutMetrics", session_id=sid, timeout=_INITIAL_CAPTURE_TIMEOUT_S)
                            w, h, sx, sy = _extract_viewport_metrics(metrics)
                            scale = min(1.0, max_width / max(1.0, w), max_height / max(1.0, h))
                            shot = await cdp(
                                "Page.captureScreenshot",
                                {
                                    "format": "jpeg",
                                    "quality": quality,
                                    "clip": {"x": sx, "y": sy, "width": w, "height": h, "scale": scale},
                                },
                                session_id=sid,
                                timeout=_INITIAL_CAPTURE_TIMEOUT_S,
                            )
                            after_ok, after_epoch = await _current_capture_epoch()
                            if after_ok and after_epoch == shot_epoch and isinstance(shot.get("data"), str) and shot["data"]:
                                _enqueue_out(
                                    "frame",
                                    encode_frame(base64.b64decode(shot["data"]), css_width=w, css_height=h, url=meta_state["url"], scroll_x=sx, scroll_y=sy),
                                    shot_epoch,
                                )
                    await asyncio.sleep(0.5)
                    await hidden.wait()

            capture_task = asyncio.create_task(_capture(), name="browser-screen-capture")
            stop_wait = asyncio.create_task(stop_event.wait())
            closed_wait = asyncio.create_task(tab_closed.wait())
            wait_tasks = {stop_wait, closed_wait, capture_task}
            done, rest = await asyncio.wait({sender_task, stop_wait, closed_wait, reader_task, capture_task}, return_when=asyncio.FIRST_COMPLETED)
            for t in rest:
                t.cancel()
            await asyncio.gather(*rest, return_exceptions=True)
            for t in done:
                if not t.cancelled() and (exc := t.exception()) is not None:
                    raise exc
            if tab_closed.is_set() and not stop_event.is_set():
                raise TabClosedError("browser tab closed")
        finally:
            for t in wait_tasks:
                if not t.done():
                    t.cancel()
            if wait_tasks:
                await asyncio.gather(*wait_tasks, return_exceptions=True)
            if sender_task is not None and not sender_task.done():
                sender_task.cancel()
                with contextlib.suppress(BaseException):
                    await sender_task
            for t in list(ack_tasks):
                t.cancel()
            if ack_tasks:
                await asyncio.gather(*list(ack_tasks), return_exceptions=True)
            # This socket owns just one attachment. Closing it detaches the screencast
            # even on cancellation, when there is no reader left for CDP replies.
            if not reader_task.done():
                reader_task.cancel()
                with contextlib.suppress(BaseException):
                    await reader_task
