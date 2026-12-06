"""Opt-in main macOS desktop: shared capture/input contract for the viewer and agent."""
import math
import secrets

from tools.computer_use.backend import ActionResult

TARGET = {"kind": "desktop", "display_id": "primary"}


def capture(backend):
    from tools.computer_use.cua_snapshot import snapshot_guard
    with snapshot_guard():
        cap = backend.capture(mode="vision", app="screen")
    if not cap.png_b64 or cap.width <= 0 or cap.height <= 0:
        raise RuntimeError("Desktop capture unavailable; check Screen Recording and the logged-in desktop")
    return cap


def pointer_position():
    """The Mac's real pointer as 0..1 of the main display, or None. Screenshots never include the
    pointer, so the viewer draws it from this. Reading it needs no macOS permission."""
    try:
        import ctypes
        import ctypes.util

        class _P(ctypes.Structure):
            _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]

        class _R(ctypes.Structure):
            _fields_ = [("o", _P), ("s", _P)]
        cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
        cf = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        cg.CGEventCreate.restype, cg.CGEventCreate.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
        cg.CGEventGetLocation.restype, cg.CGEventGetLocation.argtypes = _P, [ctypes.c_void_p]
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayBounds.restype, cg.CGDisplayBounds.argtypes = _R, [ctypes.c_uint32]
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        event = cg.CGEventCreate(None)
        if not event:
            return None
        try:
            at = cg.CGEventGetLocation(event)
        finally:
            cf.CFRelease(event)
        box = cg.CGDisplayBounds(cg.CGMainDisplayID())
        if box.s.x <= 0 or box.s.y <= 0:
            return None
        x, y = (at.x - box.o.x) / box.s.x, (at.y - box.o.y) / box.s.y
        return {"x": round(x, 5), "y": round(y, 5)} if 0 <= x <= 1 and 0 <= y <= 1 else None
    except Exception:
        return None


def frame(viewer):
    from bots.desktop import lease, native
    from bots.desktop.native_preview import display_image
    before = lease.get()
    viewer.frame_id = ""
    if not viewer._visible_to_me(before):
        return {"type": "paused", "message": "Another viewer is in control"}
    cap = capture(viewer._backend())
    if not native.running() or not native.desktop_mode() or lease.get().epoch != before.epoch:
        return {"type": "paused", "message": "Control changed; refreshing"}
    viewer.image_size = (cap.width, cap.height)
    viewer.frame_target, viewer.epoch, viewer.frame_id = dict(TARGET), before.epoch, secrets.token_urlsafe(12)
    viewer._preview_digest, image = display_image(cap, viewer._preview_digest, (TARGET, before.epoch))
    return {"type": "frame", "frame_id": viewer.frame_id, "epoch": before.epoch, "target": TARGET,
            "windows": [], "width": cap.width, "height": cap.height, "cursor": pointer_position(), **image}


def _point(x, y, size):
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           or not 0 <= v < bound for v, bound in zip((x, y), size)):
        raise ValueError("Pointer is outside the current desktop capture")
    return {"x": x, "y": y}


def _command(message, size):
    from bots.desktop.native_input import native_point
    from tools.computer_use.cua_backend_parse import _parse_key_combo
    kind = message.get("type")
    if kind == "click":
        x, y = native_point(message, size)
        button = message.get("button", "left")
        if button not in ("left", "right", "middle"):
            raise ValueError("Invalid mouse button")
        return "click", {**_point(x, y, size), "button": button, "count": 2 if message.get("double") is True else 1}
    if kind == "text":
        text = message.get("text")
        if not isinstance(text, str) or not 0 < len(text) <= 16384:
            raise ValueError("Text must be 1–16384 characters")
        return "type_text", {"text": text}
    if kind == "key":
        chord = message.get("key")
        if not isinstance(chord, str) or not 0 < len(chord) <= 80:
            raise ValueError("Invalid key chord")
        key, modifiers = _parse_key_combo(chord)
        if not key:
            raise ValueError("Invalid key chord")
        return "press_key", {"key": key, "modifiers": modifiers}
    if kind == "scroll":
        direction, amount = message.get("direction"), message.get("amount", 3)
        if direction not in ("up", "down", "left", "right") or type(amount) is not int or not 1 <= amount <= 30:
            raise ValueError("Invalid scroll direction or amount")
        x, y = native_point(message, size) if "x" in message else (size[0] // 2, size[1] // 2)
        return "scroll", {"direction": direction, "amount": amount, **_point(x, y, size)}
    raise ValueError("Unsupported desktop action; capture an app window for accessibility or drag actions")


def send_input(backend, message, size):
    from bots.desktop import native
    from tools.computer_use.cua_background import background_only
    if not native.desktop_mode() or not native.running() or background_only():
        raise ValueError("Main desktop input requires a running desktop mode with background_only disabled")
    name, args = _command(message, size)
    # The installed driver's explicit desktop target acts on the physical desktop. Never silently
    # send a windowless legacy call if a different driver lacks this routing contract.
    if not backend._session.supports_input_property(name, "target"):
        raise ValueError("This Cua Driver does not support desktop input targets")
    return backend._action(name, {**args, "target": dict(TARGET)})


def _real_pointer():
    """The Mac's own pointer may serve a person who holds control (see native_rfb.real_pointer_enabled)."""
    from bots.desktop import native_hid
    from bots.desktop.native_rfb import real_pointer_enabled
    return native_hid if real_pointer_enabled() and native_hid.available() else None


def _hover(viewer, hover):
    """Move the Mac's pointer to where the viewer's mouse is, so the Mac cursor follows it."""
    from bots.desktop import lease
    held = lease.get()
    if not isinstance(hover, dict) or held.holder != lease.HUMAN or held.viewer_id != viewer.viewer_id:
        return
    x, y = hover.get("x"), hover.get("y")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
           for v in (x, y)):
        return
    hid = _real_pointer()
    if hid is not None:
        hid.move(x, y)


def _real_input(hid, message):
    """Viewer input through real pointer events: works over every window, not only the frontmost."""
    kind = message.get("type")
    if kind == "click":
        from bots.desktop.native_input import native_point
        native_point(message, (2, 2))  # rejects anything but finite 0..1 coordinates
        button = message.get("button", "left")
        if button not in ("left", "right", "middle"):
            raise ValueError("Invalid mouse button")
        hid.click(message["x"], message["y"], button, 2 if message.get("double") is True else 1)
        return True
    if kind == "scroll" and "x" in message:
        direction, amount = message.get("direction"), message.get("amount", 3)
        if direction not in ("up", "down", "left", "right") or type(amount) is not int or not 1 <= amount <= 30:
            raise ValueError("Invalid scroll direction or amount")
        hid.move(message["x"], message["y"])
        hid.scroll(direction, amount)
        return True
    return False


def dispatch(viewer, message):
    from bots.desktop import lease, native
    if message.get("type") == "frame":
        if "hover" in message:
            _hover(viewer, message.get("hover"))
        return frame(viewer)
    held = lease.get()
    if held.holder != lease.HUMAN or held.viewer_id != viewer.viewer_id:
        raise ValueError("Take over before sending desktop input")
    if (not viewer.frame_id or message.get("frame_id") != viewer.frame_id or held.epoch != viewer.epoch
            or viewer.frame_target != TARGET):
        raise ValueError("Stale desktop frame; refresh before input")
    viewer.frame_id = ""  # consume even on failure: an unknown action is never replayed
    cap = capture(viewer._backend())
    if (cap.width, cap.height) != viewer.image_size:
        raise ValueError("Desktop geometry changed; refresh before input")
    if not native.running() or lease.get().epoch != held.epoch:
        raise ValueError("Control changed before input")
    hid = _real_pointer()
    if hid is not None and _real_input(hid, message):
        return frame(viewer)
    result = send_input(viewer._backend(), message, viewer.image_size)
    if not result.ok:
        raise RuntimeError(result.message or result.code or "Desktop input refused")
    return frame(viewer)


def model_input(backend, action, args, fence):
    size = backend._desktop_capture
    backend._desktop_capture = None
    try:
        if args.get("element") is not None:
            raise ValueError("Desktop captures have no element indices; capture an app or use screenshot coordinates")
        mapping = {"type": "text", "double_click": "click", "right_click": "click", "middle_click": "click"}
        message = {"type": mapping.get(action, action), "text": args.get("text"), "key": args.get("keys"),
                   "direction": args.get("direction"), "amount": args.get("amount", 3)}
        if message["type"] == "click":
            xy = args.get("coordinate")
            if not isinstance(xy, (list, tuple)) or len(xy) != 2 or args.get("modifiers"):
                raise ValueError("Desktop click requires screenshot coordinates; modified clicks require an app capture")
            _point(*xy, size)
            message.update(x=xy[0] / max(1, size[0]-1), y=xy[1] / max(1, size[1]-1),
                           double=action == "double_click", button={"right_click": "right", "middle_click": "middle"}.get(action, args.get("button", "left")))
        cap = capture(backend)
        backend._desktop_capture = None
        if (cap.width, cap.height) != size:
            raise ValueError("Desktop geometry changed; capture again")
        fence()
        return send_input(backend, message, size)
    except ValueError as exc:
        return ActionResult(ok=False, action=action, code="desktop_input_refused", message=str(exc))
