"""Profile-scoped no-focus policy and Safari's exact native address-field actions."""
from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_snapshot import snapshot_guard


def background_only():
    from hermes_cli.config import load_config_readonly
    from hermes_platform.host.facts import os_family
    return os_family() == "darwin" and (load_config_readonly().get("computer_use") or {}).get("background_only") is True


def refuse_foreground(name, args):
    if background_only() and (name == "bring_to_front" or args.get("delivery_mode") == "foreground"):
        return ActionResult(ok=False, action=name, code="background_only",
                            message="This profile must not bring apps forward. Use a background accessibility action; foreground escalation is disabled.")
    return None


def _address_field(backend, pid, window_id, *, pointing=False):
    out = backend.call_tool("get_window_state", {"pid": pid, "window_id": window_id,
                                                "max_elements": 2000, "max_depth": 10, "include_screenshot": pointing})
    if out.get("isError"):
        return None
    # Safari's address field is shallow window chrome, whereas web-page fields are deeper.
    fields = [e for e in (out.get("structuredContent") or {}).get("elements", [])
              if e.get("role") == "AXTextField" and e.get("depth", 99) <= 3 and e.get("element_token")]
    if len(fields) != 1:
        return None
    field = dict(fields[0])
    if pointing:
        from tools.computer_use.cua_backend_parse import _image_from_tool_result
        from tools.computer_use.cua_backend_capture import _png_metrics
        png, _ = _image_from_tool_result(out)
        _, width, height = _png_metrics(png, 0, 0) if png else (0, 0, 0)
        elements = (out.get("structuredContent") or {}).get("elements", [])
        root = next((e.get("frame", {}) for e in elements if e.get("role") == "AXWindow"), {})
        box = field.get("frame", {})
        if not width or not height or not root.get("w") or not root.get("h") or not box.get("w") or not box.get("h"):
            return None
        field["_point"] = ((box["x"] + box["w"] / 2 - root["x"]) * width / root["w"],
                           (box["y"] + box["h"] / 2 - root["y"]) * height / root["h"])
    return field


def capture_windows(windows, app, exact):
    # Safari's untitled completion panel is not the requested browser page. Explicit window IDs
    # still address it; only an implicit Safari capture under this profile policy prefers content.
    if not exact and str(app).casefold() == "safari" and background_only():
        return [w for w in windows if w.get("title", "").strip()] or windows
    return windows


@snapshot_guard()
def _address_write(backend, action, args, target):
    field = _address_field(backend, *target)
    if field is None:
        return ActionResult(ok=False, action=action, code="background_field_unavailable",
                            message="Safari's exact address field is unavailable. Capture again; no foreground input was sent.")
    grounded = {"pid": target[0], "window_id": target[1], "element_token": field["element_token"]}
    if action == "type_text":
        text = getattr(backend, "_background_address_text", "") + args["text"]
        result = backend._action("set_value", {**grounded, "value": text})
        if result.ok:
            backend._background_address_text = text
        return result
    backend._background_address_target = None
    return backend._action("click", {**grounded, "action": "confirm", "delivery_mode": "background"})


@snapshot_guard()
def _prepare_address(backend, action, target):
    field = _address_field(backend, *target, pointing=True)
    if field is None:
        return ActionResult(ok=False, action=action, code="background_field_unavailable",
                            message="Safari address field geometry is unavailable; capture the browser content window.")
    # Safari ignores AXValue/AXConfirm unless its address editor is engaged first. A targeted
    # background pixel click enters edit mode without raising Safari or issuing a global shortcut.
    result = backend._action("click", {"pid": target[0], "window_id": target[1],
                                      "x": field["_point"][0], "y": field["_point"][1], "delivery_mode": "background"})
    if result.ok:
        backend._background_address_target = target
        backend._background_address_text = ""
    return result


def run_input(backend, action, args):
    """Never retry an uncertain write, and never fall back to foreground delivery."""
    args = {**args, "delivery_mode": "background"}
    from tools.computer_use.cua_finder import handle_input
    if (finder_result := handle_input(backend, action, args)) is not None:
        return finder_result
    target = (args.get("pid"), args.get("window_id"))
    address = getattr(backend, "_background_address_target", None) == target
    entering = action == "hotkey" and args.get("keys") == ["cmd", "l"] and backend._last_app == "Safari"
    if entering:
        return _prepare_address(backend, action, target)
    if address and (action == "type_text" or (action == "press_key" and args.get("key") == "return")):
        return _address_write(backend, action, args, target)
    result = backend._action(action, args)
    if action != "type_text":
        backend._background_address_target = None
    return result
