"""Verified Finder folder navigation using background AX actions, never native menus."""
import time

from tools.computer_use.backend import ActionResult
from tools.computer_use.cua_finder_state import (
    FinderUnavailable, breadcrumbs, location, name, plain_folder, pointed_entry, selected_entry)
from tools.computer_use.cua_snapshot import snapshot_guard

_SHORTCUTS = {("cmd", "up"): "parent", ("cmd", "down"): "open", ("cmd", "o"): "open",
              ("cmd", "["): "back", ("cmd", "]"): "forward"}


def handle_input(backend, action, args):
    if getattr(backend, "_last_app", "") != "Finder":
        return None
    operation = _SHORTCUTS.get(tuple(args.get("keys", []))) if action == "hotkey" else None
    if action == "double_click" and args.get("button", "left") == "left" and not args.get("modifier"):
        operation = "point"
    if operation is None:
        return None
    try:
        return navigate(backend, action, args, operation)
    except FinderUnavailable as exc:
        return ActionResult(ok=False, action=action, effect="refused", code="finder_background_unavailable", message=str(exc))


def read_state(backend, target, *, pixels=False):
    result = backend.call_tool("get_window_state", {**target, "include_screenshot": pixels,
                                                    "max_elements": 2000})
    if result.get("isError"):
        raise FinderUnavailable("Finder's exact window could not be read; no fallback was attempted.")
    elements = (result.get("structuredContent") or {}).get("elements", [])
    size = (0, 0)
    if pixels:
        from tools.computer_use.cua_backend_parse import _image_from_tool_result
        from tools.computer_use.cua_backend_capture import _png_metrics
        png, _ = _image_from_tool_result(result)
        size = _png_metrics(png, 0, 0)[1:] if png else size
    return elements, size


def _control(elements, args, operation, size, previous, before):
    if operation == "parent":
        _, crumbs, position = breadcrumbs(elements)
        if position == 0:
            raise FinderUnavailable("This Finder window is already at its volume root.")
        return crumbs[position - 1], "open", before.parent
    if operation in ("back", "forward"):
        matches = [e for e in elements if e.get("role") == "AXButton" and e.get("label") == operation and e.get("enabled")]
        if len(matches) != 1:
            raise FinderUnavailable(f"Finder's {operation} control is unavailable.")
        return matches[0], "press", None
    item = (selected_entry(elements) if operation == "open"
            else pointed_entry(elements, args, size, previous))
    label = name(item)
    if label in (".", "..") or "/" in label or "\0" in label:
        raise FinderUnavailable("Finder's item name is ambiguous.")
    destination = before / label
    if not plain_folder(destination):
        return item, "document", destination
    return item, "open", destination.resolve()


def _verify(backend, target, before, expected):
    deadline = time.monotonic() + 2
    while True:
        try:
            elements, _ = read_state(backend, target)
            after = location(elements)
            if after != before and (expected is None or after == expected):
                return after
        except FinderUnavailable:
            pass  # A navigating Finder can transiently expose an incomplete path bar.
        if time.monotonic() >= deadline:
            return None
        time.sleep(.05)


@snapshot_guard()
def navigate(backend, action, args, operation):
    target = {k: args.get(k) for k in ("pid", "window_id")}
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in target.values()):
        raise FinderUnavailable("Capture an exact Finder window before navigating.")
    elements, size = read_state(backend, target, pixels=operation == "point" and "element_index" not in args)
    before = location(elements)
    control, ax_action, expected = _control(elements, args, operation, size, getattr(backend, "_finder_snapshot", None), before)
    if ax_action == "document":
        from tools.computer_use.cua_file_open import open_document
        return open_document(backend, expected, action)
    if not control.get("element_token"):
        raise FinderUnavailable("Finder's exact control token is unavailable.")
    result = backend._action("click", {**target, "element_token": control["element_token"],
                                       "action": ax_action, "delivery_mode": "background"})
    # AppKit may return -25205 AFTER opening the folder. Observe once; never resend the action.
    after = _verify(backend, target, before, expected)
    if after is not None:
        return ActionResult(ok=True, action=action, effect="confirmed", verified=True, delivery_mode="background",
                            message=f"Finder navigated to {after.name or '/'} in the background; exact folder verified.",
                            meta={"route": "accessibility", "driver_reported_ok": result.ok})
    return ActionResult(ok=False, action=action, effect="unverifiable", code="finder_navigation_unverified",
                        delivery_mode="background", message="Finder navigation was not verified. No input was retried or sent in the foreground.",
                        meta={"driver_message": result.message})
