"""Input side of the cua-driver backend: delivery-mode handling and the pointer / keyboard /
value-setter methods (mixed into ``CuaDriverBackend``)."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from tools.computer_use.backend import ActionResult, CaptureResult, UIElement
from tools.computer_use.cua_backend_capture import _BTF_UNSUPPORTED_MSG, _window_elements
from tools.computer_use.cua_backend_parse import _KEY_ALIASES, _image_from_tool_result, _parse_key_combo

_NO_TARGET_MSG = "No active window — call capture() first."
_FOREGROUND_UNSUPPORTED_MSG = ("The connected cua-driver action schema does not accept delivery_mode, so foreground "
                               "delivery is unavailable. Use another verified rung without assuming the reported "
                               "package version describes the live schema.")
# (what, extra args) pointer addressing form; ``extra`` is None when the caller did not supply that form and
# may be a callable when computing it has side effects (capability probes) that must follow the refusal checks.
_Variant = tuple[str, None | dict[str, Any] | Callable[[], dict[str, Any]]]

def _refuse(action: str, message: str, **fields: Any) -> ActionResult:
    return ActionResult(ok=False, action=action, message=message, **fields)


def _same_control(old: UIElement, new: UIElement) -> bool:
    if (old.role, old.bounds) != (new.role, new.bounds):
        return False
    # Unnamed entries can expose the current contents as their label. Do not retain the value.
    return old.label == new.label or (old.attributes.get("label_is_value") is True
                                      and new.attributes.get("label_is_value") is True)


def _matching_rows(original: dict[int, UIElement], fresh: dict[int, UIElement], snapshot: Any) -> dict[int, UIElement]:
    """Track identity independently of geometry and of driver support for tokens."""
    verified = {}
    for i, old in original.items():
        new = fresh.get(i)
        if not new or not _same_control(old, new):
            continue
        if old.element_token and (not new.element_token or new.element_token == old.element_token or (
                isinstance(snapshot, str) and new.element_token != f"{snapshot}:{i}")):
            continue
        verified[i] = new
    return verified


# Driver roles that only show or group things, spelled as each OS's driver spells them (AT-SPI "text" is an editable
# field, UIA "Text" a label). An unlisted role counts as a control: pressing it by mistake is worse than a refusal.
_PASSIVE_ROLES = frozenset((
    "label", "static", "static text", "image", "icon", "separator", "paragraph", "heading", "panel", "section", "filler",
    "grouping", "list", "list item", "table", "table row", "table cell", "scroll pane", "viewport", "frame", "document web",
    "Text", "Image", "Separator", "Group", "Pane", "List", "ListItem", "Table", "DataItem", "Document", "Window",
    "AXStaticText", "AXImage", "AXHeading", "AXGroup", "AXList", "AXTable", "AXRow", "AXCell", "AXScrollArea",
    "AXWebArea", "AXWindow",
))


def _ancestors(index: int, rows: dict[int, UIElement]) -> list[int]:
    chain: list[int] = []
    while (parent := rows[index].attributes.get("parent_index")) in rows and parent not in chain:
        chain.append(index := parent)
    return chain


def _drag_point(index: int, rows: dict[int, UIElement], size: tuple[Any, Any],
                overlays: list[dict[str, Any]]) -> tuple[int, int] | str:
    """The element's centre in screenshot pixels, the driver's own frame for ``drag``, or why there is no safe one.
    *overlays*: the app's own menus, popups and dialogs open over the window, which are not rows of its tree."""
    def frame(e: UIElement) -> Optional[tuple[float, float, float, float]]:
        raw = e.attributes.get("screenshot_frame")
        box = [raw.get(k) for k in "xywh"] if isinstance(raw, dict) else []
        if len(box) != 4 or not all(isinstance(v, (int, float)) and isfinite(v) for v in box) or min(box[2:]) <= 0:
            return None
        return box[0], box[1], box[0] + box[2], box[1] + box[3]

    def inside(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
        return b[0] <= a[0] and b[1] <= a[1] and a[2] <= b[2] and a[3] <= b[3]

    box = frame(rows[index])
    if box is None or not all(isinstance(v, int) and v > 0 for v in size):
        return f"The driver gave no screenshot position for element {index}."
    x, y = round((box[0] + box[2]) / 2), round((box[1] + box[3]) / 2)
    if not (0 <= x < size[0] and 0 <= y < size[1]):
        return f"The middle of element {index} is outside the window."
    left, top, width, height = rows[index].bounds  # on the screen, like the overlays' bounds
    for overlay in overlays:
        area: list[Any] = [(overlay.get("bounds") or {}).get(k) for k in ("x", "y", "width", "height")]
        # 4 px: the screenshot may be scaled down, so the point sent can be a little off the exact middle.
        if not all(isinstance(v, (int, float)) for v in area) or (
                area[0] - 4 <= left + width / 2 <= area[0] + area[2] + 4
                and area[1] - 4 <= top + height / 2 <= area[1] + area[3] + 4):
            return f"An open menu, popup or dialog covers the middle of element {index}."
    above, linked = _ancestors(index, rows), "depth" in rows[index].attributes
    for other, e in rows.items():
        if other == index or not (b := frame(e)) or not (b[0] <= x < b[2] and b[1] <= y < b[3]):
            continue
        # A half-scrolled row still reports its full frame, so its middle can sit on the control below the list.
        if not inside(box, b) and not inside(b, box):
            return f"The middle of element {index} is also on element {other}."
        # The element's own container is behind it. Its content is safe to press only when passive. A row that is
        # neither lies over or under it: harmless only as a passive backdrop. Drivers without tree links: go by frames.
        encloses, stranger = inside(box, b), linked and index not in _ancestors(other, rows)
        if other in above or (encloses and b != box and not linked):
            continue
        if e.role not in _PASSIVE_ROLES or (stranger and not encloses):
            return f"The middle of element {index} is on another control, element {other} ({e.role})."
    return x, y


class _InputMixin:
    """Pointer / keyboard / value-setter actions against the sticky target."""

    if TYPE_CHECKING:
        _session: Any
        _active_pid: Optional[int]
        _active_window_id: Optional[int]
        _last_app: Optional[str]
        _session_id: str
        _snapshot_tokens: dict[int, str]
        _snapshot_elements: dict[int, UIElement]
        _invalidated_indices: set[int]
        _write_only_indices: set[int]
        _snapshot_read: Optional[tuple[dict[str, Any], Any]]
        _read_incomplete: bool
        _verified_read: tuple[dict[int, UIElement], tuple[Any, Any], list[dict[str, Any]]]

        def _clear_active_target(self) -> None: ...

        def bring_to_front(self, *, pid: int, window_id: Optional[int] = None) -> ActionResult: ...
        def _action(self, *args: Any, **kwargs: Any) -> ActionResult: ...
        def _changed_refusal(self, name: str, args: dict[str, Any]) -> Optional[ActionResult]: ...
        def _gws_args(self) -> dict[str, Any]: ...
        def _call_capture_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]: ...

    def _target_args(self, action: str, *, need_window: bool = False) -> tuple[Optional[ActionResult], dict[str, Any]]:
        """``(refusal, base args)`` for an input action against the sticky target."""
        if self._active_pid is None or (need_window and self._active_window_id is None):
            return _refuse(action, _NO_TARGET_MSG), {}
        return None, {"pid": self._active_pid, **({"window_id": self._active_window_id} if need_window else {})}

    def _pointer_args(self, tool: str, args: dict[str, Any], variants: Sequence[_Variant],
                      missing_msg: Optional[str]) -> Optional[ActionResult]:
        """Fill *args* from the first supplied addressing variant (element or coordinates) plus ``window_id``; refuse
        when the target has a pid but no window_id yet. No variant -> refuse with *missing_msg* (None = bare window)."""
        for what, extra in variants:
            if extra is not None:
                if self._active_window_id is None:
                    return _refuse(tool, f"No active window_id for {what}.")
                if isinstance(extra, dict):
                    args.update(extra)
                elif callable(extra):
                    args.update(extra())
                args["window_id"] = self._active_window_id
                return None
        return _refuse(tool, missing_msg) if missing_msg else None

    def _gesture_args(self, tool: str, args: dict[str, Any], button: Optional[str],
                      modifiers: Optional[list[str]]) -> Optional[ActionResult]:
        """Add the button and held keys, or refuse. A strict driver rejects the whole action over a property its schema
        lacks, so an implied left button is left out; anything else it cannot do must never arrive as a plain left one."""
        button_norm = (button or "left").lower()
        if button_norm not in {"left", "right", "middle"}:
            return _refuse(tool, f"unknown button {button!r} — expected left, right, middle.")
        wanted: dict[str, Any] = {"button": button_norm} if tool == "click" or button_norm != "left" else {}
        if modifiers:
            wanted["modifier"] = [_KEY_ALIASES.get(m, m) for m in modifiers]
        supports = self._session.supports_input_property
        # Windows' double_click lists `modifier` alone, for parity, and drops it. One that lists `button` too is believed.
        ignored = {"modifier"} if tool == "double_click" and not supports(tool, "button") else set()
        for name, value in wanted.items():
            if tool != "click" and (name in ignored or not supports(tool, name)):
                return _refuse(tool, f"This driver's {tool} cannot use {name} {value!r}. No input was sent.")
        args.update(wanted)
        return None

    def _apply_delivery(self, action: str, args: dict[str, Any], delivery_mode: Optional[str]) -> Optional[ActionResult]:
        """Attach delivery_mode to an input-action args dict. Background is the default and needs no flag.
        Foreground is only sent when the live action schema accepts it; on an older driver we refuse with
        ``foreground_unsupported`` instead of silently downgrading to background (which would land input
        where the model didn't expect).

        Returns an ActionResult to short-circuit on refusal, or None to proceed. See
        NousResearch/hermes-agent#67052 phase B.
        """
        if not delivery_mode or delivery_mode == "background":
            return None
        if delivery_mode != "foreground":
            return _refuse(action, f"unknown delivery_mode {delivery_mode!r} — use background|foreground.",
                           code="bad_delivery_mode")
        if not self._session.supports_input_property(action, "delivery_mode"):
            return _refuse(action, _FOREGROUND_UNSUPPORTED_MSG, code="foreground_unsupported", delivery_mode="foreground")
        args["delivery_mode"] = "foreground"
        return None

    def _run_input_action(self, action: str, args: dict[str, Any], delivery_mode: Optional[str],
                          bring_to_front: bool) -> ActionResult:
        """Apply one delivery rung, optionally focusing via its own tool. ``bring_to_front`` is never an
        input-action property: when requested, the separately approved standalone focus action runs first,
        then the original foreground input runs unchanged. The dispatcher installs the lease fence as
        ``input_fence``; it runs after focus, around the element re-read and right before input."""
        refusal = self._apply_delivery(action, args, delivery_mode)
        if refusal is None and bring_to_front:
            if delivery_mode != "foreground":
                refusal = _refuse(action, "bring_to_front requires delivery_mode='foreground'.",
                                  code="bring_to_front_requires_foreground")
            elif not self._session._has_tool("bring_to_front"):
                refusal = _refuse(action, _BTF_UNSUPPORTED_MSG, code="bring_to_front_unsupported", delivery_mode="foreground")
            elif self._active_pid is None or self._active_window_id is None:
                refusal = _refuse(action, "Capture an exact target before requesting persistent foreground focus.",
                                  code="bring_to_front_target_required", delivery_mode="foreground")
        if refusal is not None:
            return refusal
        fence = getattr(self, "input_fence", None) or (lambda: None)
        if bring_to_front and self._active_pid is not None:
            focused = self.bring_to_front(pid=self._active_pid, window_id=self._active_window_id)
            fence()
            if not focused.ok:
                return focused
        # Verified last, after any focus change (raising a window can relayout it), immediately before input. A drag that
        # must be sent as points carries no token for the driver to check, so it is verified in the background too.
        as_points = "from_element" in args and not self._session.supports_input_property(action, "from_element")
        if as_points and (refusal := self._changed_refusal(action, args)) is not None:
            return refusal
        if delivery_mode == "foreground" or as_points:
            refusal = self._verify_addressed(action, args, fence)
            if refusal is None and as_points:
                refusal = self._place_drag(args)
            if refusal is not None:
                self._clear_active_target()  # the capture no longer describes the window: no index or point survives
                return refusal
        fence()
        result = self._action(action, args)
        if bring_to_front:
            result.meta["foreground_focus"] = {"invoked": True, "tool": "bring_to_front"}
        return result

    def _place_drag(self, args: dict[str, Any]) -> Optional[ActionResult]:
        """Swap both element endpoints for points, only from the re-read that just verified them. Never the caller's
        coordinates: the approval named the elements."""
        if self._read_incomplete:
            return _refuse("drag", "This window has more elements than one read returns, so another control or menu could "
                           "cover either end unseen. No input was sent. Capture again, then drag by visible coordinates.",
                           code="element_not_visible")
        points = [_drag_point(args.pop(k), *self._verified_read) for k in ("from_element", "to_element")]
        for point in points:
            if isinstance(point, str):
                return _refuse("drag", f"{point} No input was sent. Capture again before dragging by visible coordinates.",
                               code="element_not_visible")
        if points[0] == points[1]:
            return _refuse("drag", "Both elements have the same middle, so this would be a click. No input was sent.",
                           code="element_not_visible")
        (args["from_x"], args["from_y"]), (args["to_x"], args["to_y"]) = points
        return None

    def _verify_addressed(self, action: str, args: dict[str, Any], fence: Callable[[], None]) -> Optional[ActionResult]:
        """The one rule for foreground element input: it lands where the capture saw the element, so it only carries
        a token minted by a repeat of the capture's own request for the SAME window, taken behind the lease fence,
        in which every addressed index still shows the role, label and bounds the original capture observed. Any
        addressed index the capture never framed, a failed or foreign read, or a changed row refuses before input.
        The read replaces all tokens. Refresh every still-matching row, not just the action's target,
        so a subsequent background click can still use an unchanged sibling."""
        indices = [args[k] for k in ("element_index", "from_element", "to_element") if isinstance(args.get(k), int)]
        if not indices:
            return None  # coordinate input: pixel grounding, unchanged
        stale = lambda why: _refuse(action, f"{why} No input was sent. Capture again and use the new index.",
                                    code="stale_element")
        captured: dict[int, UIElement] = {}
        for i in indices:
            e = self._snapshot_elements.get(i)
            if e is None:
                return stale(f"Element {i} is not in the capture.")
            if action != "set_value" and (e.bounds[2] <= 0 or e.bounds[3] <= 0):
                # A scrolled-out button uses the driver's object action, not a screen point.
                if action == "click" and e.element_token and self._snapshot_tokens.get(i):
                    return None
                return stale(f"Element {i} has no verifiable position from the capture.")
            captured[i] = e
        # The capture's own request, unchanged: same walk bound, query and timeout budget on every OS, and a
        # screenshot iff the capture took one, so the driver's pixel grounding for a later x/y click still has a
        # real frame (checked below to show the same window geometry the model saw).
        if self._snapshot_read is None:
            return stale(f"Element {indices[0]} has no verifiable position and token from the capture.")
        request, window_bounds = self._snapshot_read
        read = dict(request)
        fence()
        try:
            out = self._call_capture_tool("get_window_state", read)
        except Exception as e:  # health: allow BLE001 -- no input was sent; refuse with the cause class only
            fence()
            return stale(f"Could not re-read the window before {action} ({type(e).__name__}).")
        fence()  # the read can outlast the lease
        sc = out.get("structuredContent") or {}
        legacy = not sc.get("elements") and not any(e.element_token for e in captured.values())
        if any(sc.get(k, read[k] if legacy else None) != read[k] for k in ("pid", "window_id")):
            return stale("The re-read did not describe the captured window.")
        if window_bounds is not None and sc.get("window_bounds") != window_bounds:
            return stale("The window moved or resized since the capture.")
        fresh = {e.index: e for e in _window_elements(out)}
        verified = _matching_rows(self._snapshot_elements, fresh, sc.get("snapshot_id"))
        # A value-only edit permits a revalidated write, never a pointer action by the old label.
        self._write_only_indices.update(i for i, e in verified.items() if self._snapshot_elements[i].label != e.label)
        self._invalidated_indices.update(self._snapshot_elements.keys() - verified.keys())
        for i in captured:
            if i in self._invalidated_indices or (action != "set_value" and i in self._write_only_indices):
                return stale(f"Element {i} moved or changed since the capture.")
        self._snapshot_tokens = {i: e.element_token for i, e in verified.items()
                                 if e.element_token and i not in self._invalidated_indices}
        self._read_incomplete = sc.get("truncated") is True
        self._verified_read = (fresh, (sc.get("screenshot_width"), sc.get("screenshot_height")),
                               [*(sc.get("popups") or ()), *(sc.get("dialogs") or ())])
        return None

    def click(self, *, element: Optional[int] = None, x: Optional[int] = None, y: Optional[int] = None,
              button: str = "left", click_count: int = 1, modifiers: Optional[list[str]] = None,
              delivery_mode: Optional[str] = None, bring_to_front: bool = False,
              from_zoom: bool = False) -> ActionResult:
        refusal, args = self._target_args("click")
        if refusal is not None:
            return refusal
        # Tool is chosen by click_count only; `button` goes through click's enum (the driver rejects unknown
        # buttons). `right_click` / `middle_click` MCP tools are deprecated aliases and never invoked here.
        # Choose tool by click_count only — single-vs-double — and pass the button through to `click`'s
        # `button` enum (Surface 5 of NousResearch/hermes-agent#47072). cua-driver-rs gained an explicit
        # `button: "left"|"right"|"middle"` arg on `click` in trycua/cua#1961 which rejects unknown buttons;
        # before that, `middle` was silently mapped to a left-click via name-routing through `right_click`.
        tool = "double_click" if click_count == 2 else "click"
        if (refusal := self._gesture_args(tool, args, button, modifiers)) is not None:
            return refusal
        refusal = self._pointer_args(tool, args, (
            ("element_index click", {"element_index": element} if element is not None else None),
            ("coordinate click", {"x": x, "y": y} if x is not None and y is not None else None),
        ), "click requires element= or x/y.")
        if refusal is None and from_zoom and element is None:
            if not self._session.supports_input_property(tool, "from_zoom"):  # never read as a window pixel instead
                return _refuse(tool, "This driver cannot click from a zoom image. No input was sent.", code="unsupported_action")
            args["from_zoom"] = True
        return refusal if refusal is not None else self._run_input_action(tool, args, delivery_mode, bring_to_front)

    def _missing_tool(self, name: str) -> Optional[ActionResult]:
        """Refusal when the connected driver lacks *name*. Before tools/list answers, the call itself reports why."""
        if self._session.capabilities_discovered and not self._session._has_tool(name):
            return _refuse(name, f"The connected cua-driver has no {name}.", code="unsupported_action")
        return None

    def clipboard_read(self) -> ActionResult:
        return self._missing_tool("clipboard_read") or self._action("clipboard_read", {"include_text": True})

    def clipboard_write(self, *, text: Optional[str] = None, image_path: Optional[str] = None,
                        file_path: Optional[str] = None) -> ActionResult:
        value = {k: v for k, v in (("text", text), ("image_path", image_path), ("file_path", file_path)) if v is not None}
        return self._missing_tool("clipboard_write") or self._action("clipboard_write", value)

    def zoom(self, region: tuple[float, float, float, float]) -> CaptureResult | ActionResult:
        refusal, args = self._target_args("zoom", need_window=True)
        if refusal := refusal or self._missing_tool("zoom"):
            return refusal
        out = self._session.call_tool("zoom", {**args, **dict(zip(("x1", "y1", "x2", "y2"), region)),
                                               "session": self._session_id})
        image, mime = _image_from_tool_result(out)
        size = out.get("structuredContent") or {}
        if out.get("isError") or not image:
            return _refuse("zoom", str(out.get("data") or "The driver returned no image."), code=size.get("code"))
        return CaptureResult(mode="vision", width=int(size.get("width") or 0), height=int(size.get("height") or 0),
                             png_b64=image, image_mime_type=mime, app=self._last_app or "", png_bytes_len=len(image) * 3 // 4,
                             note="closer crop of the region plus a 20% margin; to click a point in it, pass that point "
                                  "of THIS image as coordinate with from_zoom=true")

    def invoke_menu(self, path: list[str], *, delivery_mode: Optional[str] = None,
                    bring_to_front: bool = False) -> ActionResult:
        refusal, args = self._target_args("invoke_menu", need_window=True)
        if refusal := refusal or self._missing_tool("invoke_menu"):
            return refusal
        result = self._run_input_action("invoke_menu", {**args, "path": path}, delivery_mode, bring_to_front)
        if not result.code and isinstance(detail := result.meta.get("refusal"), dict):
            result.code = detail.get("code")  # menu_path_unavailable: no such item, so no other rung can reach it
        return result

    def _gesture_supported(self, name: str, *fields: str) -> bool:
        return self._session._has_tool(name) and all(
            self._session.supports_input_property(name, field) for field in (*fields, "session"))

    def move_cursor(self, x: int, y: int) -> ActionResult:
        """Hover through the driver's synthetic window pointer, never its desktop pointer."""
        refusal, target = self._target_args("move_cursor", need_window=True)
        if refusal is not None:
            return refusal
        window = {"kind": "window", **target}
        if not (self._gesture_supported("move_cursor", "target", "x", "y")
                and self._session.supports_input_value("move_cursor", "target", window)):
            return _refuse("move_cursor", "Window hover unavailable.", code="hover_unavailable")
        result = self._action("move_cursor", {"target": window, "x": x, "y": y})
        if result.meta.get("hover_delivered") is False:
            result.ok = False
            result.code = result.code or "hover_unavailable"
        return result

    def drag_path(self, path: list[list[int]], fence: Callable[[], None]) -> ActionResult:
        """Hold once across validated window pixels. The caller owns approval and the live focus fence."""
        refusal, target = self._target_args("drag_path", need_window=True)
        if refusal is not None:
            return refusal
        if len(path) < 2:
            return _refuse("drag_path", "A held path requires at least two points.")
        if not (self._gesture_supported("mouse_button_down", *target, "x", "y")
                and self._gesture_supported("mouse_drag", *target, "x", "y", "steps", "duration_ms")
                and self._gesture_supported("mouse_button_up", *target)):
            return _refuse("drag_path", "Window-scoped held drag unavailable.", code="drag_path_unsupported")
        x, y = path[0]
        fence()
        try:
            result = self._action("mouse_button_down", dict(target, x=x, y=y))
            for x, y in path[1:]:
                if not result.ok or result.effect == "suspected_noop":
                    break
                fence()
                result = self._action("mouse_drag", dict(target, x=x, y=y, steps=1, duration_ms=6))
        finally:
            # Never consult the current target or require a passing fence to release the original hold.
            released = self._action("mouse_button_up", target)
        if not result.ok or result.effect == "suspected_noop":
            # A refused down often means up reports "nothing held". Preserve the actionable cause.
            if not released.ok or released.effect == "suspected_noop":
                result.meta["release_error"] = released.message or released.code
            return result
        if not released.ok or released.effect == "suspected_noop":
            return released
        released.action = "drag_path"
        return released

    def drag(self, *, from_element: Optional[int] = None, to_element: Optional[int] = None,
             from_xy: Optional[tuple[int, int]] = None, to_xy: Optional[tuple[int, int]] = None,
             button: str = "left", modifiers: Optional[list[str]] = None,
             delivery_mode: Optional[str] = None, bring_to_front: bool = False) -> ActionResult:
        refusal, args = self._target_args("drag")
        if refusal is None:
            refusal = self._gesture_args("drag", args, button, modifiers)
        if refusal is None:
            refusal = self._pointer_args("drag", args, (
                ("element-based drag", {"from_element": from_element, "to_element": to_element}
                 if from_element is not None and to_element is not None else None),
                ("coordinate drag", {"from_x": int(from_xy[0]), "from_y": int(from_xy[1]),
                                     "to_x": int(to_xy[0]), "to_y": int(to_xy[1])}
                 if from_xy is not None and to_xy is not None else None),
            ), "drag requires from_element/to_element or from_coordinate/to_coordinate.")
        return refusal if refusal is not None else self._run_input_action("drag", args, delivery_mode, bring_to_front)

    def scroll(self, *, direction: str, amount: int = 3, element: Optional[int] = None,
               x: Optional[int] = None, y: Optional[int] = None, modifiers: Optional[list[str]] = None,
               delivery_mode: Optional[str] = None, bring_to_front: bool = False) -> ActionResult:
        refusal, args = self._target_args("scroll")
        if refusal is not None:
            return refusal
        args.update(direction=direction, amount=max(1, min(50, amount)))
        # An element without a known window_id is not an addressing form here; scrolling then falls through
        # to the coordinate form or the bare window. Some driver schemas reject x/y on scroll: only send
        # coordinates when the driver advertises support; otherwise it scrolls the targeted window
        # (window_id is still sent for routing).
        xy = lambda: ({"x": x, "y": y}
                      if self._session.supports_capability("input.scroll.coordinates", tool="scroll") else {})
        refusal = self._pointer_args("scroll", args, (
            ("element scroll", {"element_index": element}
             if element is not None and self._active_window_id is not None else None),
            ("coordinate scroll", xy if x is not None and y is not None else None),
        ), None)
        return refusal if refusal is not None else self._run_input_action("scroll", args, delivery_mode, bring_to_front)

    def type_text(self, text: str, *, delivery_mode: Optional[str] = None, bring_to_front: bool = False) -> ActionResult:
        refusal, args = self._target_args("type_text", need_window=True)
        if refusal is None and self._session.supports_input_property("type_text", "literal"):
            args["literal"] = True  # preserve the exact approved text, including markup
        return refusal if refusal is not None else self._run_input_action("type_text", {**args, "text": text},
                                                                          delivery_mode, bring_to_front)

    def key(self, keys: str, *, delivery_mode: Optional[str] = None, bring_to_front: bool = False) -> ActionResult:
        refusal, args = self._target_args("key", need_window=True)
        if refusal is not None:
            return refusal
        key_name, modifiers = _parse_key_combo(keys)
        if not key_name:
            return _refuse("key", f"Could not parse key from '{keys}'.")
        if modifiers:  # hotkey requires at least one modifier + one key
            return self._run_input_action("hotkey", {**args, "keys": modifiers + [key_name]}, delivery_mode, bring_to_front)
        return self._run_input_action("press_key", {**args, "key": key_name}, delivery_mode, bring_to_front)

    def set_value(self, value: str, element: Optional[int] = None) -> ActionResult:
        """Set a value on an element. Handles AXPopUpButton selects natively."""
        refusal, args = self._target_args("set_value", need_window=True)
        if refusal is not None:
            return refusal
        if element is None:
            return _refuse("set_value", "set_value requires element= (element index).")
        args["element_index"] = element
        fence = getattr(self, "input_fence", None) or (lambda: None)
        if self._snapshot_read is not None:
            if refusal := self._verify_addressed("set_value", args, fence):
                self._clear_active_target()
                return refusal
        fence()
        return self._action("set_value", {**args, "value": value})
