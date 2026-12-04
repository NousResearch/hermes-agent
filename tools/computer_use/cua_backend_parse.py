"""Pure parsing helpers for the cua-driver backend: MCP result flattening, ``list_windows`` /
``get_window_state`` payload normalisation, key combos. No I/O, no module state — every function
depends only on its inputs, so the MCP and CLI transports share them safely."""

from __future__ import annotations

import contextlib
import json
import re
from typing import Any, Optional

from agent.image_eviction_policy import image_dimensions_from_bytes
from tools.computer_use.backend import ActionResult, UIElement

# Linux/X11 surfaces GNOME Shell / desktop backdrop windows ahead of real app windows with no useful z-order; they
# are targetable but capture as empty, so default capture skips them.
_NON_APP_WINDOW_TITLE_PREFIXES = ("@!", "Desktop", "gnome-shell", "GNOME Shell")  # "@!" = GNOME helpers

_ELEMENT_LINE_RE = re.compile(
    r'^\s*(?:-\s+)?\[(\d+)\]\s+(\w+)'
    r'(?:'
      r'\s*=\s*"([^"]*)"'              # = "value"
      r'|\s+"([^"]*)"'                 # "value"
      r'|\s+\((?!\d+\))([^)]*)\)'      # (value) but not a pure-digit (order) number
    r')?'
    r'(?:\s+(?:\(\d+\)\s+)?id=([^\s\[\]]+))?',  # optional id=value (after an optional (order))
    re.MULTILINE,
)
"""get_window_state AX-tree markdown line: ``[N] AXRole`` + label in one of four forms (``= "value"``, ``"quoted"``,
``(paren)``, ``id=Label`` optionally after an ``(order)`` number). A parenthesised pure-digit group is an ORDER
index, not a label, and is excluded so the id= label wins. Group 1 index, group 2 role, groups 3-6 the label."""

def _mcp_field(obj, snake: str, camel: str, default=None):
    """Read an MCP model field across the 1.x -> 2.x rename: mcp 2.0 exposes snake_case attributes and keeps
    camelCase only as a serialization alias, so ``getattr(result, "isError", False)`` is False for every 2.x result
    and a denied call looks like success. Deliberately duplicated from ``tools.mcp.client.mcp_field`` so computer_use
    never loads the much larger config-driven MCP client module."""
    return getattr(obj, snake, getattr(obj, camel, default))

def _action_result_from(name: str, ok: bool, message: str, meta: dict[str, Any],
                        structured: dict[str, Any], *, requested_delivery: Optional[str] = None) -> ActionResult:
    """Build an ActionResult, lifting cua-driver's structured verdict. structuredContent is canonical, the flattened
    ``meta`` copy the fallback. Every structured field is additive: a driver that omits one leaves the attribute
    ``None`` so old drivers see unchanged behavior.

    See the action response shape in cua-driver's mcp-tool-notes and NousResearch/hermes-agent#67052.
    """
    sc = structured if isinstance(structured, dict) else {}

    def _raw(key: str) -> Any:
        return sc.get(key) if key in sc else meta.get(key)

    def _typed(value: Any, typ) -> Any:
        return value if isinstance(value, typ) else None

    return ActionResult(
        ok=ok, action=name, message=message, meta=meta,
        verified=_typed(_raw("verified"), bool), effect=_typed(_raw("effect"), str),
        escalation=_typed(_raw("escalation"), dict), path=_typed(_raw("path"), str),
        degraded=_typed(_raw("degraded"), bool),
        # What we asked for; the driver's `path` records the rung that ran.
        delivery_mode=_typed(requested_delivery, str),
        # Refusal/limitation code — drivers spell it "code" or "reason_code".
        code=_typed(_raw("code") or _raw("reason_code"), str),
    )

def _z_index_uninformative(windows: list[dict[str, Any]]) -> bool:
    """True when every window shares the same z_index (common on Linux/X11)."""
    return len({w.get("z_index", 0) for w in windows}) <= 1

def _parse_xprop_net_active_window(stdout: str) -> Optional[int]:
    """Parse ``xprop -root _NET_ACTIVE_WINDOW`` stdout into a window id: the ``window id # 0x...`` form, falling
    back to the first hex token."""
    text = stdout or ""
    match = re.search(r"window id # (0x[0-9a-fA-F]+)", text) or re.search(r"(0x[0-9a-fA-F]+)", text)
    return int(match.group(1), 16) if match else None

def _is_real_app_window(w: dict[str, Any]) -> bool:
    """Return False for desktop/shell helper windows that capture as empty."""
    title = w.get("title", "")
    return not any(title.startswith(p) or title.lower().startswith(p.lower()) for p in _NON_APP_WINDOW_TITLE_PREFIXES)

def _parse_elements_from_tree(markdown: str) -> list[UIElement]:
    """Parse UIElements from get_window_state AX-tree markdown — last-resort fallback for drivers without
    ``structuredContent.elements``. Bounds are always ``(0, 0, 0, 0)`` (the markdown carries none), fine for
    element-index clicks since the driver resolves the frame.

    Last-resort fallback for cua-driver builds that don't carry the canonical ``structuredContent.elements``
    array (see ``_parse_elements_from_structured`` — Surface 2 of #47072 prefers that path).
    """
    return [
        # groups 3-6: value / quoted / paren / id= label (first non-None wins)
        UIElement(index=int(m.group(1)), role=m.group(2),
                  label=m.group(3) or m.group(4) or m.group(5) or m.group(6) or "", bounds=(0, 0, 0, 0))
        for m in _ELEMENT_LINE_RE.finditer(markdown)
    ]

def _parse_elements_from_structured(raw_elements: list[dict[str, Any]]) -> list[UIElement]:
    """Read the canonical ``structuredContent.elements`` array: ``element_index``, ``role``, ``label`` and, when
    AT-SPI / AXFrame returned usable bounds, ``frame`` ``{x, y, w, h}`` — so real pixel bounds survive (the
    markdown path loses them). Malformed entries are skipped.

    Surface 2 of NousResearch/hermes-agent#47072: read the canonical ``structuredContent.elements`` array
    cua-driver-rs emits on every ``get_window_state`` response (trycua/cua#1961).
    """
    elements: list[UIElement] = []
    for raw in raw_elements:
        idx = raw.get("element_index") if isinstance(raw, dict) else None
        if not isinstance(idx, int):
            continue
        role, label, frame, token = (raw.get(k) for k in ("role", "label", "frame", "element_token"))
        bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
        with contextlib.suppress(TypeError, ValueError):
            if isinstance(frame, dict) and frame:
                bounds = tuple(int(frame.get(k, 0)) for k in ("x", "y", "w", "h"))  # type: ignore[assignment]
        elements.append(UIElement(
            index=idx, role=role if isinstance(role, str) else "", label=label if isinstance(label, str) else "",
            bounds=bounds,
            # Opaque `s{snapshot_hex}:{index}` token — the driver owns parse + LRU semantics.
            element_token=token if isinstance(token, str) and token else None,
        ))
    return elements

def _image_dimensions_from_bytes(raw: bytes) -> tuple[int, int]:
    """Best-effort PNG/JPEG dimension sniff; ``(0, 0)`` when unreadable or non-positive."""
    dims = image_dimensions_from_bytes(raw)
    return dims if dims and dims[0] > 0 and dims[1] > 0 else (0, 0)

def _split_tree_text(full_text: str) -> tuple[str, str]:
    """Split get_window_state text into (summary_line, tree_markdown)."""
    summary, _, tree = full_text.partition("\n")
    return summary, tree

# Canonical names the driver hotkey list can carry. Aliases collapse before the
# membership check so "windows"/"super"/"meta" are the same modifier as "win"
# (the name the safety block already uses) and are never thrown away.
_MODIFIER_NAMES = frozenset({"cmd", "shift", "option", "ctrl", "fn", "win"})
_KEY_ALIASES = {
    "command": "cmd", "alt": "option", "control": "ctrl",
    "windows": "win", "super": "win", "meta": "win",
}

def _combo_parts(keys: str) -> list[str]:
    """Split a combo on ``+`` and on ``-`` used as a separator.

    A ``-`` token is the minus key (``cmd+-``), not another separator. Hyphenated
    modifier chains (``ctrl-alt-delete``) still split, so the safety block and
    the driver see the same keys.
    """
    parts: list[str] = []
    for plus_part in keys.split("+"):
        token = plus_part.strip()
        if token == "-":
            parts.append("-")
        elif "-" in token:
            parts.extend(piece for piece in (p.strip() for p in token.split("-")) if piece)
        elif token:
            parts.append(token)
    return parts

def _normalize_key_part(part: str) -> str:
    if part == "-":
        return part
    lowered = part.lower()
    return _KEY_ALIASES.get(lowered, lowered)

def _parse_key_combo(keys: str) -> tuple[Optional[str], list[str]]:
    """Parse 'cmd+s' / 'ctrl-alt-t' / 'cmd+-' / 'win+d' into (key, modifiers).

    Every part but the last must be a known modifier. An unknown one fails the
    parse (the caller refuses) instead of being dropped while the bare key is
    reported as a success. A lone modifier is not a key.
    """
    parts = _combo_parts(keys)
    if not parts:
        return None, []
    modifiers: list[str] = []
    for part in parts[:-1]:
        normalized = _normalize_key_part(part)
        if normalized not in _MODIFIER_NAMES:
            return None, []
        modifiers.append(normalized)
    key = _normalize_key_part(parts[-1])
    if key in _MODIFIER_NAMES:
        return None, []
    return key, modifiers

def _tool_envelope(data: Any, images: list[str], structured: Any, is_error: bool,
                   image_mime_types: Optional[list[str]] = None) -> dict[str, Any]:
    """The normalised tool-result dict every transport emits: ``{data, images, [image_mime_types,] structuredContent,
    isError}``. ``image_mime_types`` is only present when the transport can report it (MCP image parts)."""
    out: dict[str, Any] = {"data": data, "images": images}
    if image_mime_types is not None:
        out["image_mime_types"] = image_mime_types
    out["structuredContent"], out["isError"] = structured, is_error
    return out

def _extract_tool_result(mcp_result: Any) -> dict[str, Any]:
    """Flatten an mcp CallToolResult into ``{data, images, image_mime_types, structuredContent, isError}``. ``data``
    is the joined text parts (parsed as JSON when it looks like JSON); ``image_mime_types`` is parallel to
    ``images`` with ``""`` where the part carried no mimeType (older drivers — callers then sniff the base64 prefix).

    `image_mime_types` is the explicit `mimeType` cua-driver emits on every image part as of trycua/cua#1961
    (Surface 7 of NousResearch/hermes-agent#47072). Each entry corresponds index-for-index with `images`; an
    empty string entry signals the part carried no mimeType (older cua-driver build), and the caller should
    fall back to base64-prefix sniffing.
    """
    data: Any = None
    images: list[str] = []
    image_mime_types: list[str] = []
    text_chunks: list[str] = []
    for part in getattr(mcp_result, "content", []) or []:
        ptype = getattr(part, "type", None)
        if ptype == "text":
            text_chunks.append(getattr(part, "text", "") or "")
        elif ptype == "image" and getattr(part, "data", None):
            images.append(part.data)
            image_mime_types.append(_mcp_field(part, "mime_type", "mimeType") or "")
    if text_chunks:
        joined = "\n".join(t for t in text_chunks if t)
        try:
            data = json.loads(joined) if joined.strip().startswith(("{", "[")) else joined
        except json.JSONDecodeError:
            data = joined
    return _tool_envelope(
        data, images, _mcp_field(mcp_result, "structured_content", "structuredContent") or None,
        # Identity, not truthiness: mocks/proxies synthesize truthy attributes.
        _mcp_field(mcp_result, "is_error", "isError", False) is True, image_mime_types)

def _image_from_tool_result(out: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Pull ``(b64, mime_type)`` out of a flattened tool result. cua-driver delivers screenshots as an MCP ``image``
    part (``out["images"]``) or as ``screenshot_png_b64`` in structuredContent (newer builds, CLI transport);
    checking both keeps capture() robust to the driver moving it."""
    images = out.get("images") or []
    if images and images[0]:
        mimes = out.get("image_mime_types") or []
        return images[0], (mimes[0] if mimes and mimes[0] else None)
    structured = out.get("structuredContent") or {}
    b64 = structured.get("screenshot_png_b64") or structured.get("png_b64")
    if b64:
        return b64, (structured.get("screenshot_mime_type") or structured.get("mime_type") or None)
    return None, None

def _int_or_none(value: Any) -> Optional[int]:
    """``int(value)`` for int/numeric-str inputs; None for bools, other types and malformed strings."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        return int(value)
    except ValueError:
        return None

def _finite_int(value: Any) -> Optional[int]:
    """Nearest int for a finite number. Bools are not numbers here."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return int(round(value))
    return _int_or_none(value) if isinstance(value, str) else None

def _mapped_int(raw: dict[str, Any], *keys: str) -> Optional[int]:
    for key in keys:
        if key not in raw:
            continue
        parsed = _finite_int(raw[key])
        if parsed is not None:
            return parsed
    return None

def _screen_rect(raw: Any) -> Optional[tuple[int, int, int, int]]:
    """``{x,y,width,height}`` or ``{x,y,w,h}`` → ``(x, y, w, h)``.

    x/y may be negative (a window on a display left of the origin). A missing
    or non-positive size is not a frame the drag converter can use.
    """
    if not isinstance(raw, dict):
        return None
    x, y = _mapped_int(raw, "x"), _mapped_int(raw, "y")
    w, h = _mapped_int(raw, "width", "w"), _mapped_int(raw, "height", "h")
    if None in (x, y, w, h) or w <= 0 or h <= 0:
        return None
    return (x, y, w, h)

def _screenshot_size(structured: Any) -> Optional[tuple[int, int]]:
    """Delivered screenshot ``(width, height)`` from a get_window_state payload."""
    if not isinstance(structured, dict):
        return None
    width, height = _positive_int(structured.get("screenshot_width")), _positive_int(structured.get("screenshot_height"))
    if width is None or height is None:
        return None
    return (width, height)

def _window_local_point(center: tuple[int, int], frame: Optional[tuple[int, int, int, int]],
                        shot: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
    """Screen point → window-local screenshot pixels, or None without a frame.

    Element frames are screen rectangles. ``drag`` from_x/from_y are offsets
    from the window screenshot's top-left; the driver adds the window origin
    again, so a raw screen centre misses by that origin. ``shot`` is the
    delivered image size: dividing by the window size maps a screen point onto
    that image (Retina and a downscaled capture included).
    """
    if frame is None:
        return None
    origin_x, origin_y, width, height = frame
    scale_x = scale_y = 1.0
    if shot is not None and width > 0 and height > 0 and shot[0] > 0 and shot[1] > 0:
        scale_x, scale_y = shot[0] / width, shot[1] / height
    return (int(round((center[0] - origin_x) * scale_x)), int(round((center[1] - origin_y) * scale_y)))

def _positive_int(value: Any) -> Optional[int]:
    """Return a positive integer, rejecting booleans and malformed values."""
    parsed = _int_or_none(value)
    return parsed if parsed is not None and parsed > 0 else None

def _is_placeholder_id(value: Any) -> bool:
    """True when *value* is a schema-filler id (``0`` / negative) rather than a target: some providers zero-fill
    every optional integer, and treating that as targeting would drop the caller's ``app=``. Non-numeric values
    are NOT placeholders — they still reach validation."""
    parsed = _int_or_none(value)
    return parsed is not None and parsed <= 0

def _ingest_windows(raw_windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalise cua-driver ``list_windows`` entries, dropping unusable ones. Every downstream call needs integer
    ``pid`` and ``window_id``; on X11 the PID comes from the optional ``_NET_WM_PID`` property, so root/panel/popup
    windows report ``pid: null`` — skip those instead of aborting the enumeration. ``z_index``: higher = closer to
    front; Wayland's null (undefined stacking) sorts lowest so real windows stay above the desktop."""
    windows: list[dict[str, Any]] = []
    for w in raw_windows:
        if not isinstance(w, dict):  # untrusted compatibility envelopes
            continue
        pid_int, window_id_int = _positive_int(w.get("pid")), _positive_int(w.get("window_id"))
        if pid_int is None or window_id_int is None:
            continue
        z_raw, app_name, title = w.get("z_index"), w.get("app_name", ""), w.get("title", "")
        record = {
            "app_name": app_name if isinstance(app_name, str) else "",
            "pid": pid_int,
            "window_id": window_id_int,
            # Only explicit False means off-screen; null (Linux 0.6.x) means unknown.
            "off_screen": w.get("is_on_screen") is False,
            "title": title if isinstance(title, str) else "",
            "z_index": z_raw if isinstance(z_raw, (int, float)) and not isinstance(z_raw, bool) else 0,
        }
        if (bounds := _screen_rect(w.get("bounds"))) is not None:
            record["bounds"] = bounds
        windows.append(record)
    return windows

def _windows_from_tool_result(out: dict[str, Any]) -> list[dict[str, Any]]:
    """Return list_windows payloads across cua-driver result shapes: structuredContent.windows, then ``windows`` /
    ``_legacy_windows`` in the text payload, then on the envelope itself."""
    candidates = ((out.get("structuredContent"), ("windows",)),
                  (out.get("data"), ("windows", "_legacy_windows")),
                  (out, ("windows", "_legacy_windows")))
    for container, keys in candidates:
        if isinstance(container, dict):
            for key in keys:
                value = container.get(key)
                if isinstance(value, list) and value:
                    return value
    return []

def _apps_from_windows(windows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    apps: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for summary in _ingest_windows(windows):
        name, key = summary["app_name"], (summary["app_name"], summary["pid"])
        if name and key not in seen:
            seen.add(key)
            apps.append({"name": name, "pid": summary["pid"]})
    return apps
