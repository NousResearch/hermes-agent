"""Read-only evidence for desktop programs, independent of input delivery."""

import json
from typing import Any

from tools.computer_use import program
from tools.computer_use.backend import CaptureResult, ComputerUseBackend
from tools.computer_use.cua_backend_parse import _positive_int

_MAX_WINDOWS = 32


def missing_observation(payload: dict[str, Any], reason: str, *, ax: bool = False) -> str:
    """Preserve delivery facts, but do not advise reissuing input on a missing observation."""
    mode = " in som or vision mode" if ax else ""
    if payload["verdict"].get("recommended") == "set_value":  # no typed character landed: that advice repeats nothing
        hint = f"Capture the intended window again{mode} for a fresh element index, then use set_value; do not type again."
    else:
        hint = (f"Capture the intended window again{mode} and check the effect before any retry; "
                "do not repeat delivered input.")
        if payload["verdict"]["decision"] == "escalate":
            payload["verdict"]["hint"] = hint
    return json.dumps({**payload, "observation_error": reason, "hint": hint})


def resolve_press(cap: CaptureResult, label: str, role: str | None) -> tuple[int | None, int]:
    """Return a dispatchable index only for one unambiguous token-bearing control."""
    hits = [e for e in cap.elements if e.label == label and (role is None or e.role == role)]
    if (len(hits) != 1 or not hits[0].element_token
            or sum(e.index == hits[0].index for e in cap.elements) != 1):
        return None, len(hits)
    return hits[0].index, 1


def inventory(backend: ComputerUseBackend, keep: dict | None = None, listed: list[dict] | None = None) -> list[dict]:
    """Keep the driver's front-to-back order and exact binding IDs. The cap never drops ``keep``, the bound window.
    ``listed`` reuses rows the caller already read."""
    windows = []
    for row in backend.list_windows() if listed is None else listed:
        pid, wid = _positive_int(row.get("pid")), _positive_int(row.get("window_id"))
        if pid is None or wid is None:
            continue
        if len(windows) >= _MAX_WINDOWS and (not keep or (pid, wid) != (keep["pid"], keep["window_id"])):
            continue
        windows.append({
            "pid": pid, "window_id": wid,
            "app": (row.get("app_name") or row.get("app") or "")[:80],
            "title": (row.get("title") or "")[:160],
        })
    return windows


# The pattern travels as data, never as source. Match in a fresh worker with
# the same memory and wall-time limits as planning, not on the driver thread.
_VERIFY = """
const re = new RegExp(state.pattern, state.flags);
emit(find(re).map(row => row.index));
"""


def _match(row: dict) -> list:
    x, y = row.get("center") or (None, None)
    return [row["index"], row["role"][:32], row["label"][:120], x, y]


def _verify(elements: list[dict], pattern: tuple[str, str]) -> dict:
    if not elements:
        return {"error": "No fresh AX rows"}
    # Use find() itself; report positions, not potentially sparse driver IDs.
    rows = [{"index": i, **{k: e[k] for k in ("role", "label", "description", "value") if k in e}}
            for i, e in enumerate(elements)]
    try:
        _, _, output = program.evaluate(_VERIFY, rows, {"pattern": pattern[0], "flags": pattern[1]})
    except ValueError as exc:
        return {"error": str(exc)[:256]}
    hits = output[0]
    return {"count": len(hits), "matches": [_match(elements[i]) for i in hits[:20]]}


def format_response(response: str | dict, *, windows: list[dict], target: dict | None,
                    report: dict, elements: list[dict],
                    verify_pattern: tuple[str, str] | None = None) -> str | dict:
    """Attach post-action evidence without changing the delivery verdict."""
    capture = json.loads(response) if isinstance(response, str) else response
    if "error" in capture:
        elements = []  # Never verify a previous frame after a failed capture.
    observation = {"windows": windows, "target": target,
                   "ax_note": f"{len(elements)} AX rows; partial, may include hidden controls"}
    if len(windows) >= _MAX_WINDOWS:
        observation["windows_note"] = f"Showing first {_MAX_WINDOWS} windows"
    if verify_pattern is not None:
        observation["verification"] = _verify(elements, verify_pattern)
    if not capture.get("_multimodal"):
        payload = dict(capture)
        if "error" in payload:
            payload["capture_error"] = payload.pop("error")
        return json.dumps({**payload, **observation, **report})

    # The capture summary places scale, spill, screenshot and walk-limit notes
    # before the indexed AX dump. Keep those notes; pixels carry the detail.
    header = capture["text_summary"].partition("\n  #")[0]
    path = capture["meta"].get("screenshot_path")
    if path and path not in header:
        observation["screenshot_path"] = path
    observation["ax_preview"] = [
        [e["index"], e["role"][:32], e["label"][:60]] for e in elements[:8]
    ]
    # Keep every receipt and observation field; whitespace repeats on each model turn.
    receipt = json.dumps(report, separators=(",", ":"))
    snapshot = json.dumps(observation, ensure_ascii=False, separators=(",", ":"))
    text = receipt + "\n\n" + snapshot + "\n" + header
    return {**capture, "action_result": report, "text_summary": text,
            "content": [{"type": "text", "text": text}, *capture["content"][1:]]}
