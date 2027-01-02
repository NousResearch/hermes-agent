"""Native AX-only projections and read-only change reports for exact windows."""

import sys
from dataclasses import dataclass
from typing import Any

from tools.computer_use.backend import CaptureResult, UIElement
from tools.computer_use.cua_backend_parse import _parse_elements_from_structured, _positive_int


@dataclass(frozen=True)
class AXRead:
    """A since read never arms actions, even when the driver falls back to a full result."""

    snapshot_id: str
    status: str
    counts: dict[str, int]
    capture: CaptureResult | None = None

    def ancestors(self, index: int) -> list[UIElement]:
        """Nearest first. Native IDs are sparse and can arrive out of order; depth is not a link."""
        rows = {e.index: e for e in self.capture.elements} if self.capture else {}
        seen = {index}
        chain = []
        while index in rows:
            parent = rows[index].attributes.get("parent_index")
            if parent is None:
                break
            if parent not in rows or parent in seen:
                raise ValueError("Incomplete or cyclic accessibility hierarchy")
            chain.append(rows[parent])
            seen.add(parent)
            index = parent
        return chain


def parse_read(sc: dict[str, Any], args: dict[str, Any]) -> AXRead:
    """Never reconstruct tokens or parse reindex instructions from untrusted tree_diff text."""
    if any(sc.get(k) != args[k] for k in ("pid", "window_id")):
        raise ValueError("AX response does not match the requested window")
    snapshot = sc.get("snapshot_id")
    if not isinstance(snapshot, str) or not snapshot or snapshot == args.get("since"):
        raise ValueError("No fresh AX snapshot")
    # The Mac driver reports false even for a full walk. Only an unfiltered,
    # non-diff response can prove coverage by the row and token checks below.
    mac_full = (sys.platform == "darwin" and sc.get("elements_complete") is False
                and "query" not in args and "since" not in args and "filtered_element_count" not in sc
                and sc.get("element_count") == sc.get("total_element_count"))
    if sc.get("truncated") is not False or not (sc.get("elements_complete") is True or mac_full):
        raise ValueError("Incomplete AX walk; narrow the query or capture again")
    if "since" in args:
        status = sc.get("since_status")
        if (not isinstance(status, str) or not status
                or (args["since"] != "latest" and sc.get("since") != args["since"])):
            raise ValueError("Missing or mismatched AX change status")
        counts = sc.get("diff_counts") or {}
        return AXRead(snapshot, status, {k: counts[k] for k in ("added", "changed", "removed")
                                         if type(counts.get(k)) is int})
    rows = sc.get("elements")
    if (not isinstance(rows, list) or "since_status" in sc or "tree_diff" in sc or "since" in sc
            or ("query" not in args and len(rows) != sc.get("total_element_count"))):
        raise ValueError("Expected a fresh structured AX projection")
    elements = _parse_elements_from_structured(rows)
    if (len(elements) != len(rows) or len(rows) != sc.get("returned_element_count")
            or len({e.index for e in elements}) != len(rows)
            or any(type(e.index) is not int or e.index < 0 or e.element_token != f"{snapshot}:{e.index}"
                   for e in elements)):
        raise ValueError("Invalid or stale AX projection")
    return AXRead(snapshot, "query" if "query" in args else "full", {}, CaptureResult(
        mode="ax", width=_positive_int(sc.get("screenshot_width")) or 0,
        height=_positive_int(sc.get("screenshot_height")) or 0, elements=elements, app=sc.get("app_name") or "",
        window_title=sc.get("window_title") or "", ax_max_elements=args.get("max_elements", 0)))
