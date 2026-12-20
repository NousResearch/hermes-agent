"""Bound on the driver's accessibility-tree walk per capture (``computer_use.ax_max_elements``).

``_DEFAULT_MAX_ELEMENTS`` in ``tool.py`` caps the SURFACED element list; the walk that produces it was
unbounded, so a capture paid for every node in the target's tree before trimming. A bound is pure
latency: the bounded tree is a prefix of the unbounded one, so the elements the model sees are
unchanged. Disabled by 0 (driver default), tuned by config, and read through the real loader.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from tools.computer_use import cua_backend
from tools.computer_use.cua_backend_capture import _CaptureMixin


class _StubCapture(_CaptureMixin):
    """Capture-lane shell: enough state for ``_gws_args``, with an unstarted session."""

    def __init__(self) -> None:
        self._active_pid: Optional[int] = 607
        self._active_window_id: Optional[int] = 382
        self._session_id: Optional[str] = None
        self._last_app = ""
        self._session = cua_backend._CuaDriverSession(cua_backend._AsyncBridge())

    def _resolve_capture_windows(self, mode: str, app: Optional[str], pid: Optional[int],
                                 window_id: Optional[int]) -> list[dict[str, Any]]:
        return [{"app_name": "Finder", "pid": 607, "window_id": 382, "title": "", "z_index": 1,
                 "off_screen": False}]

    def _set_active_target(self, target: dict[str, Any]) -> None:
        self._active_pid, self._active_window_id = target["pid"], target["window_id"]


def _write_config(tmp_path, body: str) -> None:
    """A user config.yaml the backend readers reach through ``load_config`` (not a patched reader)."""
    (tmp_path / "config.yaml").write_text(body, encoding="utf-8")


class TestAxWalkBound:

    def test_configured_value_reaches_the_driver_args(self, tmp_path, monkeypatch):
        """End to end through the loader the backend uses: config.yaml -> get_window_state args."""
        _write_config(tmp_path, "computer_use:\n  ax_max_elements: 350\n")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        assert cua_backend._cua_configured_ax_max_elements() == 350
        stub = _StubCapture()
        assert stub._gws_args()["max_elements"] == 350
        # ... and capture() forwards the bound it actually sent onto the CaptureResult
        monkeypatch.setattr(stub, "_capture_window_state", lambda args: (None, None, [], "", False))
        assert stub.capture("ax").ax_max_elements == 350

    def test_zero_disables_the_bound(self, tmp_path, monkeypatch):
        """0 restores the driver default and must not leak a ``max_elements`` key into the payload."""
        _write_config(tmp_path, "computer_use:\n  ax_max_elements: 0\n")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        assert cua_backend._cua_configured_ax_max_elements() == 0
        assert "max_elements" not in _StubCapture()._gws_args()


def test_search_walk_is_opt_in_and_respects_explicit_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    stub = _StubCapture()
    normal = stub._gws_args()
    assert normal["max_elements"] == 200
    assert stub._gws_args(focused=True)["max_elements"] == 2000
    stub._session._tool_schemas = {"get_window_state": {"properties": {"timeout_ms": {}, "include_screenshot": {}}}}
    focused = stub._gws_args(focused=True)
    assert focused["timeout_ms"] == 8000 and focused["include_screenshot"] is False
    assert stub._gws_args() == normal
    for limit in (135, 0, 200):
        _write_config(tmp_path, f"computer_use:\n  ax_max_elements: {limit}\n")
        assert stub._gws_args(focused=True).get("max_elements") == (limit or None)
    # A torn config edit must not silently widen a recovered explicit 200.
    _write_config(tmp_path, "computer_use: [\n")
    assert stub._gws_args(focused=True)["max_elements"] == 200


def test_search_distinguishes_unavailable_from_no_match(tmp_path, monkeypatch):
    from tools.computer_use.backend import CaptureResult
    from tools.computer_use.tool import _do_capture, _search_response

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for args in ({"query": ""}, {"query": "   "}, {"query": 123}, {"query": "name", "mode": "vision"}):
        assert "error" in json.loads(_do_capture(None, "capture", args))
    reason = "No window: " + "x" * 145 + "; try list_apps"
    for cap in (CaptureResult("ax", 0, 0, window_title=reason), CaptureResult("vision", 4, 4, app="Browser")):
        result = json.loads(_search_response(cap, "name"))
        assert "error" in result and "match_count" not in result
        if not cap.app:
            assert result["error"].endswith("try list_apps")


def test_search_respects_driver_truncation_below_requested_bound(tmp_path, monkeypatch):
    from tools.computer_use.tool import _do_capture

    class Window(_StubCapture):
        def _fetch_or_refetch(self, name, args, *rest):
            assert name == "get_window_state" and args["max_elements"] == 2000
            return {"structuredContent": {"truncated": True, "elements": [
                {"element_index": 701, "role": "AXButton", "label": "Details", "element_token": "s:701"},
            ]}}

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    backend = Window()
    result = json.loads(_do_capture(backend, "capture", {"query": "details"}))
    assert result["elements"][0]["index"] == 701 and backend._snapshot_tokens == {701: "s:701"}
    assert result["walk_truncated"] and result["total_elements"] == 1
    empty = json.loads(_do_capture(backend, "capture", {"query": "unrelated"}))
    assert empty["match_count"] == 0 and empty["walk_truncated"]


def test_search_filters_safe_snapshot_without_renumbering(tmp_path, monkeypatch):
    from agent.redact_secret_sources import publish_secret_source_values
    from tools.computer_use.backend import CaptureResult, UIElement
    from tools.computer_use.tool import _search_response

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    secret = "opaque-probe-value"
    publish_secret_source_values(tmp_path, {"API_KEY": secret})
    try:
        rows = [UIElement(i, "AXButton", "Save") for i in range(110)]
        rows += [UIElement(817, "AXButton", "Straße [1] " + secret, element_token="private-token"),
                 UIElement(901, "AXText", "x" * 120 + "hidden-tail")]
        cap = CaptureResult("ax", 0, 0, elements=rows, ax_max_elements=len(rows))
        result = json.loads(_search_response(cap, "STRASSE [1]"))
        assert result["match_count"] == 1 and result["walk_truncated"]
        assert result["elements"][0]["index"] == 817
        assert secret not in str(result) and "private-token" not in str(result)
        for needle in ("probe-value", "hidden-tail", ".*"):
            assert json.loads(_search_response(cap, needle))["match_count"] == 0
        broad = json.loads(_search_response(cap, "butTon"))
        assert broad["match_count"] == 111
        assert len(broad["elements"]) == 20 and broad["truncated_matches"] == 91
        assert rows[-2].element_token == "private-token" and rows[-2].index == 817
    finally:
        publish_secret_source_values(tmp_path, {})


@pytest.mark.parametrize("inline", [100, 125])
def test_early_walk_truncation_is_not_a_full_tree_or_a_cap(tmp_path, monkeypatch, inline):
    from pathlib import Path

    from tools.computer_use.backend import CaptureResult, UIElement
    from tools.computer_use.tool import _capture_response

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cap = CaptureResult("ax", 800, 600, ax_max_elements=200, ax_truncated=True,
                        elements=[UIElement(i, "Button", f"b{i}") for i in range(125)])
    result = json.loads(_capture_response(cap, max_elements=inline))
    summary = result["summary"]
    assert "accessibility walk truncated" in summary
    assert "capped at" not in summary and "full tree" not in summary and "full element tree" not in summary
    assert result["walk_truncated"] is True
    assert result.get("truncated_elements", 0) == 125 - inline
    if inline < 125:
        spill = json.loads(Path(result["elements_file"]).read_text(encoding="utf-8"))
        assert spill["walk_truncated"] is True and len(spill["elements"]) == 125
    else:
        assert "elements_file" not in result


class TestCappedWalkHint:
    """When the driver's walk stopped at the bound, the spill file is not the full tree — say so."""

    @staticmethod
    def _summary(monkeypatch, n_elements: int, bound: int) -> str:
        from tools.computer_use import tool
        from tools.computer_use.backend import CaptureResult, UIElement
        monkeypatch.setattr(tool, "_spill_elements_to_file", lambda cap: "/tmp/elements.json")
        cap = CaptureResult(mode="ax", width=800, height=600, ax_max_elements=bound,
                            elements=[UIElement(index=i + 1, role="AXButton", label=f"b{i}") for i in range(n_elements)])
        return "\n".join(tool._capture_summary_lines(tool._capture_view(cap, max_elements=5)))

    @pytest.mark.parametrize(("n_elements", "bound", "capped"), [(8, 8, True), (8, 50, False), (8, 0, False)])
    def test_hint_names_a_cap_only_when_the_walk_hit_it(self, monkeypatch, n_elements, bound, capped):
        text = self._summary(monkeypatch, n_elements=n_elements, bound=bound)
        assert ("accessibility walk capped" in text) is capped
        assert ("full element tree with untruncated labels saved to" in text) is not capped
        assert "element tree with untruncated labels saved to" in text
