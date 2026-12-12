"""computer_use capture: scrolled-out elements and the window-offset hint (#135836)."""

import json


class TestOffscreenElements:
    """#135836: a long page's accessibility tree runs far below the window. Those bounds are not a different
    coordinate space; they must neither be listed as clickable nor turned into a bogus scale factor."""

    # Issue geometry: GNOME Wayland, 1018x757 Brave window at (219, 31) on a 1456x819 screen, page extent to y=2759.
    def _capture(self):
        from tools.computer_use.backend import CaptureResult, UIElement
        elems = [UIElement(index=0, role="frame", label="Brave", bounds=(219, 31, 1018, 757), app="Brave"),
                 UIElement(index=1, role="link", label="Forecast", bounds=(400, 300, 90, 20), app="Brave"),
                 UIElement(index=2, role="paragraph", label="Footer", bounds=(250, 2700, 1000, 59), app="Brave"),
                 UIElement(index=3, role="push button", label="Menu", bounds=(0, 0, 0, 0), app="Brave")]
        return CaptureResult(mode="som", width=1018, height=757, png_b64=None, elements=elems, app="Brave",
                             window_title="Weather", png_bytes_len=0)

    def test_scrolled_out_elements_not_listed(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from tools.computer_use.tool import _capture_response
        out = json.loads(_capture_response(self._capture()))
        assert [e["label"] for e in out["elements"]] == ["Brave", "Forecast", "Menu"]  # unknown bounds kept
        assert out["total_elements"] == 4
        assert "1 element(s) are scrolled out of view" in out["summary"]

    def test_window_sized_frame_gives_offset_not_scale(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        from tools.computer_use.tool import _capture_response
        out = json.loads(_capture_response(self._capture()))
        assert "bounds_scale" not in out  # was ~3.64x before the fix
        assert "top-left is at (219,31)" in out["summary"]
        assert "estimated scale" not in out["summary"]

    def test_no_frame_leaves_list_unchanged(self):
        from tools.computer_use.backend import UIElement
        from tools.computer_use.tool import _onscreen_elements
        elems = [UIElement(index=0, role="link", label="a", bounds=(10, 5000, 10, 10), app="")]
        assert _onscreen_elements(elems) == elems
