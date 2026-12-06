"""Bounded capture and idle transport keep preview work separate from input grounding."""
import base64
import io
from types import SimpleNamespace

from PIL import Image

from bots.desktop.native_preview import capture_preview, display_image


def test_preview_bounds_ax_walk_and_compresses_unchanged_frames():
    buf = io.BytesIO()
    Image.new("RGB", (80, 60), "red").save(buf, format="PNG")
    png = base64.b64encode(buf.getvalue()).decode()
    calls = []
    def call(name, args):
        calls.append((name, args))
        return {"images": [png], "structuredContent": {"elements": []}}
    backend = SimpleNamespace(call_tool=call, _session=SimpleNamespace(supports_input_property=lambda *_: False))
    cap = capture_preview(backend, {"pid": 12, "window_id": 34})
    assert calls == [("get_window_state", {"pid": 12, "window_id": 34, "max_elements": 1})]
    assert (cap.width, cap.height) == (80, 60)
    digest, frame = display_image(cap, None, (12, 34, 1))
    assert frame["data_url"].startswith("data:image/jpeg;base64,")
    assert display_image(cap, digest, (12, 34, 1))[1] == {"unchanged": True}
    assert "data_url" in display_image(cap, digest, (12, 34, 2))[1]


def test_display_only_is_capability_probed():
    buf = io.BytesIO()
    Image.new("RGB", (8, 6)).save(buf, format="PNG")
    calls = []
    def call(name, args):
        calls.append(args)
        return {"images": [base64.b64encode(buf.getvalue()).decode()]}
    backend = SimpleNamespace(call_tool=call, _session=SimpleNamespace(supports_input_property=lambda *_: True))
    capture_preview(backend, {"pid": 1, "window_id": 2})
    assert calls[0]["display_only"] is True
    assert calls[0]["include_accessibility_tree"] is False
