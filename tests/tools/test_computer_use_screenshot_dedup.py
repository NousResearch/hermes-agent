"""Screenshot dedup — unchanged frames are delivered without their image.

Port of openclaw/openclaw#129924: a capture whose pixels are byte-identical
to the previous capture of the same target in the same session returns text
metadata plus an explicit "screen unchanged" note instead of the multimodal
image block. Changed pixels, changed targets, other sessions, and streak
exhaustion all deliver full pixels again.
"""

import base64
import json
import struct
import zlib

import pytest

import tools.computer_use.tool as cu_tool
from tools.computer_use.backend import CaptureResult, UIElement
from tests.computer_use_fakes import NoopBackend


def _png_b64(seed: int) -> str:
    """A tiny real PNG (so dimension sniffing works) with seed-varied bytes."""
    width = height = 64
    raw = b"".join(
        b"\x00" + bytes(((x + y + seed) % 256) for x in range(width * 3))
        for y in range(height)
    )
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def _cap(seed: int = 1, app: str = "kate", title: str = "notes") -> CaptureResult:
    return CaptureResult(
        mode="som", width=64, height=64, png_b64=_png_b64(seed),
        elements=[], app=app, window_title=title,
    )


@pytest.fixture(autouse=True)
def _fresh_dedup(monkeypatch):
    cu_tool._reset_screenshot_dedup()
    # Keep the aux-vision router out of the way — these tests exercise the
    # multimodal branch directly.
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: False)
    monkeypatch.setattr(cu_tool, "_persist_capture_image", lambda cap: None)
    yield
    cu_tool._reset_screenshot_dedup()


def _is_multimodal(resp) -> bool:
    return isinstance(resp, dict) and resp.get("_multimodal") is True


class TestScreenshotDedup:
    def test_first_capture_delivers_image(self):
        resp = cu_tool._capture_response(_cap(seed=1), session_id="s1")
        assert _is_multimodal(resp)

    def test_identical_second_capture_omits_image(self):
        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        resp = cu_tool._capture_response(_cap(seed=1), session_id="s1")
        assert not _is_multimodal(resp)
        data = json.loads(resp)
        assert data["screen_unchanged"] is True
        assert "screen unchanged" in data["summary"]
        # Text metadata is still complete: the model can keep acting by element index.
        assert data["app"] == "kate" and "elements" in data

    def test_changed_pixels_deliver_image_again(self):
        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        resp = cu_tool._capture_response(_cap(seed=2), session_id="s1")
        assert _is_multimodal(resp)

    def test_different_target_delivers_image(self):
        cu_tool._capture_response(_cap(seed=1, app="kate"), session_id="s1")
        resp = cu_tool._capture_response(_cap(seed=1, app="kcalc"), session_id="s1")
        assert _is_multimodal(resp)

    def test_sessions_do_not_share_dedup_state(self):
        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        resp = cu_tool._capture_response(_cap(seed=1), session_id="s2")
        assert _is_multimodal(resp)

    def test_streak_cap_redelivers_pixels(self):
        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        omitted = 0
        for _ in range(cu_tool._SCREENSHOT_DEDUP_MAX_STREAK):
            resp = cu_tool._capture_response(_cap(seed=1), session_id="s1")
            assert not _is_multimodal(resp)
            omitted += 1
        # Streak exhausted — identical pixels must be re-delivered in full.
        resp = cu_tool._capture_response(_cap(seed=1), session_id="s1")
        assert _is_multimodal(resp)
        assert omitted == cu_tool._SCREENSHOT_DEDUP_MAX_STREAK
        # And the re-delivery resets the streak: next identical capture
        # dedups again.
        resp = cu_tool._capture_response(_cap(seed=1), session_id="s1")
        assert not _is_multimodal(resp)

    def test_no_session_id_never_dedups(self):
        cu_tool._capture_response(_cap(seed=1))
        resp = cu_tool._capture_response(_cap(seed=1))
        assert _is_multimodal(resp)

    def test_change_resets_streak_state(self):
        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        cu_tool._capture_response(_cap(seed=1), session_id="s1")  # omitted
        cu_tool._capture_response(_cap(seed=3), session_id="s1")  # new pixels
        resp = cu_tool._capture_response(_cap(seed=3), session_id="s1")
        assert not _is_multimodal(resp)  # dedups against the NEW frame

    def test_ax_mode_untouched(self):
        cap = CaptureResult(mode="ax", width=64, height=64, png_b64=None,
                            elements=[], app="kate", window_title="notes")
        resp = cu_tool._capture_response(cap, session_id="s1")
        assert not _is_multimodal(resp)
        assert "screen_unchanged" not in json.loads(resp)

    def test_explicit_capture_action_after_input_is_subject_to_dedup(self):
        """The dispatch path (explicit `capture` and `capture_after`) carries the session key; an unchanged
        frame is reported as unchanged rather than re-sent, and the streak cap still forces re-delivery."""
        backend = NoopBackend()
        frame = _cap(seed=1)
        backend.capture = lambda **kw: frame
        first = cu_tool._dispatch(backend, "capture", {"mode": "som"}, session_id="s1")
        assert _is_multimodal(first)
        after_click = cu_tool._dispatch(backend, "click", {"element": 1, "capture_after": True}, session_id="s1")
        assert not _is_multimodal(after_click) and json.loads(after_click)["screen_unchanged"] is True
        assert json.loads(after_click)["ok"] is True  # action payload merged into the text capture
        explicit = cu_tool._dispatch(backend, "capture", {"mode": "som"}, session_id="s1")
        assert not _is_multimodal(explicit)
        assert _is_multimodal(cu_tool._dispatch(backend, "capture", {"mode": "som"}, session_id="s1"))

    def test_release_session_forgets_dedup_state(self):
        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        cu_tool.release_computer_use_session("s1")
        assert _is_multimodal(cu_tool._capture_response(_cap(seed=1), session_id="s1"))

    def test_compaction_boundary_redelivers_pixels(self):
        """The summary may have dropped the frame an "unchanged" note points at, so the first
        capture after compaction must carry the image even when the screen is byte-identical."""
        from agent.compaction.conversation_compression import _reset_read_dedup_caches

        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        assert not _is_multimodal(cu_tool._capture_response(_cap(seed=1), session_id="s1"))
        _reset_read_dedup_caches("task", session_id="s1")
        assert _is_multimodal(cu_tool._capture_response(_cap(seed=1), session_id="s1"))

    def test_unchanged_note_does_not_vouch_for_an_earlier_image(self):
        """Compaction, a resume or an image-less model can drop the earlier frame after this result is written,
        so the note may only claim what this result carries: equal pixels and where a copy of them is."""
        cu_tool._capture_response(_cap(seed=1), session_id="s1")
        summary = json.loads(cu_tool._capture_response(_cap(seed=1), session_id="s1"))["summary"]
        assert "screen unchanged" in summary and "may no longer be in context" in summary
        assert "still shows" not in summary


def test_control_reference_does_not_replace_matching_window_title():
    cap = _cap()
    cap.png_b64 = None
    cap.elements = [UIElement(1, "AXButton", "Save", (1, 2, 8, 9), "kate")]
    cap.window_title = cu_tool._format_elements(cap.elements)[0]
    data = json.loads(cu_tool._capture_response(cap))
    assert f"window={cap.window_title!r}" in data["summary"]
    assert data["summary"].endswith(cap.window_title)


def test_text_capture_lists_each_control_once_without_losing_any(monkeypatch):
    """`elements` is the complete list in a text result; the summary must not repeat its rows. The aux vision
    prompt has no `elements` array, so it keeps them."""
    monkeypatch.setattr(cu_tool, "_should_route_through_aux_vision", lambda: True)
    monkeypatch.setattr(cu_tool, "_spill_elements_to_file", lambda cap: "/spill.json")
    cap = _cap()
    cap.elements = [UIElement(i, "AXButton", f"Item {i}\nline" + "x" * (i * 3), (0, 0, 0, 0) if i == 2 else (i, 1, 9, 9), "kate")
                    for i in range(1, 61)]
    prompts = []
    monkeypatch.setattr(cu_tool, "_route_capture_through_aux_vision", lambda cap, summary, **kw: prompts.append(summary))
    data = json.loads(cu_tool._capture_response(cap, max_elements=50))
    assert data["elements"] == [cu_tool._element_to_dict(e) for e in cap.elements[:50]]
    assert "Item" not in data["summary"] and "#1 " not in data["summary"]
    assert "60 interactable element(s)" in data["summary"] and "/spill.json" in data["summary"]
    assert "truncated to 50 of 60" in data["summary"] and "click by element index" in data["summary"]
    assert "#1 AXButton" in prompts[0] and "#40 AXButton" in prompts[0]
