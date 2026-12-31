"""Desktop image submit path must never block on vision calls (#83291).

The old ``_enrich_with_attached_images`` pre-analyzed every attached image
with the auxiliary vision model *before* the turn was dispatched — serial
blocking calls of 60-90s per large photo, silent failure swallowing, and an
interrupt window that killed the turn with zero API calls. The replacement
``_build_image_ref_message`` only references the image paths so the agent
analyzes them in-loop with ``vision_analyze`` (the same shape as the
``@folder:`` path, which was always fast).
"""

from unittest.mock import patch

import pytest

from tui_gateway.server import _build_image_ref_message


@pytest.fixture()
def img(tmp_path):
    p = tmp_path / "photo.jpg"
    p.write_bytes(b"\xff\xd8\xff fake jpeg")
    return p


def test_never_calls_vision_on_submit_path(img):
    """The whole point of the fix: zero vision traffic before dispatch."""

    def _boom(*a, **k):  # pragma: no cover - must never run
        raise AssertionError("submit path called the vision tool")

    with patch("tools.vision_tools.vision_analyze_tool", _boom):
        out = _build_image_ref_message("what is this?", [str(img)])

    assert "what is this?" in out
    assert str(img) in out
    assert "vision_analyze" in out


def test_every_attached_image_is_referenced(tmp_path):
    paths = []
    for i in range(20):
        p = tmp_path / f"img{i}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n fake")
        paths.append(str(p))

    out = _build_image_ref_message("caption", paths)

    for p in paths:
        assert p in out


def test_missing_paths_skipped(tmp_path, img):
    gone = tmp_path / "nope.png"
    out = _build_image_ref_message("hi", [str(gone), str(img)])
    assert str(gone) not in out
    assert str(img) in out


def test_images_alone_never_become_a_question(tmp_path, img):
    """#82847: a captionless image, readable or gone, is reported as attached and asks nothing."""
    assert "?" not in _build_image_ref_message("", [str(img)])
    missing = _build_image_ref_message("", [str(tmp_path / "nope.png")])
    assert "could not be found" in missing and "?" not in missing


def test_desktop_route_turn_images_sends_native_parts_for_opus(tmp_path):
    """HADESK-6: Desktop/TUI attached images on Opus must attach natively rather than falling
    back to _build_image_ref_message / vision_analyze, even with a cold models.dev cache."""
    import base64
    from types import SimpleNamespace
    import tui_gateway.server as tui_server

    _route_turn_images = tui_server._route_turn_images  # type: ignore[attr-defined]

    png = tmp_path / "paste.png"
    png.write_bytes(base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="
    ))
    for provider, model in (
        ("anthropic", "claude-opus-4-8"),
        ("anthropic", "claude-opus-4-8-fast"),
        ("claude-oauth", "claude-opus-4-8"),
        ("bedrock", "us.anthropic.claude-opus-4-6-v1"),
        ("vertex", "claude-opus-4-8@default"),
    ):
        agent = SimpleNamespace(provider=provider, model=model, requested_provider="", api_mode="anthropic_messages")
        with patch("agent.models_dev.fetch_models_dev", return_value={}), \
             patch("hermes_cli.config.load_config", return_value={}):
            routed = _route_turn_images(agent, "what does this say", [str(png)])
        assert isinstance(routed, list), f"{provider}/{model} fell back to text: {routed!r}"
        assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in routed)
        assert not any("vision_analyze" in str(p.get("text", "")) for p in routed if isinstance(p, dict))
