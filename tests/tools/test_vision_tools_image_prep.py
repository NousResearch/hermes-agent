"""Unit tests for tools.vision_tools_image_prep._validate_raster_image_decodable."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import struct
import sys
import zlib

import pytest

from tools.vision_tools_image_prep import _validate_raster_image_decodable

_TINY_PNG = base64.b64decode(
    b"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
# Valid PNG signature + IHDR truncated mid-stream; shared by decode-error and no-Pillow tests.
_TRUNCATED_PNG = _TINY_PNG[:-22]
_DECODE_ERROR_PREFIX = "Image could not be fully decoded: "


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    payload = chunk_type + data
    return (
        struct.pack(">I", len(data))
        + payload
        + struct.pack(">I", zlib.crc32(payload) & 0xFFFFFFFF)
    )


def _corrupt_idat_png_bytes() -> bytes:
    """Return a PNG with valid CRCs whose IDAT payload is invalid zlib data."""
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1, 8-bit RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", b"not-valid-zlib")
        + _png_chunk(b"IEND", b"")
    )


def _animated_gif_bytes(
    colors: tuple[str, ...], *, size: tuple[int, int] = (4, 4)
) -> bytes:
    """Encode distinct-color GIF frames (Pillow deduplicates identical frames)."""
    from PIL import Image

    frames = [Image.new("RGB", size, color) for color in colors]
    encoded = BytesIO()
    frames[0].save(
        encoded,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    return encoded.getvalue()


def _track_validated_frame_loads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record 1-based frame numbers whose ``load()`` method is invoked."""
    from PIL import ImageSequence

    loaded_frames: list[int] = []
    real_iterator = ImageSequence.Iterator

    class TrackedFrame:
        def __init__(self, frame, frame_number: int) -> None:
            self.frame = frame
            self.frame_number = frame_number
            self.width = frame.width
            self.height = frame.height

        def load(self):
            loaded_frames.append(self.frame_number)
            return self.frame.load()

    def tracking_iterator(image):
        for frame_number, frame in enumerate(real_iterator(image), start=1):
            yield TrackedFrame(frame, frame_number)

    monkeypatch.setattr(ImageSequence, "Iterator", tracking_iterator)
    return loaded_frames


def test_valid_png_returns_none(tmp_path: Path) -> None:
    pytest.importorskip("PIL.Image", reason="Pillow is required for full raster decode validation")
    image_path = tmp_path / "valid.png"
    image_path.write_bytes(_TINY_PNG)

    assert _validate_raster_image_decodable(image_path) is None


def test_truncated_png_returns_decode_error(tmp_path: Path) -> None:
    pytest.importorskip("PIL.Image", reason="Pillow is required for full raster decode validation")
    image_path = tmp_path / "truncated.png"
    image_path.write_bytes(_TRUNCATED_PNG)

    error = _validate_raster_image_decodable(image_path)
    assert error is not None
    assert error.startswith(_DECODE_ERROR_PREFIX)
    assert error.removeprefix(_DECODE_ERROR_PREFIX).strip()


def test_corrupt_idat_png_fails_full_decode_after_verify_succeeds(tmp_path: Path) -> None:
    image_mod = pytest.importorskip(
        "PIL.Image", reason="Pillow is required for full raster decode validation"
    )
    image_path = tmp_path / "corrupt_idat.png"
    image_path.write_bytes(_corrupt_idat_png_bytes())

    # Guard the contract: Image.verify() passes, so only frame.load() catches this corruption.
    with image_mod.open(image_path) as opened:
        opened.verify()
    with image_mod.open(image_path) as opened:
        with pytest.raises(OSError):
            opened.load()

    error = _validate_raster_image_decodable(image_path)
    assert error is not None
    assert error.startswith(_DECODE_ERROR_PREFIX)
    assert error.removeprefix(_DECODE_ERROR_PREFIX).strip()


def test_animation_frame_limit_allows_exact_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PIL.Image", reason="Pillow is required for full raster decode validation")
    animation = tmp_path / "three-frames.gif"
    animation.write_bytes(_animated_gif_bytes(("red", "green", "blue")))

    loaded_frames = _track_validated_frame_loads(monkeypatch)
    assert _validate_raster_image_decodable(animation, max_frames=3) is None
    assert loaded_frames == [1, 2, 3]


def test_animation_frame_limit_rejects_before_loading_excess_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PIL.Image", reason="Pillow is required for full raster decode validation")
    animation = tmp_path / "three-frames.gif"
    animation.write_bytes(_animated_gif_bytes(("red", "green", "blue")))

    loaded_frames = _track_validated_frame_loads(monkeypatch)
    error = _validate_raster_image_decodable(animation, max_frames=2)
    assert error is not None
    assert "frame 3" in error
    assert "maximum 2" in error
    assert loaded_frames == [1, 2]


def test_animation_aggregate_pixel_limit_allows_exact_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PIL.Image", reason="Pillow is required for full raster decode validation")
    animation = tmp_path / "two-4x4-frames.gif"
    animation.write_bytes(_animated_gif_bytes(("red", "blue"), size=(4, 4)))

    loaded_frames = _track_validated_frame_loads(monkeypatch)
    assert _validate_raster_image_decodable(animation, max_pixels=32) is None
    assert loaded_frames == [1, 2]


def test_animation_aggregate_pixel_limit_rejects_before_loading_excess_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PIL.Image", reason="Pillow is required for full raster decode validation")
    animation = tmp_path / "two-4x4-frames.gif"
    animation.write_bytes(_animated_gif_bytes(("red", "blue"), size=(4, 4)))

    loaded_frames = _track_validated_frame_loads(monkeypatch)
    error = _validate_raster_image_decodable(animation, max_pixels=31)
    assert error is not None
    assert "32" in error
    assert "frame 2" in error
    assert "maximum 31" in error
    assert loaded_frames == [1]


def test_validate_raster_image_decodable_skips_when_pillow_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without Pillow, truncated PNG bytes pass unvalidated instead of failing."""
    truncated = tmp_path / "truncated.png"
    truncated.write_bytes(_TRUNCATED_PNG)
    # Block PIL as well as submodules: PIL.__dict__ caches already-imported submodules.
    for module_name in ("PIL", "PIL.Image", "PIL.ImageSequence"):
        monkeypatch.setitem(sys.modules, module_name, None)

    assert _validate_raster_image_decodable(truncated) is None
