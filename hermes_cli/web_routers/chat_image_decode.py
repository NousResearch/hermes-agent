"""Validate chat uploads (data URL or streamed file); images come out as a type ``prompt.submit`` admits."""

import base64
import binascii
import logging
import re
from collections.abc import Callable
from pathlib import Path

from fastapi import HTTPException

from hermes_cli.web_models import ChatImageUpload
from hermes_cli.web_upload_limit import CHAT_IMAGE_MAX_BYTES

logger = logging.getLogger(__name__)


def _decode_data_url(data_url: str) -> tuple[bytes, str]:
    from hermes_cli.web_server import _MANAGED_FILE_MAX_BYTES
    text = (data_url or "").strip()
    if not text.startswith("data:") or "," not in text:
        raise HTTPException(status_code=400, detail="Upload payload must be a data URL")
    header, encoded = text.split(",", 1)
    mime_type = header[5:].split(";", 1)[0] or "application/octet-stream"
    if ";base64" not in header:
        raise HTTPException(status_code=400, detail="Upload payload must be base64 encoded")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Upload payload is not valid base64")
    if len(data) > _MANAGED_FILE_MAX_BYTES:
        raise HTTPException(status_code=413, detail="File is too large")
    return data, mime_type


_CHAT_IMAGE_UPLOAD_MAX_BYTES = CHAT_IMAGE_MAX_BYTES
_CHAT_IMAGE_ALLOWED_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"})
_CHAT_IMAGE_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", ".png"), (b"\xff\xd8\xff", ".jpg"),
    (b"GIF87a", ".gif"), (b"GIF89a", ".gif"), (b"BM", ".bmp"),
)


def _sanitize_chat_image_filename(filename: str | None) -> str:
    candidate = Path(str(filename or "").strip()).name
    candidate = re.sub(r"[\x00-\x1f]+", "_", candidate)
    return candidate.strip().strip(".") or "pasted-image"


def _chat_image_extension(data: bytes) -> str | None:
    head = data[:16]
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return ".webp"
    for sig, ext in _CHAT_IMAGE_MAGIC:
        if head.startswith(sig):
            return ext
    return None


# HEIC/AVIF pastes (iPhone photos on macOS arrive as HEIC behind an image/png data URL) are
# re-encoded to PNG. Dimensions are checked before decoding so a small file cannot claim a huge
# canvas, and camera-sized photos shrink to a 2048 px long edge; screenshots keep every pixel.
_HEIF_MAX_DECODE_PIXELS = 100_000_000
_HEIF_DOWNSCALE_PIXELS = 4_000_000
_HEIF_MAX_EDGE = 2048


def _transcode_heif_to_png(data: bytes) -> bytes | None:
    from io import BytesIO

    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except ImportError:  # Pillow still decodes AVIF natively
        pass
    try:
        with Image.open(BytesIO(data)) as image:
            if image.width * image.height > _HEIF_MAX_DECODE_PIXELS:
                return None
            if image.width * image.height > _HEIF_DOWNSCALE_PIXELS:
                image.thumbnail((_HEIF_MAX_EDGE, _HEIF_MAX_EDGE), Image.Resampling.LANCZOS)
            if image.mode not in {"RGB", "RGBA", "L"}:
                image = image.convert("RGBA")
            out = BytesIO()
            image.save(out, format="PNG")
            return out.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        logger.info("chat image upload: could not transcode HEIF to PNG: %s", exc)
        return None


def _bmp_to_png(data: bytes) -> bytes:
    from agent.image_routing import _transcode_to_png

    png = _transcode_to_png(data)
    if png is None:
        raise HTTPException(status_code=400, detail="Could not convert BMP image; save it as PNG or JPEG first")
    return png


def _over_cap(what: str, cap: int) -> str:
    return f"{what} is too large; cap is {cap // (1024 * 1024)} MB"


def _check_chat_image(
    head: bytes, size: int, mime_type: str, read_all: Callable[[], bytes],
) -> tuple[bytes | None, str, str]:
    """``(png, mime, ext)`` for an image upload whose first bytes are *head*; *png* replaces the
    uploaded bytes when they were HEIC/AVIF or BMP, else None."""
    if not mime_type.lower().startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload payload must be an image")
    if size > _CHAT_IMAGE_UPLOAD_MAX_BYTES:
        raise HTTPException(status_code=413, detail=_over_cap("Image", _CHAT_IMAGE_UPLOAD_MAX_BYTES))
    ext = _chat_image_extension(head)
    if ext not in _CHAT_IMAGE_ALLOWED_EXTENSIONS:
        from tools.vision_tools_image_prep import _detect_image_mime_type_from_bytes

        heif_mime = _detect_image_mime_type_from_bytes(head[:64])
        if heif_mime in {"image/heic", "image/avif"}:
            png = _transcode_heif_to_png(read_all())
            if png is None:
                raise HTTPException(
                    status_code=400, detail=f"Could not convert {heif_mime} image; save it as PNG or JPEG first",
                )
            return png, "image/png", ".png"
        raise HTTPException(status_code=400, detail="Unsupported image type")
    if ext == ".bmp":  # prompt.submit admits only the types every provider accepts
        return _bmp_to_png(read_all()), "image/png", ".png"
    return None, mime_type, ext


def _decode_chat_image_upload(payload: ChatImageUpload) -> tuple[bytes, str, str]:
    data, mime_type = _decode_data_url(payload.data_url)
    png, mime_type, ext = _check_chat_image(data[:64], len(data), mime_type, lambda: data)
    return data if png is None else png, mime_type, ext
