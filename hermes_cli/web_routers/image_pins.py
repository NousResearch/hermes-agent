"""``/api/image-pins``: Desktop sends pinned corrections on one image as an explicit, confirmed edit.

The user places pins (normalized 0..1 against the source image's natural size) on an image whose
sha256 they were shown, reviews the backend that will run it, and confirms. The edit runs only on
that exact backend, only when it can edit images, and only on the unchanged source bytes: any
drift answers 409 before a provider is called. Sources must sit directly in the requested
profile's generated-images or image-cache folder (403 otherwise), and the provider receives a
private snapshot of the exact bytes that were hashed, never the mutable source path. There is no text-to-image fallback and no
automatic switch to another backend. Positions reach the provider as text, so edits are
approximate; ``notice`` says so for the UI to show before confirming.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from hermes_cli.web_routers._common import config_scoped_to_thread, destructive_profile

router = APIRouter()

MAX_PINS = 20
MAX_NOTE_CHARS = 500
MAX_IMAGE_BYTES = 25 * 1024 * 1024
_EXTENSIONS = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp", "image/gif": "gif"}
NOTICE = ("Pinned corrections are approximate: the image backend receives each pin as a position "
          "and a note, not a mask, so it may change nearby areas or miss a spot.")


class PinRecipient(BaseModel):
    """Where the edit is sent: the endpoint's origin and an opaque binding of its full route."""
    model_config = ConfigDict(extra="forbid")
    origin: str
    binding: str


class PinTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider_id: str
    provider: str
    model: str
    recipient: Optional[PinRecipient] = None  # required (and compared) whenever the backend binds one


class PinSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Pin(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    note: str

    @field_validator("note")
    @classmethod
    def _note(cls, value: str) -> str:
        value = value.strip()
        if not value or len(value) > MAX_NOTE_CHARS:
            raise ValueError(f"note must be 1..{MAX_NOTE_CHARS} characters")
        return value


class PinEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmed: bool
    target: PinTarget
    source: PinSource
    pins: list[Pin] = Field(min_length=1, max_length=MAX_PINS)
    aspect_ratio: Optional[Literal["landscape", "square", "portrait"]] = None


def _fail(status: int, code: str, **extra: Any) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, **extra})


def _target_state() -> dict[str, Any]:
    from tools.image_generation_tool import pinned_edit_target

    state = pinned_edit_target()
    state.update(limits={"max_pins": MAX_PINS, "max_note_chars": MAX_NOTE_CHARS, "max_image_bytes": MAX_IMAGE_BYTES},
                 notice=NOTICE)
    return state


def _source_roots() -> list[Path]:
    """The active (request-scoped) profile's image roots a pinned source may sit directly in:
    generated images (``cache/generated/images``) and the image cache (pastes, gateway media)."""
    from agent.provider_media import GENERATED_SUBDIR
    from hermes_cli.home_layout import HomeLayout
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    return [home / "cache" / GENERATED_SUBDIR / "images", HomeLayout.for_home(home).image_cache_dir]


def _allowed_source(raw: str) -> Path:
    """``raw`` resolved, when it names a file directly inside one of :func:`_source_roots` (the
    files router's host-cache rule: symlinks and ``..`` resolved, parent equal to a root)."""
    path = Path(raw)
    try:
        resolved = path.resolve(strict=False) if path.is_absolute() else None
    except (OSError, RuntimeError, ValueError):  # ValueError: embedded NUL
        resolved = None
    if resolved is not None:
        for root in _source_roots():
            try:
                if resolved.parent == root.resolve(strict=True):
                    return resolved
            except (OSError, RuntimeError):
                continue
    raise _fail(403, "source_not_allowed",
                message="Pinned edits accept only images in this profile's generated or image cache folders.")


def _read_source(source: PinSource) -> tuple[bytes, str]:
    """Read the source ONCE (no symlink follow) and return ``(bytes, mime)`` after the size, type
    and sha256 checks; everything downstream uses these bytes, never the path again."""
    resolved = _allowed_source(source.path)
    try:
        fd = os.open(resolved, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    except OSError:
        raise _fail(404, "source_missing") from None
    with os.fdopen(fd, "rb") as fh:
        info = os.fstat(fh.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise _fail(404, "source_missing")
        if info.st_size > MAX_IMAGE_BYTES:
            raise _fail(413, "source_too_large", max_image_bytes=MAX_IMAGE_BYTES)
        data = fh.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise _fail(413, "source_too_large", max_image_bytes=MAX_IMAGE_BYTES)
    from agent.image_routing import _sniff_mime_from_bytes

    mime = _sniff_mime_from_bytes(data)
    if mime not in _EXTENSIONS:
        raise _fail(415, "not_an_image")
    digest = hashlib.sha256(data).hexdigest()
    if digest != source.sha256:
        raise _fail(409, "source_changed", sha256=digest,
                    message="The image changed since the pins were placed; place them again.")
    return data, mime


@contextlib.contextmanager
def _private_files(files: dict[str, bytes]) -> Iterator[dict[str, str]]:
    """0600 copies of ``{filename: bytes}`` in a fresh 0700 temp dir, removed afterwards."""
    with tempfile.TemporaryDirectory(prefix="hermes-image-pin-") as tmp:
        paths = {}
        for name, data in files.items():
            path = paths[name] = os.path.join(tmp, name)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
        yield paths


@contextlib.contextmanager
def _private_snapshot(data: bytes, mime: str) -> Iterator[str]:
    """A 0600 copy of the confirmed bytes in a fresh 0700 temp dir, removed afterwards: the
    provider reads exactly what was hashed, even if the source file is replaced mid-edit."""
    name = f"source.{_EXTENSIONS[mime]}"
    with _private_files({name: data}) as paths:
        yield paths[name]


def _aspect_ratio(data: bytes) -> str:
    """Shape closest to the source, so the edit keeps its framing."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        return _shape(*img.size)


def build_prompt(pins: list[Pin]) -> str:
    lines = ["Edit the supplied image. Keep everything else unchanged and apply only these corrections "
             "at the marked spots (positions are percent of width and height from the top-left corner):"]
    lines += [f"{i}. At ({round(p.x * 100)}% across, {round(p.y * 100)}% down): {p.note}"
              for i, p in enumerate(pins, 1)]
    return "\n".join(lines)


@router.get("/api/image-pins/target")
async def get_image_pin_target(profile: Optional[str] = None) -> dict:
    return await config_scoped_to_thread(profile, _target_state)


@router.post("/api/image-pins/edit")
async def post_image_pin_edit(body: PinEdit, profile: Optional[str] = None) -> dict:
    """Run one confirmed pinned edit, refusing before any provider call on every kind of drift."""
    profile = destructive_profile(profile, "POST /api/image-pins/edit")
    if body.confirmed is not True:
        raise _fail(400, "not_confirmed")

    def _edit() -> dict:
        from tools.image_generation_tool import run_confirmed_edit

        data, mime = _read_source(body.source)
        state = _checked_target(body.target)
        prompt = build_prompt(body.pins)
        with _private_snapshot(data, mime) as snapshot:
            result = run_confirmed_edit(state["target"], prompt, snapshot, body.aspect_ratio or _aspect_ratio(data))
        _raise_for_result(result)
        return {"image": result.get("image"), "target": state["target"], "source": body.source.model_dump(),
                "pins": len(body.pins), "prompt": prompt, "approximate": True, "notice": NOTICE, "result": result}

    # Generation reads configuration but does not mutate it. Keep the home and secret
    # scopes without holding the global settings lock across the provider request.
    return await config_scoped_to_thread(profile, _edit)


def _stale_target() -> HTTPException:
    current = _target_state()
    return _fail(409, "stale_target", target=current["target"], supports_edit=current["supports_edit"],
                 removal_mask=current["removal_mask"],
                 message="The image backend changed since it was shown; review it and confirm again.")


def _checked_target(shown: PinTarget, *, mask: bool = False) -> dict[str, Any]:
    """Current target state, refusing (409) when it is not the target the user confirmed or cannot run."""
    state = _target_state()
    if state["target"] != shown.model_dump():
        raise _stale_target()
    if not state["supports_edit"]:
        raise _fail(409, state["reason"], target=state["target"])
    if mask and state["removal_mask"] is None:
        raise _fail(409, "mask_unsupported", target=state["target"],
                    message="This image backend cannot remove a masked area.")
    return state


def _raise_for_result(result: dict[str, Any]) -> None:
    error_type = result.get("error_type")
    if error_type == "stale_target":
        raise _stale_target()
    if error_type == "mask_unsupported":
        raise _fail(409, "mask_unsupported", message="This image backend cannot remove a masked area.")
    if error_type == "not_a_masked_edit":
        raise _fail(502, "not_a_masked_edit", message="The backend did not apply the mask.")
    if not result.get("success"):
        raise _fail(502, "provider_error", error=result.get("error"), error_type=error_type)
    if result.get("modality") != "image":
        raise _fail(502, "not_an_edit", message="The backend did not return an edit of the supplied image.")


# --- Removal mask: erase a painted area on a backend that explicitly takes a mask -----------------
MAX_MASK_BYTES = 8 * 1024 * 1024
_MAX_MASK_B64 = 4 * -(-MAX_MASK_BYTES // 3)
REMOVE_PROMPT = ("Remove whatever is inside the masked area and fill it in so it blends naturally with the "
                 "surrounding image. Keep everything outside the masked area unchanged.")
REMOVE_NOTICE = "The full image and mask go to the model. It may change areas outside the brush. The original is kept."
# EXIF orientation -> the transpose that makes the stored pixels upright (PIL.ImageOps.exif_transpose).
_ORIENTATION_OPS = {2: "FLIP_LEFT_RIGHT", 3: "ROTATE_180", 4: "FLIP_TOP_BOTTOM", 5: "TRANSPOSE",
                    6: "ROTATE_270", 7: "TRANSVERSE", 8: "ROTATE_90"}


class PinRemoval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confirmed: bool
    target: PinTarget
    source: PinSource
    mask_png_base64: str = Field(min_length=1, max_length=_MAX_MASK_B64)
    mask_format: Literal["alpha-transparent"]
    space: Literal["original"]
    width: int = Field(ge=1)
    height: int = Field(ge=1)


def _max_pixels() -> int:
    from tools.image_generation_tool import MAX_MASK_PIXELS

    return MAX_MASK_PIXELS


def _header(data: bytes, code: str) -> tuple[Any, int, int]:
    """PIL image opened header-only (no pixel decode) after the pixel-count limit."""
    import io

    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise _fail(415, code) from None
    width, height = img.size
    if width * height > _max_pixels():
        raise _fail(413, "too_many_pixels", max_pixels=_max_pixels(), width=width, height=height)
    return img, width, height


def _decode_mask(body: PinRemoval) -> Any:
    """The mask as a loaded RGBA image the size of the source's stored pixels, or a 4xx refusal."""
    import base64
    import binascii

    try:
        data = base64.b64decode(body.mask_png_base64, validate=True)
    except (binascii.Error, ValueError):
        raise _fail(422, "mask_invalid", message="mask_png_base64 is not base64.") from None
    if len(data) > MAX_MASK_BYTES:
        raise _fail(413, "mask_too_large", max_mask_bytes=MAX_MASK_BYTES)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise _fail(415, "mask_not_png")
    img, width, height = _header(data, "mask_not_png")
    if (width, height) != (body.width, body.height):
        raise _fail(422, "mask_dimensions_mismatch", expected={"width": body.width, "height": body.height},
                    actual={"width": width, "height": height})
    has_alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
    if not has_alpha:
        raise _fail(422, "mask_no_alpha", message="The mask must be a PNG with an alpha channel.")
    try:
        mask = img.convert("RGBA")
    except (OSError, ValueError):
        raise _fail(415, "mask_not_png") from None
    low, _high = mask.getchannel("A").getextrema()
    if low != 0:
        raise _fail(422, "mask_empty", message="The mask has no fully transparent area to remove.")
    return mask


def _png(img: Any) -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _displayed_orientation(data: bytes, mime: str) -> int:
    """The EXIF orientation Desktop's renderer (Chromium) applies when it shows ``data``: JPEG
    APP1 Exif, and PNG ``eXIf`` only ahead of ``IDAT``. Chromium ignores WebP EXIF and a late
    ``eXIf``, so those display (and were brushed) as stored. Mirrors Desktop
    ``lib/removal-mask/exif.ts``; anything unreadable is 1."""
    import io
    import struct

    from PIL import Image, UnidentifiedImageError

    exif = b""
    if mime == "image/jpeg":
        with contextlib.suppress(OSError, ValueError, UnidentifiedImageError), Image.open(io.BytesIO(data)) as img:
            exif = img.info.get("exif") or b""
    elif mime == "image/png":
        offset = 8
        while offset + 8 <= len(data):
            length, kind = struct.unpack(">I4s", data[offset:offset + 8])
            if kind in (b"IDAT", b"IEND") or offset + 8 + length > len(data):
                break
            if kind == b"eXIf":
                exif = data[offset + 8:offset + 8 + length]
                break
            offset += 12 + length
    if not exif:
        return 1
    parsed = Image.Exif()
    try:
        parsed.load(exif)
    except (OSError, ValueError, SyntaxError, struct.error):  # malformed: the browser shows stored pixels
        return 1
    value = parsed.get(0x0112, 1)
    return value if value in _ORIENTATION_OPS else 1


def _removal_inputs(body: PinRemoval, data: bytes, mime: str) -> tuple[dict[str, bytes], tuple[int, int], int]:
    """``({filename: bytes}, sent (w, h), applied exif orientation)`` for the provider.

    ``width``/``height`` and the mask are in the source's stored pixel grid (``space: original``,
    BEFORE any EXIF rotation). A source carrying any EXIF orientation is sent as a metadata-free
    PNG in exactly the orientation the user brushed on (:func:`_displayed_orientation`), with the
    mask transposed the same way, so the provider cannot rotate one of the pair and not the other.
    Without an orientation tag the exact confirmed bytes go. The source file is never written."""
    src, width, height = _header(data, "not_an_image")
    if (width, height) != (body.width, body.height):
        raise _fail(422, "mask_dimensions_mismatch", expected={"width": width, "height": height},
                    actual={"width": body.width, "height": body.height},
                    message="width/height must be the image's stored (pre-EXIF) pixel size.")
    mask = _decode_mask(body)
    try:  # any tag, even one the browser ignores: a provider may honour it on the source alone
        tagged = src.getexif().get(0x0112, 1) not in (None, 1)
    except (OSError, ValueError, SyntaxError):
        tagged = False
    if not tagged:
        return {f"source.{_EXTENSIONS[mime]}": data, "mask.png": _png(mask)}, (width, height), 1
    from PIL import Image

    orientation = _displayed_orientation(data, mime)
    try:
        src.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise _fail(415, "not_an_image") from None
    shown = src if src.mode in ("RGB", "RGBA") else src.convert("RGBA")
    icc = src.info.get("icc_profile")
    shown = shown.copy()
    shown.info = {"icc_profile": icc} if icc else {}  # keep colour, drop the orientation tag
    op = _ORIENTATION_OPS.get(orientation)
    if op is not None:
        method = getattr(Image.Transpose, op)
        shown, mask = shown.transpose(method), mask.transpose(method)
    return {"source.png": _png(shown), "mask.png": _png(mask)}, shown.size, orientation


def _shape(width: int, height: int) -> str:
    if width > height * 1.15:
        return "landscape"
    return "portrait" if height > width * 1.15 else "square"


@router.post("/api/image-pins/remove")
async def post_image_pin_remove(body: PinRemoval, profile: Optional[str] = None) -> dict:
    """Remove the painted (fully transparent) area of one confirmed source, only on a backend that
    declared a removal mask for its current model. Every refusal happens before any provider call,
    the source file is never written, and there is no unmasked or other-backend fallback."""
    profile = destructive_profile(profile, "POST /api/image-pins/remove")
    if body.confirmed is not True:
        raise _fail(400, "not_confirmed")
    if body.width * body.height > _max_pixels():
        raise _fail(413, "too_many_pixels", max_pixels=_max_pixels(), width=body.width, height=body.height)

    def _remove() -> dict:
        from tools.image_generation_tool import run_confirmed_edit

        data, mime = _read_source(body.source)
        state = _checked_target(body.target, mask=True)
        files, (width, height), orientation = _removal_inputs(body, data, mime)
        source_name = next(name for name in files if name.startswith("source."))
        with _private_files(files) as paths:
            result = run_confirmed_edit(state["target"], REMOVE_PROMPT, paths[source_name], _shape(width, height),
                                        mask_path=paths["mask.png"])
        _raise_for_result(result)
        return {"image": result.get("image"), "target": state["target"], "source": body.source.model_dump(),
                "prompt": REMOVE_PROMPT, "approximate": True, "notice": REMOVE_NOTICE, "result": result,
                "mask": {"format": body.mask_format, "space": body.space, "width": body.width,
                         "height": body.height, "exif_orientation": orientation}}

    return await config_scoped_to_thread(profile, _remove)
