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


class PinTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider_id: str
    provider: str
    model: str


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
def _private_snapshot(data: bytes, mime: str) -> Iterator[str]:
    """A 0600 copy of the confirmed bytes in a fresh 0700 temp dir, removed afterwards: the
    provider reads exactly what was hashed, even if the source file is replaced mid-edit."""
    with tempfile.TemporaryDirectory(prefix="hermes-image-pin-") as tmp:
        path = os.path.join(tmp, f"source.{_EXTENSIONS[mime]}")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        yield path


def _aspect_ratio(data: bytes) -> str:
    """Shape closest to the source, so the edit keeps its framing."""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        width, height = img.size
    if width > height * 1.15:
        return "landscape"
    return "portrait" if height > width * 1.15 else "square"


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
        state = _target_state()
        if state["target"] != body.target.model_dump():
            raise _fail(409, "stale_target", target=state["target"], supports_edit=state["supports_edit"],
                        message="The image backend changed since it was shown; review it and confirm again.")
        if not state["supports_edit"]:
            raise _fail(409, state["reason"], target=state["target"])
        prompt = build_prompt(body.pins)
        with _private_snapshot(data, mime) as snapshot:
            result = run_confirmed_edit(state["target"], prompt, snapshot, body.aspect_ratio or _aspect_ratio(data))
        if result.get("error_type") == "stale_target":
            current = _target_state()
            raise _fail(409, "stale_target", target=current["target"], supports_edit=current["supports_edit"],
                        message="The image backend changed since it was shown; review it and confirm again.")
        if not result.get("success"):
            raise _fail(502, "provider_error", error=result.get("error"), error_type=result.get("error_type"))
        if result.get("modality") != "image":
            raise _fail(502, "not_an_edit", message="The backend did not return an edit of the supplied image.")
        return {"image": result.get("image"), "target": state["target"], "source": body.source.model_dump(),
                "pins": len(body.pins), "prompt": prompt, "approximate": True, "notice": NOTICE, "result": result}

    # Generation reads configuration but does not mutate it. Keep the home and secret
    # scopes without holding the global settings lock across the provider request.
    return await config_scoped_to_thread(profile, _edit)
