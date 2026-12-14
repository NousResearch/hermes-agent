"""Saved image references: photos the user named once and attaches later as ``@ref:<name>``.

The library is profile-local (``<HERMES_HOME>/image_references/``), so another profile never sees
it. Only the user adds to it (``hermes images save``) or removes from it (``hermes images remove``);
a name is attached to a turn only where the user typed ``@ref:<name>`` (``agent.context_references``),
and the attached block says where the photo goes if it is used for image generation.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from hermes_constants import get_hermes_home

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
# Magic bytes of the formats image providers accept as references.
_IMAGE_SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": ".png",
    b"\xff\xd8\xff": ".jpg",
    b"GIF87a": ".gif",
    b"GIF89a": ".gif",
}
_MAX_BYTES = 20 * 1024 * 1024


class ImageReferenceError(ValueError):
    """A save/remove the library refuses; the message is shown to the user as-is."""


@dataclass(frozen=True)
class SavedReference:
    name: str
    file: str
    sha256: str
    bytes: int
    saved_at: str
    source_name: str

    @property
    def path(self) -> Path:
        return library_dir() / self.file


def library_dir() -> Path:
    return get_hermes_home() / "image_references"


def _index_path() -> Path:
    return library_dir() / "index.json"


def _read_index() -> dict[str, dict]:
    try:
        data = json.loads(_index_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_index(index: dict[str, dict]) -> None:
    path = _index_path()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _image_suffix(path: Path) -> str:
    with path.open("rb") as fh:
        head = fh.read(12)
    for magic, suffix in _IMAGE_SIGNATURES.items():
        if head.startswith(magic):
            return suffix
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    raise ImageReferenceError(f"{path.name} is not a PNG, JPEG, GIF or WebP image")


def list_references() -> list[SavedReference]:
    return [SavedReference(**entry) for _, entry in sorted(_read_index().items())]


def matching_references(query: str) -> list[SavedReference]:
    """Saved references whose name starts with ``query`` (the ``@ref:`` completion list)."""
    return [ref for ref in list_references() if ref.name.startswith(query.lower())]


def get_reference(name: str) -> SavedReference | None:
    entry = _read_index().get(name)
    if entry is None:
        return None
    ref = SavedReference(**entry)
    return ref if ref.path.is_file() else None


def save_reference(source: str | Path, name: str, *, replace: bool = False) -> SavedReference:
    """Copy ``source`` into the library under ``name``. An existing name is refused unless
    ``replace``: a saved photo is never swapped silently for another one."""
    if not NAME_PATTERN.match(name):
        raise ImageReferenceError(
            f"'{name}' is not a valid name: use 1-40 lowercase letters, digits, '-' or '_'")
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise ImageReferenceError(f"{source} is not a file")
    size = src.stat().st_size
    if size > _MAX_BYTES:
        raise ImageReferenceError(f"{src.name} is larger than {_MAX_BYTES // (1024 * 1024)} MB")
    suffix = _image_suffix(src)
    index = _read_index()
    if name in index and not replace:
        raise ImageReferenceError(
            f"a reference named '{name}' already exists; remove it first or pass --replace")
    library_dir().mkdir(parents=True, exist_ok=True)
    old = index.get(name)
    file_name = f"{name}{suffix}"
    shutil.copyfile(src, library_dir() / file_name)
    if old and old.get("file") != file_name:
        (library_dir() / old["file"]).unlink(missing_ok=True)
    ref = SavedReference(
        name=name, file=file_name, sha256=hashlib.sha256((library_dir() / file_name).read_bytes()).hexdigest(),
        bytes=size, saved_at=datetime.now(UTC).isoformat(timespec="seconds"), source_name=src.name)
    index[name] = asdict(ref)
    _write_index(index)
    return ref


def remove_reference(name: str) -> SavedReference:
    """Delete the saved copy and its name; later ``@ref:<name>`` mentions attach nothing."""
    index = _read_index()
    entry = index.pop(name, None)
    if entry is None:
        raise ImageReferenceError(f"no saved reference named '{name}' in this profile")
    ref = SavedReference(**entry)
    ref.path.unlink(missing_ok=True)
    _write_index(index)
    return ref


def _image_destination() -> str:
    """Where the configured image model would send a reference photo, read at expansion time."""
    try:
        from tools.image_generation_tool import _active_image_capabilities
        caps = _active_image_capabilities()
    except Exception:
        return "The image generation backend could not be determined; confirm it before sending this photo."
    label = " · ".join(part for part in (caps.get("provider"), caps.get("model")) if part)
    if "image" not in set(caps.get("modalities") or ()):
        return f"The configured image model ({label}) cannot take reference images, so it cannot use this photo."
    return f"Using it as an image generation reference uploads it to {label}."


def expand_reference(raw: str, name: str) -> tuple[str | None, str | None]:
    """``(warning, block)`` for one ``@ref:<name>`` the user typed."""
    ref = get_reference(name)
    if ref is None:
        return f"{raw}: no saved image reference named '{name}' in this profile", None
    block = (
        f"🖼️ {raw}: saved image reference '{ref.name}' (attached by the user by name)\n"
        f"Local path: {ref.path}\n"
        f"Saved {ref.saved_at} from {ref.source_name}, {ref.bytes} bytes, sha256 {ref.sha256[:12]}\n"
        f"{_image_destination()} Tell the user before you send it anywhere."
    )
    return None, block
