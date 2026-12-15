"""Saved image references: photos the user named once and attaches later as ``@ref:<name>``.

The library is profile-local (``<HERMES_HOME>/image_references/``), so another profile never sees
it. Only the user adds to it (``hermes images save``) or removes from it (``hermes images remove``);
a name is attached to a turn only where the user typed ``@ref:<name>`` (``agent.context_references``),
the attached block says where the photo goes if it is used for image generation, and
``image_generate`` asks the user before it uploads a saved photo (``upload_approval``).

Every function takes the owning profile's ``home``; ``None`` is the bound profile. One process
serves several profiles, so a caller that knows the session's owner passes it explicitly.
Mutations run under one lock per library and publish the new photo before the index names it,
so concurrent saves or a failed index write never lose or swap a saved photo.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from hermes_constants import get_hermes_home
from utils.files import atomic_json_write, read_json_or_empty

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
# Magic bytes of the formats image providers accept as references.
_IMAGE_SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": ".png",
    b"\xff\xd8\xff": ".jpg",
    b"GIF87a": ".gif",
    b"GIF89a": ".gif",
}
_MAX_BYTES = 20 * 1024 * 1024
_RECORD_FIELDS = ("name", "file", "sha256", "bytes", "saved_at", "source_name")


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
    directory: Path = field(compare=False, repr=False)

    @property
    def path(self) -> Path:
        return self.directory / self.file

    def record(self) -> dict:
        return {key: value for key, value in asdict(self).items() if key in _RECORD_FIELDS}


def library_dir(home: str | Path | None = None) -> Path:
    return Path(home if home is not None else get_hermes_home()) / "image_references"


def _entries(directory: Path) -> dict[str, SavedReference]:
    index = read_json_or_empty(directory / "index.json")
    return {name: SavedReference(**{key: entry[key] for key in _RECORD_FIELDS}, directory=directory)
            for name, entry in index.items()
            if isinstance(entry, dict) and all(key in entry for key in _RECORD_FIELDS)}


def _entries_for_change(directory: Path) -> dict[str, SavedReference]:
    """The whole library for a save/remove, which rewrites the index: only a missing index is
    empty. One that cannot be read or holds anything but complete records is refused, because
    rewriting it from what could be read would drop every other saved name."""
    path = directory / "index.json"
    if not path.exists():
        return {}
    try:
        index = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ImageReferenceError(f"cannot read the saved image index {path} ({exc}); fix or remove it first") from exc
    refs = _entries(directory)
    if not isinstance(index, dict) or len(refs) != len(index):
        raise ImageReferenceError(
            f"the saved image index {path} has entries this version cannot read; fix or remove it first")
    return refs


@contextmanager
def _library_lock(directory: Path) -> Iterator[None]:
    """One writer at a time per library, across processes (``hermes images`` can run beside a gateway)."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / ".lock", "a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_index(directory: Path, refs: dict[str, SavedReference]) -> None:
    atomic_json_write(directory / "index.json", {name: ref.record() for name, ref in sorted(refs.items())})


def _image_suffix(head: bytes, name: str) -> str:
    for magic, suffix in _IMAGE_SIGNATURES.items():
        if head.startswith(magic):
            return suffix
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    raise ImageReferenceError(f"{name} is not a PNG, JPEG, GIF or WebP image")


def list_references(home: str | Path | None = None) -> list[SavedReference]:
    return [ref for _, ref in sorted(_entries(library_dir(home)).items())]


def matching_references(query: str, home: str | Path | None = None) -> list[SavedReference]:
    """Saved references whose name starts with ``query`` (the ``@ref:`` completion list)."""
    return [ref for ref in list_references(home) if ref.name.startswith(query.lower())]


def get_reference(name: str, home: str | Path | None = None) -> SavedReference | None:
    ref = _entries(library_dir(home)).get(name)
    return ref if ref is not None and ref.path.is_file() else None


def reference_for_path(source: object, home: str | Path | None = None) -> SavedReference | None:
    """The saved reference ``source`` (a local path, ``~`` form or ``file://`` URL) points at, if any."""
    if not isinstance(source, str) or not source.strip():
        return None
    text = source.strip()
    if text[:7].lower() == "file://":  # the source readers accept any case of the scheme
        text = text[7:]
    if "://" in text or text.startswith("data:"):
        return None
    try:
        path = Path(text).expanduser().resolve()
    except (OSError, ValueError):
        return None
    directory = library_dir(home).resolve()
    if path.parent != directory or not path.is_file():
        return None
    return next((ref for ref in _entries(directory).values() if ref.file == path.name), None)


def save_reference(source: str | Path, name: str, *, replace: bool = False,
                   home: str | Path | None = None) -> SavedReference:
    """Copy ``source`` into the library under ``name``. An existing name is refused unless
    ``replace``: a saved photo is never swapped silently for another one."""
    if not NAME_PATTERN.match(name):
        raise ImageReferenceError(
            f"'{name}' is not a valid name: use 1-40 lowercase letters, digits, '-' or '_'")
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise ImageReferenceError(f"{source} is not a file")
    if src.stat().st_size > _MAX_BYTES:
        raise ImageReferenceError(f"{src.name} is larger than {_MAX_BYTES // (1024 * 1024)} MB")
    data = src.read_bytes()
    suffix = _image_suffix(data[:12], src.name)
    digest = hashlib.sha256(data).hexdigest()
    directory = library_dir(home)
    with _library_lock(directory):
        refs = _entries_for_change(directory)
        old = refs.get(name)
        if old is not None and not replace:
            raise ImageReferenceError(
                f"a reference named '{name}' already exists; remove it first or pass --replace")
        # The copy is published under its own content-named file before the index names it, and the
        # old copy goes only after the index moved on: a failure at any step leaves the old photo.
        ref = SavedReference(name=name, file=f"{name}-{digest[:12]}{suffix}", sha256=digest, bytes=len(data),
                             saved_at=datetime.now(UTC).isoformat(timespec="seconds"), source_name=src.name,
                             directory=directory)
        staged = directory / f".{ref.file}.{os.getpid()}.part"
        try:
            staged.write_bytes(data)
            os.replace(staged, ref.path)
            _write_index(directory, {**refs, name: ref})
        except BaseException:
            staged.unlink(missing_ok=True)
            if old is None or old.file != ref.file:
                ref.path.unlink(missing_ok=True)
            raise
        if old is not None and old.file != ref.file:
            old.path.unlink(missing_ok=True)
    return ref


def remove_reference(name: str, home: str | Path | None = None) -> SavedReference:
    """Delete the saved copy and its name; later ``@ref:<name>`` mentions attach nothing."""
    directory = library_dir(home)
    with _library_lock(directory):
        refs = _entries_for_change(directory)
        ref = refs.pop(name, None)
        if ref is None:
            raise ImageReferenceError(f"no saved reference named '{name}' in this profile")
        _write_index(directory, refs)
        ref.path.unlink(missing_ok=True)
    return ref


def image_destination() -> str:
    """``provider · model`` a reference photo would be uploaded to, read now in the bound profile;
    ``""`` when the configured image model takes no reference images. Only the attached-photo note
    uses it: the upload approval names the route ``image_generate`` actually sends to."""
    from tools.image_generation_tool import _active_image_capabilities  # never raises
    caps = _active_image_capabilities()
    if "image" not in set(caps.get("modalities") or ()):
        return ""
    return " · ".join(part for part in (caps.get("provider"), caps.get("model")) if part) or "the image provider"


@contextmanager
def _owner_bound(home: str | Path | None) -> Iterator[None]:
    """Bind ``home``'s profile when it is not the bound one: the provider lookup reads its config."""
    if home is None or Path(home).resolve() == get_hermes_home().resolve():
        yield
        return
    from agent.runtime_scope import bind_profile_scope
    with bind_profile_scope(home):
        yield


def expand_reference(raw: str, name: str, home: str | Path | None = None) -> tuple[str | None, str | None]:
    """``(warning, block)`` for one ``@ref:<name>`` the user typed in a turn of profile ``home``."""
    with _owner_bound(home):
        ref = get_reference(name, home)
        if ref is None:
            return f"{raw}: no saved image reference named '{name}' in this profile", None
        destination = image_destination()
    use = (f"Using it as an image generation reference uploads it to {destination}; "
           "image_generate asks the user first." if destination else
           "The configured image model cannot take reference images, so it cannot use this photo.")
    block = (
        f"🖼️ {raw}: saved image reference '{ref.name}' (attached by the user by name)\n"
        f"Local path: {ref.path}\n"
        f"Saved {ref.saved_at} from {ref.source_name}, {ref.bytes} bytes, sha256 {ref.sha256[:12]}\n"
        f"{use}"
    )
    return None, block


def upload_approval(sources: list[object], destination: str) -> str | None:
    """Ask the user before ``image_generate`` uploads a saved photo: ``None`` when allowed (or no
    source is a saved photo), else the refusal for the model. The caller passes the exact sources
    and the provider it is about to send them to, so the card names the route that really receives
    the photo, and a grant covers one photo (by content digest, so a replacement saved under the
    same name is asked about again) for one destination."""
    refs = dict.fromkeys(ref for ref in map(reference_for_path, sources) if ref is not None)
    if not refs:
        return None
    from approval.gate import _run_approval_gate
    for ref in refs:
        blocked = (f"BLOCKED: uploading the saved image '{ref.name}' to {destination} needs the user's "
                   "approval and did not get it. Do not retry with a copy of the file.")
        result = _run_approval_gate(
            pattern_key=f"saved_image_upload:{ref.name}:{ref.sha256}:{destination}",
            description=f"Upload your saved image '{ref.name}' ({ref.source_name}) to {destination} "
                        "to generate an image?",
            display_target=f"image_generate: upload saved image '{ref.name}' to {destination}",
            subject=f"uploading saved image '{ref.name}' requires approval", noun="saved image uploads",
            advice="Generate without the saved image, or ask the user to approve the upload.",
            autoapprove_log_prefix="saved image upload", fail_closed_when_no_human=True,
            no_human_block_message=blocked)
        if not result.get("approved"):
            return result.get("message") or blocked
    return None
