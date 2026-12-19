"""Saved image references: photos the user named once and attaches later as ``@ref:<name>``.

The library is profile-local (``<HERMES_HOME>/image_references/``), so another profile never sees
it. Only the user adds to it (``hermes images save``) or removes from it (``hermes images remove``);
a name is attached to a turn only where the user typed ``@ref:<name>`` (``agent.context_references``),
the attached block says the photo is uploaded only after the user approves it, and
``image_generate`` asks the user before it uploads a saved photo (``approve_saved_uploads``).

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
    path = _local_path(source)
    directory = library_dir(home).resolve()
    if path is None or path.parent != directory or not path.is_file():
        return None
    return next((ref for ref in _entries(directory).values() if ref.file == path.name), None)


def _local_path(source: object) -> Path | None:
    """The resolved local path a source names (a path, ``~`` form or ``file://`` URL), else ``None``."""
    if not isinstance(source, str) or not source.strip():
        return None
    text = source.strip()
    if text[:7].lower() == "file://":
        text = text[7:]
    if "://" in text or text[:5].lower() == "data:":
        return None
    try:
        return Path(text).expanduser().resolve()
    except (OSError, ValueError, RuntimeError):
        return None


def foreign_saved_refusal(sources: list[object], home: str | Path | None = None) -> str | None:
    """Refusal when a source is a file in ANOTHER profile's saved-image library, else ``None``.

    A saved photo belongs to its profile: another profile can neither attach it by name nor send its
    file by path. The libraries are found from the canonical Hermes root (``<root>/image_references``
    for the default profile, ``<root>/profiles/<name>/image_references`` for named ones); any other
    file, including a copy taken out of a library, is an ordinary photo and is not affected."""
    from hermes_constants import get_default_hermes_root
    own_home = Path(home if home is not None else get_hermes_home()).resolve()
    root = get_default_hermes_root(home=own_home).resolve()
    for source in sources:
        path = _local_path(source)
        if path is None or path.parent.name != "image_references":
            continue
        owner_home = path.parent.parent
        if owner_home == root:
            owner = "default"
        elif owner_home.parent == root / "profiles" and not owner_home.name.startswith("."):
            owner = owner_home.name
        else:
            continue
        if owner_home != own_home:
            return (f"BLOCKED: {path.name} is a saved image of the '{owner}' profile; another profile "
                    "cannot send it. Generate without it, or save the photo in this profile with "
                    "`hermes images save`. Do not retry with a copy of the file.")
    return None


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


def takes_reference_images() -> bool:
    """Whether the configured image model takes reference images, read now in the bound profile.
    The attached-photo note names no provider: which route receives the photo is decided only when
    ``image_generate`` sends, and its approval names that route."""
    from tools.image_generation_tool import _active_image_capabilities  # never raises
    return "image" in set(_active_image_capabilities().get("modalities") or ())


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
        usable = takes_reference_images()
    use = ("Using it as an image generation reference uploads it to the image provider that handles "
           "that request; image_generate asks the user first, naming that provider." if usable else
           "The configured image model cannot take reference images, so it cannot use this photo.")
    block = (
        f"🖼️ {raw}: saved image reference '{ref.name}' (attached by the user by name)\n"
        f"Local path: {ref.path}\n"
        f"Saved {ref.saved_at} from {ref.source_name}, {ref.bytes} bytes, sha256 {ref.sha256[:12]}\n"
        f"{use}"
    )
    return None, block


def saved_identities(originals: list[object], resolved: list[object],
                     home: str | Path | None = None) -> dict[str, SavedReference]:
    """``{value sent: saved reference}`` for each source that named a saved photo before source
    confinement turned it into another form (a ``data:`` URL read inside the sandbox). ``originals``
    and ``resolved`` are the same sources position by position, before and after confinement."""
    return {sent: ref for original, sent in zip(originals, resolved)
            if isinstance(sent, str) and (ref := reference_for_path(original, home)) is not None}


def _source_bytes(source: str) -> bytes:
    """The bytes ``source`` (a ``data:`` URL or a local path / ``file://`` URL) carries now."""
    text = source.strip()
    if text[:5].lower() == "data:":
        import base64
        return base64.b64decode(text.partition(",")[2], validate=True)
    if text[:7].lower() == "file://":
        text = text[7:]
    path = Path(text).expanduser()
    if path.stat().st_size > _MAX_BYTES:
        raise ValueError(f"{path.name} is larger than {_MAX_BYTES // (1024 * 1024)} MB")
    return path.read_bytes()


def _as_data_url(data: bytes) -> str:
    import base64
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".gif": "image/gif", ".webp": "image/webp"}
    return f"data:{mime[_image_suffix(data[:12], 'the saved image')]};base64,{base64.b64encode(data).decode('ascii')}"


def _saved_by_digest(source: object, home: str | Path | None) -> SavedReference | None:
    """The saved photo a ``data:`` URL is a byte-for-byte copy of, if any."""
    if not (isinstance(source, str) and source.strip()[:5].lower() == "data:"):
        return None
    try:
        digest = hashlib.sha256(_source_bytes(source)).hexdigest()
    except ValueError:
        return None
    return next((ref for ref in list_references(home) if ref.sha256 == digest), None)


def approve_saved_uploads(sources: list[object], destination: str,
                          saved: dict[str, SavedReference] | None = None,
                          home: str | Path | None = None) -> tuple[list[object], str | None]:
    """Ask the user before ``image_generate`` uploads a saved photo.

    Returns ``(sources to send, None)`` when allowed (or no source is a saved photo), else
    ``(sources, refusal for the model)``. ``sources`` are exactly what the caller is about to send to
    ``destination``, the route that really receives them. A source is a saved photo when ``saved``
    (identity carried across source confinement, :func:`saved_identities`) names it, when it is the
    library path, or when it is a ``data:`` copy of a saved photo's bytes. The grant covers the bytes
    actually sent (by digest, so a replacement saved under the same name or a different file the
    sandbox returns is asked about again) for one destination, and an approved photo is sent as those
    exact bytes, so nothing is read again after the user said yes. With no one to ask it refuses."""
    saved = saved or {}
    plan = [(source, saved.get(source) if isinstance(source, str) else None) for source in sources]
    plan = [(source, ref or reference_for_path(source, home) or _saved_by_digest(source, home))
            for source, ref in plan]
    if not any(ref for _, ref in plan):
        return list(sources), None
    from approval.gate import _run_approval_gate
    out: list[object] = []
    for source, ref in plan:
        if ref is None:
            out.append(source)
            continue
        blocked = (f"BLOCKED: uploading the saved image '{ref.name}' to {destination} needs the user's "
                   "approval and did not get it. Do not retry with a copy of the file.")
        try:
            data = _source_bytes(str(source))
            sent = _as_data_url(data)
        except (OSError, ValueError, ImageReferenceError) as exc:
            return list(sources), f"BLOCKED: the saved image '{ref.name}' could not be read for approval ({exc})."
        digest = hashlib.sha256(data).hexdigest()
        changed = "" if digest == ref.sha256 else " (these bytes differ from the photo you saved)"
        result = _run_approval_gate(
            pattern_key=f"saved_image_upload:{ref.name}:{digest}:{destination}",
            description=f"Upload your saved image '{ref.name}' ({ref.source_name}, sha256 {digest[:12]}"
                        f"{changed}) to {destination} to generate an image?",
            display_target=f"image_generate: upload saved image '{ref.name}' to {destination}",
            subject=f"uploading saved image '{ref.name}' requires approval", noun="saved image uploads",
            advice="Generate without the saved image, or ask the user to approve the upload.",
            autoapprove_log_prefix="saved image upload", fail_closed_when_no_human=True,
            no_human_block_message=blocked)
        if not result.get("approved"):
            return list(sources), result.get("message") or blocked
        out.append(sent)
    return out, None
