"""Safe ``tar.gz`` primitives shared by the profile and kanban transfer paths."""

from __future__ import annotations

import logging
import os
import posixpath
import shutil
import tarfile
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Optional

logger = logging.getLogger(__name__)


def _fsync_parent(path: str) -> None:
    """Make a just-renamed file's directory entry durable, and that directory's own entry (best effort).

    The grandparent is synced too because an export may have just created the directory.
    Stdlib-only on purpose: this module loads on the ``python -S`` early-recovery path
    (profile override), where ``utils`` and its ruamel import are unavailable.
    """
    if os.name == "nt":
        return
    parent = os.path.dirname(os.path.abspath(path))
    for directory in (parent, os.path.dirname(parent)):
        with suppress(OSError):
            fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(fd)
            finally:
                os.close(fd)


def normalize_archive_parts(member_name: str) -> list[str]:
    """Return safe path parts for an archive member, or raise ``ValueError``.

    Rejects absolute paths (POSIX and Windows, including drive letters), empty names, and any ``..``
    component. Backslashes are folded to ``/`` first so a Windows-authored archive can't smuggle a
    separator past the POSIX parse.
    """
    normalized_name = member_name.replace("\\", "/")
    posix_path = PurePosixPath(normalized_name)
    windows_path = PureWindowsPath(member_name)
    parts = [part for part in posix_path.parts if part not in {"", "."}]
    if (not normalized_name or posix_path.is_absolute() or windows_path.is_absolute()
            or windows_path.drive or not parts or ".." in parts):
        raise ValueError(f"Unsafe archive member path: {member_name}")
    return parts


def archive_parts_or_empty(member_name: str) -> tuple[str, ...]:
    """:func:`normalize_archive_parts` as a tuple, or ``()`` for a name it refuses (its caller reports those)."""
    try:
        return tuple(normalize_archive_parts(member_name))
    except ValueError:
        return ()


def _reject_drive_qualified_parts(parts: list[str], member_name: str) -> None:
    """Reject any path component carrying a Windows drive/root prefix (e.g. ``foo/D:evil.txt``),
    which resets a ``WindowsPath`` join outside the staging root."""
    if any(PureWindowsPath(part).drive or PureWindowsPath(part).root for part in parts):
        raise ValueError(f"Unsafe archive member path: {member_name}")


def _walk_leaves_root(parts: list[str], at: list[str], links: dict[str, str], following: frozenset[str]) -> bool:
    """Walk ``parts`` from the archive path ``at`` (updated in place), following ``links``; True once
    the walk leaves the archive's top-level directory ``at[0]``.

    Gives the verdict of the containment check in :func:`_create_archive_symlinks` without extracting:
    leaving the root counts even when the path walks back in by the root's name, a missing entry is
    judged by where it would be, and a link met again while it is being followed stays as it is.
    """
    for part in parts:
        if part == "..":
            if len(at) == 1:
                return True
            at.pop()
        elif part not in {"", "."}:
            path = "/".join([*at, part])
            target = links.get(path)
            if target is None or path in following:
                at.append(part)
                continue
            target = target.replace("\\", "/")
            if target.startswith("/") or PureWindowsPath(target).drive:
                return True
            if _walk_leaves_root(target.split("/"), at, links, following | {path}):
                return True
    return False


def _split_links(tree: Path, base_dir: str, source: str) -> tuple[dict[str, str], dict[str, str]]:
    """The symlinks of ``tree`` as ``{member name: target}``: those an import accepts, those it refuses.

    An absolute link into ``source`` (what ``tree`` was copied from) becomes the matching relative link.
    """
    links: dict[str, str] = {}
    for directory, dirs, files in os.walk(tree):
        for entry in (Path(directory, name) for name in (*dirs, *files)):
            if not entry.is_symlink():
                continue
            name, target = posixpath.join(base_dir, *entry.relative_to(tree).parts), os.readlink(entry)
            real = os.path.realpath(target) if os.path.isabs(target) else ""
            if real == source or real.startswith(source + os.sep):
                inside = posixpath.join(base_dir, *Path(os.path.relpath(real, source)).parts)
                target = posixpath.relpath(inside, posixpath.dirname(name))
            links[name] = target
    refused = {name: target for name, target in links.items()
               if _walk_leaves_root(name.split("/")[1:], [base_dir], links, frozenset())}
    return {name: target for name, target in links.items() if name not in refused}, refused


def make_targz(base: str, root_dir: str, base_dir: str, *, link_source: Optional[Path] = None,
                left_out: Optional[list[str]] = None) -> str:
    """Create ``<base>.tar.gz`` of ``root_dir/base_dir`` in GNU tar format.

    Writes to a sibling temp file and renames onto the archive path only after it is fully written
    and fsynced, so a crash after the rename cannot leave a zero-tailed archive in its place.
    ``root_dir/base_dir`` may be a symlink-preserving copy of ``link_source``: an absolute link into
    ``link_source`` (installers link ``lsp/bin/<server>`` that way) is then archived as the matching
    relative link, since :func:`safe_extract_targz` refuses absolute links. A link that
    leaves the copy is not archived, since that import would refuse the whole archive over it: it is
    logged, and added to ``left_out`` as ``path -> target``.
    """
    archive_path = f"{base}.tar.gz"
    dest_dir = os.path.dirname(archive_path) or "."
    tree = Path(root_dir) / base_dir
    kept, refused = _split_links(tree, base_dir, os.path.realpath(link_source)) if link_source is not None else ({}, {})

    def _importable(info: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        if info.name in refused:
            return None
        info.linkname = kept.get(info.name, info.linkname)
        return info

    fd, tmp_path = tempfile.mkstemp(dir=dest_dir, prefix=".archive_", suffix=".tar.gz.tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            with tarfile.open(fileobj=f, mode="w:gz", format=tarfile.GNU_FORMAT) as tf:
                tf.add(str(tree), arcname=base_dir, filter=_importable)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, archive_path)
        _fsync_parent(archive_path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_path)
        raise
    skipped = [f"{name.partition('/')[2]} -> {target}" for name, target in sorted(refused.items())]
    if skipped:
        logger.warning("Left out of %s, links that point outside '%s': %s", archive_path, base_dir, "; ".join(skipped))
    if left_out is not None:
        left_out.extend(skipped)
    return archive_path


def _create_archive_symlinks(links: list[tuple[tarfile.TarInfo, Path, Path]]) -> None:
    """Create the archive's symlinks after every file is written, then refuse any that escapes.

    Each entry is ``(member, path, root)``, ``root`` being the member's top-level directory. Links
    come last so no file or directory is ever written through one. Containment is judged on the
    real resolved path once all links exist, because a target such as ``y/../..`` only escapes
    through another link (``y``), and that link may come later in the archive. That final check
    runs with ``root`` moved to a random name: the caller publishes it under another name, so a
    link that leaves ``root`` and walks back in by its archive name (``../<root>/x``) would then
    point at another profile.
    """
    def _inside(root: Path, path: Path) -> bool:
        real_root, resolved = os.path.realpath(root), os.path.realpath(path)
        return resolved == real_root or resolved.startswith(real_root + os.sep)

    made: dict[Path, bool] = {}
    for member, target, root in links:
        # Every parent must be a real directory, so no link is created through another link
        # (in either archive order: a later link over an implied parent collides below).
        parents = target.relative_to(root).parents
        if PurePosixPath(member.linkname.replace("\\", "/")).is_absolute() \
                or PureWindowsPath(member.linkname).drive \
                or any((root / parent).is_symlink() for parent in parents):
            raise ValueError(f"Archive symlink escapes the destination: {member.name}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():  # must not replace a member already extracted
            raise ValueError(f"Archive symlink collides with another member: {member.name}")
        made[target] = _symlink(member, target)
    # Windows fixes a link's file/dir type at creation, and a link through another link created
    # later saw no directory yet: recreate mismatched ones until every type matches its target.
    for _ in links:
        wrong = [(m, t) for m, t, _r in links if made[t] != os.path.isdir(t)]
        if not wrong:
            break
        for member, target in wrong:
            target.unlink()
            made[target] = _symlink(member, target)
    for root in {root for _m, _t, root in links}:
        moved = root.with_name(f".{uuid.uuid4().hex}")
        root.rename(moved)
        try:
            for member, target, _r in [entry for entry in links if entry[2] == root]:
                if not _inside(moved, moved / target.relative_to(root)):
                    raise ValueError(f"Archive symlink escapes the destination: {member.name}")
        finally:
            moved.rename(root)


def _symlink(member: tarfile.TarInfo, target: Path) -> bool:
    """Create ``target`` -> ``member.linkname`` (either separator style); return the dir flag used."""
    link_text = member.linkname.replace("\\", "/").replace("/", os.sep)
    is_dir = os.path.isdir(target.parent / link_text)
    try:
        os.symlink(link_text, target, target_is_directory=is_dir)
    except OSError as exc:  # Windows without the symlink privilege (Developer Mode off)
        raise ValueError(f"Cannot create the archive symlink {member.name} on this system: {exc}") from exc
    return is_dir


def safe_extract_targz(archive: Path, destination: Path, *, allow_symlinks: bool = False) -> None:
    """Extract ``archive`` into ``destination`` without path escapes.

    Directories and regular files are extracted as-is. With ``allow_symlinks`` a symlink is
    recreated when it resolves inside its top-level archive directory (see
    :func:`_create_archive_symlinks`); otherwise it raises, as hardlinks and device nodes always
    do, so a tampered archive fails the import instead of landing a partial tree. ``destination``
    must be a fresh staging directory the caller discards on error.
    """
    links: list[tuple[tarfile.TarInfo, Path, Path]] = []
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            parts = normalize_archive_parts(member.name)
            if os.name == "nt":
                _reject_drive_qualified_parts(parts, member.name)
            target = destination.joinpath(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if member.issym() and allow_symlinks:
                links.append((member, target, destination / parts[0]))
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported archive member type: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            extracted = tf.extractfile(member)
            if extracted is None:
                raise ValueError(f"Cannot read archive member: {member.name}")
            with extracted, open(target, "wb") as dst:
                shutil.copyfileobj(extracted, dst)
            with suppress(OSError):
                os.chmod(target, member.mode & 0o777)
    _create_archive_symlinks(links)


def archive_root_dirs(archive: Path) -> set[str]:
    """Return the archive's top-level directory names.

    Transfer archives carry exactly one root directory, which names the thing being imported.
    Inspecting before extraction lets the caller resolve the target name (and refuse a malformed
    archive) without first mutating a live tree.
    """
    with tarfile.open(archive, "r:gz") as tf:
        return {parts[0] for member in tf.getmembers()
                for parts in [normalize_archive_parts(member.name)]
                if len(parts) > 1 or member.isdir()}


def copy_regular_files(src: Path, dst: Path) -> int:
    """Copy the regular files under ``src`` into ``dst``, skipping symlinks; return the count.

    Used on the *export* side so a symlink planted in an attachments or logs tree can't pull an
    arbitrary file into the archive. A missing ``src`` copies nothing.
    """
    if not src.is_dir():
        return 0
    copied = 0
    for entry in sorted(src.rglob("*")):
        if entry.is_symlink() or not entry.is_file():
            continue
        target = dst / entry.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry, target)
        copied += 1
    return copied


def write_staged_archive_file(staged: Path, rel: str, content: str) -> Path:
    """Write ``rel`` as a regular file inside a staged export tree without following symlinks.

    ``shutil.copytree(..., symlinks=True)`` preserves links from the live profile, so writing an
    overlay directly through ``target.write_text`` would follow a symlink at ``rel`` into the live
    filesystem and archive a link instead of the overlay. Unlink a symlink leaf and refuse any
    symlinked parent component instead.
    """
    parts = normalize_archive_parts(rel)
    _reject_drive_qualified_parts(parts, rel)
    cur = staged
    for part in parts[:-1]:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing to write through symlinked parent directory: {rel!r}")
        if cur.exists() and not cur.is_dir():
            raise ValueError(f"Parent path is not a directory: {rel!r}")
        cur.mkdir(exist_ok=True)
    target = cur / parts[-1]
    if target.is_symlink():
        target.unlink()
    elif target.is_dir():
        raise ValueError(f"Target path is a directory: {rel!r}")
    target.write_text(content, encoding="utf-8")
    return target
