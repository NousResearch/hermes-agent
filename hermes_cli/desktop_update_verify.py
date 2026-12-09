"""Read-only verification at the Windows Desktop handoff receipt boundary."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import struct

from hermes_cli._startup_fast import project_root_str
from hermes_cli.main_desktop import (
    _HTML_TAG_WITH_URL,
    _MODULE_TAG,
    _desktop_build_needed,
    _desktop_exe_integrity_error,
    _desktop_packaged_executable,
)

_WIN_UNPACKED_DIR_RE = re.compile(r"^win(?:-[a-z0-9]+)?-unpacked$", re.IGNORECASE)


def _verify_packaged_entry(resources: Path) -> None:
    """Read ASAR's Pickle header and the entry declared by packaged package.json.

    dist/** is unpacked by electron-builder. No Node install or application
    launch is needed at this boundary; this is not a full dependency audit.
    """
    archive = resources / "app.asar"
    try:
        with archive.open("rb") as stream:
            size, header_size, payload_size, json_size = struct.unpack("<4I", stream.read(16))
            if (size != 4 or header_size != payload_size + 4
                    or payload_size != 4 + ((json_size + 3) // 4) * 4
                    or not 0 < json_size <= 64 * 1024 * 1024
                    or 8 + header_size > archive.stat().st_size):
                raise ValueError("invalid ASAR header")
            header = json.loads(stream.read(json_size))

            def read_member(name: str) -> bytes:
                path = PurePosixPath(name)
                if not name or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                    raise ValueError("invalid ASAR entry path")
                node = header
                for part in path.parts:
                    node = node["files"][part]
                length = node["size"]
                if not isinstance(length, int) or length <= 0:
                    raise ValueError(f"empty ASAR entry: {name}")
                if node.get("unpacked"):
                    data = (resources / "app.asar.unpacked" / path).read_bytes()
                else:
                    offset = int(node["offset"])
                    if offset < 0 or 8 + header_size + offset + length > archive.stat().st_size:
                        raise ValueError(f"truncated ASAR entry: {name}")
                    stream.seek(8 + header_size + offset)
                    data = stream.read(length)
                if len(data) != length or not data.strip():
                    raise ValueError(f"incomplete ASAR entry: {name}")
                return data

            package = json.loads(read_member("package.json"))
            read_member(package["main"]).decode("utf-8")
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        raise RuntimeError(f"The updated Desktop archive or main entry is invalid: {exc}") from exc

    index = resources / "app.asar.unpacked" / "dist" / "index.html"
    try:
        html = index.read_text(encoding="utf-8-sig")
        if not any(_MODULE_TAG.search(match.group(0))
                   and match.group(0).lower().startswith("<script")
                   and not re.match(r"^[a-z]+:|^//", match.group(1), re.IGNORECASE)
                   for match in _HTML_TAG_WITH_URL.finditer(html)):
            raise ValueError("renderer has no local module entry")
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"The updated Desktop renderer entry is invalid: {exc}") from exc


def checkout_root() -> Path:
    """The checkout this module was imported from: the only root the receipt may describe."""
    return Path(project_root_str())


def _root_to_verify(project_root: Path | None) -> Path:
    """The root the receipt may describe: a caller's root is a hint, not a contract.

    The hand-off script is read before the pull, so an update that ships a fix to
    the caller side cannot apply it to its own run: a pre-fix ``windows.ps1`` still
    passes ``Path.cwd()``, which is HERMES_HOME and never holds a packaged Desktop
    app. Honour a caller-supplied root only while it actually carries one, and fall
    back to the checkout this module was imported from -- the tree the update just
    wrote. A supplied root that does carry a packaged app is still verified as
    given, so real damage there stays fail-closed.
    """
    if project_root is None:
        return checkout_root()
    if _desktop_packaged_executable(project_root / "apps" / "desktop") is not None:
        return project_root
    return checkout_root()


def _normalize_windows_path(raw: str | Path) -> tuple[str, tuple[str, ...]] | None:
    """Parse and lexically normalize a Windows path without touching the host filesystem.

    Returns ``(anchor_lower, normalized_segments_lower)`` for a rooted path, or ``None``
    when *raw* is empty, relative/drive-relative (``C:foo``), or a verbatim ``\\\\?\\``
    path carrying ``..`` segments.
    """
    text = os.fspath(raw).strip()
    if not text:
        return None
    verbatim = False
    upper = text.upper()
    if upper.startswith("\\\\?\\UNC\\") or upper.startswith("//?/UNC/"):
        text = "\\\\" + text[8:]
        verbatim = True
    elif upper.startswith("\\\\?\\") or upper.startswith("//?/"):
        text = text[4:]
        verbatim = True
    parsed = PureWindowsPath(text)
    if not parsed.root:
        return None
    anchor = (parsed.drive + parsed.root).lower()
    raw_segments = parsed.parts[1:] if parsed.anchor else parsed.parts
    if verbatim and ".." in raw_segments:
        return None
    segments: list[str] = []
    for part in raw_segments:
        if not part or part == ".":
            continue
        if part == "..":
            if segments:
                segments.pop()
            continue
        segments.append(part.lower())
    return anchor, tuple(segments)


def windows_relaunch_skew_error(
    install_root: str | Path,
    relaunch_exe: str | Path | None,
    *,
    rebuilt_exe: str | Path | None = None,
) -> str | None:
    """Return an actionable error when *relaunch_exe* sits outside this checkout's unpacked app.

    Mirrors ``scripts/desktop-update/posix.sh::linux_gate`` using pure Windows path semantics
    (case-insensitive, segment-bounded, lexical ``..`` resolution) so the contract is verifiable
    on every host OS. Empty or omitted *relaunch_exe* returns ``None``.
    """
    if relaunch_exe is None:
        return None
    relaunch_str = os.fspath(relaunch_exe).strip()
    if not relaunch_str:
        return None
    norm_root = _normalize_windows_path(install_root)
    norm_exe = _normalize_windows_path(relaunch_str)
    if norm_root is not None and norm_exe is not None:
        root_anchor, root_parts = norm_root
        exe_anchor, exe_parts = norm_exe
        release_parts = (*root_parts, "apps", "desktop", "release")
        if (
            exe_anchor == root_anchor
            and len(exe_parts) > len(release_parts) + 1
            and exe_parts[: len(release_parts)] == release_parts
            and _WIN_UNPACKED_DIR_RE.fullmatch(exe_parts[len(release_parts)])
        ):
            return None
    rebuilt_str = os.fspath(rebuilt_exe).strip() if rebuilt_exe is not None else ""
    if rebuilt_str:
        return (
            f"Backend updated, but the external Windows Desktop install at {relaunch_str} "
            f"was not replaced. Launch the rebuilt app at {rebuilt_str}, or update or reinstall "
            "the Desktop app to match."
        )
    return (
        f"Backend updated, but the external Windows Desktop install at {relaunch_str} "
        "was not replaced. Update or reinstall the Desktop app to match."
    )


def _check_relaunch_skew(
    project_root: Path,
    relaunch_exe: str | Path | None,
    *,
    rebuilt_exe: Path | None = None,
) -> str | None:
    """Check relaunch skew lexically, falling back to realpath match when both paths exist."""
    skew = windows_relaunch_skew_error(project_root, relaunch_exe, rebuilt_exe=rebuilt_exe)
    if skew is None or relaunch_exe is None:
        return None
    relaunch_str = os.fspath(relaunch_exe).strip()
    if _normalize_windows_path(relaunch_str) is None:
        return skew
    relaunch_path = Path(relaunch_str)
    try:
        both_exist = project_root.exists() and relaunch_path.exists()
        if both_exist:
            resolved_skew = windows_relaunch_skew_error(
                project_root.resolve(),
                relaunch_path.resolve(),
                rebuilt_exe=rebuilt_exe,
            )
            if resolved_skew is None:
                return None
    except (OSError, ValueError):
        return skew
    return skew


def verify_windows_desktop_update(
    project_root: Path | None = None,
    *,
    relaunch_exe: str | Path | None = None,
) -> None:
    """Raise when a zero-exit updater left an incomplete, stale, or skewed packaged app.

    The root defaults to the imported checkout, never the caller's cwd: the hand-off
    is spawned from HERMES_HOME by the pre-update Desktop, and a cwd-derived root
    reported a healthy install as "Desktop executable is missing" (Sep 2026). A
    caller-supplied root with no packaged app falls back to that same checkout, so a
    stale in-flight hand-off cannot fail a healthy install either.
    """
    project_root = _root_to_verify(project_root)
    desktop = project_root / "apps" / "desktop"
    executable = _desktop_packaged_executable(desktop)
    if executable is None:
        skew = _check_relaunch_skew(project_root, relaunch_exe)
        if skew:
            raise RuntimeError(skew)
        raise RuntimeError("The updated Desktop executable is missing")
    error = _desktop_exe_integrity_error(executable)
    if error:
        raise RuntimeError(f"The updated Desktop executable is invalid: {error}")
    _verify_packaged_entry(executable.parent / "resources")
    if _desktop_build_needed(desktop, project_root, source_mode=False):
        raise RuntimeError("The updated Desktop build is stale, unstamped, or incomplete")
    skew = _check_relaunch_skew(project_root, relaunch_exe, rebuilt_exe=executable)
    if skew:
        raise RuntimeError(skew)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the packaged Windows Desktop build after a hand-off update.",
    )
    parser.add_argument(
        "--install-root",
        default=None,
        help="Optional checkout root hint (falls back to the imported checkout when absent).",
    )
    parser.add_argument(
        "--relaunch-exe",
        default=None,
        help="Optional Desktop executable path the hand-off intends to relaunch.",
    )
    args = parser.parse_args(argv)
    project_root = Path(args.install_root) if args.install_root else None
    verify_windows_desktop_update(project_root, relaunch_exe=args.relaunch_exe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
