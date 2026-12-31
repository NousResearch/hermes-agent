"""``hermes skin install`` — install skins from a repo, an archive, or a directory.

A skin is YAML in ``$HERMES_HOME/skins``, so installing one used to mean finding
the file by hand and copying it in. This module fetches a source, finds the skin
files, checks them, and installs each one atomically, backing up whatever it
replaces.

Security posture: a skin is data, but it is data that reaches a terminal (branding
strings) and the desktop GUI (``customCSS`` is injected as a ``<style>`` tag). So
nothing here is executed, and every installed value is screened:

- colors must be ``#rrggbb``;
- no string may contain C0 or C1 control characters, which is how a branding line
  would smuggle terminal escapes (OSC 52 clipboard writes, title spoofing);
- ``customCSS`` may not pull remote resources (``url()``, ``image-set()``,
  ``@import``), with CSS escapes decoded first so ``\\75rl()`` is still ``url()``.

A remote tarball is never unpacked to disk. Only candidate ``*.yaml`` members are
read out of it under a size cap, which removes path traversal and archive bombs as
a class rather than filtering for them.
"""

from __future__ import annotations

import io
import os
import re
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from hermes_cli.skin_engine import _BUILTIN_SKINS
from hermes_constants import display_hermes_home, get_hermes_home

# Caps. A skins repo is a handful of small YAML files; anything past these is not one.
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_SKIN_FILE_BYTES = 64 * 1024
MAX_SKINS = 50
MAX_MEMBERS = 4000
FETCH_TIMEOUT_S = 60

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_SHORT_RE = re.compile(r"^(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+)$")
_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+?)(?:\.git)?"
    r"(?:/tree/(?P<ref>[^\s/]+))?/?$"
)
# CSS that fetches, executes, or binds: none of it belongs in a theme. ``image()``,
# ``image-set()`` and ``src()`` are here because they accept a bare string URL. The
# lookbehind keeps ``scroll-behavior`` and ``overscroll-behavior`` usable.
_CSS_DENY_RE = re.compile(
    r"@import|url\(|src\(|image\(|image-set\(|expression\(|javascript:"
    r"|(?<![\w-])behavior\s*:|-moz-binding", re.IGNORECASE)
# A CSS escape: 1-6 hex digits and one optional whitespace, a line continuation, or a
# literal character.
_CSS_ESCAPE_RE = re.compile(
    r"\\(?:(?P<hex>[0-9a-fA-F]{1,6})(?:\r\n|[ \t\r\n\f])?|(?P<newline>\r\n|[\n\r\f])|(?P<char>.))",
    re.DOTALL)
# C0 (except tab and newline), DEL, and C1: U+009B is CSI and U+009D is OSC without an ESC.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


class SkinInstallError(Exception):
    """A source, file, or value that cannot be installed."""


@dataclass(frozen=True)
class Source:
    """Where skins come from: a GitHub repo or a local directory."""

    kind: str                       # "github" | "local"
    label: str                      # what to print
    owner: str = ""
    repo: str = ""
    ref: str = ""
    path: Path | None = None        # local directory


@dataclass
class Candidate:
    """One skin file found in a source."""

    filename: str
    raw: bytes
    data: dict[str, Any]
    name: str


def parse_source(source: str, ref: str = "") -> Source:
    """Parse ``owner/repo``, a GitHub URL, ``owner/repo@ref``, or a local path."""
    text = (source or "").strip()
    if not text:
        raise SkinInstallError("no source given")

    local = Path(text).expanduser()
    if local.is_dir():
        return Source(kind="local", label=str(local), path=local.resolve())

    shorthand_ref = ""
    if "@" in text and not text.startswith("http") and "/" in text:
        text, _, shorthand_ref = text.partition("@")
    effective_ref = ref or shorthand_ref

    match = _URL_RE.match(text) or _SHORT_RE.match(text)
    if not match:
        raise SkinInstallError(
            f"{source!r} is not a GitHub repo (owner/repo), a GitHub URL, or a local directory")
    owner, repo = match.group("owner"), match.group("repo")
    for part, what in ((owner, "owner"), (repo, "repo")):
        if part in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]+", part):
            raise SkinInstallError(f"invalid {what} {part!r}")
    url_ref = match.groupdict().get("ref") or ""
    if url_ref and effective_ref and url_ref != effective_ref:
        raise SkinInstallError(f"--ref {effective_ref!r} conflicts with the URL's /tree/{url_ref}")
    return Source(kind="github", label=f"https://github.com/{owner}/{repo}",
                  owner=owner, repo=repo, ref=effective_ref or url_ref)


def _github_tarball(source: Source) -> bytes:
    """Download a repo tarball, refusing anything larger than the cap."""
    ref = source.ref or "HEAD"
    url = f"https://codeload.github.com/{source.owner}/{source.repo}/tar.gz/{ref}"
    request = urllib.request.Request(url, headers={"User-Agent": "hermes-skin-install"})
    try:
        with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_S) as response:
            declared = response.headers.get("Content-Length")
            if declared and declared.isdigit() and int(declared) > MAX_ARCHIVE_BYTES:
                raise SkinInstallError(
                    f"{source.label} archive is {int(declared) // 1024 // 1024} MiB, over the "
                    f"{MAX_ARCHIVE_BYTES // 1024 // 1024} MiB cap")
            blob = response.read(MAX_ARCHIVE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise SkinInstallError(
            f"could not download {source.label} at {ref!r}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise SkinInstallError(f"could not reach {source.label}: {exc.reason}") from exc
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise SkinInstallError(
            f"{source.label} archive is over the {MAX_ARCHIVE_BYTES // 1024 // 1024} MiB cap")
    return blob


def _relative_member_name(name: str) -> str:
    """Drop the tarball's single top-level directory, keeping a relative path."""
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if len(parts) < 2 or any(p == ".." for p in parts):
        return ""
    return "/".join(parts[1:])


def _subdir_candidates(rel_names: Iterable[str], subdir: str) -> list[str]:
    """Files directly inside ``subdir`` (default: ``skins/``, else the root)."""
    names = list(rel_names)
    if subdir:
        prefix = subdir.rstrip("/") + "/"
        return [n for n in names if n.startswith(prefix) and "/" not in n[len(prefix):]]
    nested = [n for n in names if n.startswith("skins/") and "/" not in n[len("skins/"):]]
    if nested:
        return nested
    return [n for n in names if "/" not in n]


def _is_yaml(name: str) -> bool:
    return name.lower().endswith((".yaml", ".yml"))


def _check_subdir(subdir: str) -> str:
    cleaned = (subdir or "").strip().strip("/")
    if not cleaned:
        return ""
    if any(part in ("", ".", "..") for part in cleaned.split("/")):
        raise SkinInstallError(f"--path {subdir!r} must be a relative subdirectory")
    return cleaned


def _scan_strings(data: dict[str, Any], filename: str) -> Iterable[str]:
    """Every string in ``data``, keys included.

    YAML aliases make this a graph, not a tree: a shared node is visited once, so nested
    aliases cannot blow the walk up, and a node inside itself is refused.
    """
    active: set[int] = set()
    done: set[int] = set()
    stack: list[tuple[Any, bool]] = [(data, False)]
    while stack:
        node, leaving = stack.pop()
        if leaving:
            active.discard(id(node))
            done.add(id(node))
        elif isinstance(node, str):
            yield node
        elif isinstance(node, (dict, list, tuple, set)) and id(node) not in done:
            if id(node) in active:
                raise SkinInstallError(f"{filename}: a YAML alias refers to itself")
            active.add(id(node))
            stack.append((node, True))
            children = [*node.keys(), *node.values()] if isinstance(node, dict) else node
            stack.extend((child, False) for child in children)


def _reject_control_characters(data: dict[str, Any], filename: str) -> None:
    """Terminal escapes in a branding string are an injection, not a style."""
    for text in _scan_strings(data, filename):
        match = _CONTROL_RE.search(text)
        if match:
            raise SkinInstallError(
                f"{filename}: contains a control character (U+{ord(match.group()):04X}); skin "
                "strings may not carry terminal escapes")


def _decode_css_escape(match: re.Match[str]) -> str:
    if match.group("hex"):
        code = int(match.group("hex"), 16)
        return chr(code) if 0 < code <= 0x10FFFF else "\ufffd"
    return match.group("char") or ""


def _check_css(css: str, filename: str) -> None:
    """Refuse CSS that loads remote resources or executes, however it is spelled."""
    match = _CSS_DENY_RE.search(_CSS_ESCAPE_RE.sub(_decode_css_escape, css))
    if match:
        raise SkinInstallError(
            f"{filename}: customCSS contains {match.group()!r}; a skin may not load remote "
            "resources or execute CSS")


def _check_values(data: dict[str, Any], filename: str) -> None:
    """Check the shape of every section the skin engine reads."""
    palettes = ("colors", "light_colors", "dark_colors")
    for section in (*palettes, "branding", "spinner", "tool_emojis"):
        if section in data and not isinstance(data[section], dict):
            raise SkinInstallError(f"{filename}: {section} must be a mapping")
    for key in ("tool_prefix", "banner_logo", "banner_hero", "customCSS"):
        if key in data and not isinstance(data[key], str):
            raise SkinInstallError(f"{filename}: {key} must be a string")

    for section in palettes:
        for key, value in data.get(section, {}).items():
            if not isinstance(key, str):
                raise SkinInstallError(f"{filename}: {section} key {key!r} is not a string")
            if not isinstance(value, str) or not _HEX_RE.match(value):
                raise SkinInstallError(
                    f"{filename}: {section}.{key} = {value!r} is not a #rrggbb hex color")
    for key, value in data.get("branding", {}).items():
        if not isinstance(value, str):
            raise SkinInstallError(
                f"{filename}: branding.{key} = {value!r} is not a string (quote it)")

    _check_css(data.get("customCSS", ""), filename)


def _load_candidate(filename: str, raw: bytes) -> Candidate:
    """Parse and screen one skin file. Raises :class:`SkinInstallError`."""
    import hermes_yaml as yaml

    if _CONTROL_RE.search(filename):
        raise SkinInstallError(f"{filename!r}: file name contains a control character")
    if len(raw) > MAX_SKIN_FILE_BYTES:
        raise SkinInstallError(
            f"{filename}: {len(raw) // 1024} KiB is over the "
            f"{MAX_SKIN_FILE_BYTES // 1024} KiB skin-file cap")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SkinInstallError(f"{filename}: not UTF-8") from exc
    try:
        data = yaml.safe_load(text)
    except Exception as exc:  # hermes_yaml surfaces several parser failures
        raise SkinInstallError(f"{filename}: invalid YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise SkinInstallError(f"{filename}: expected a YAML mapping at the top level")
    # First, because the checks below quote keys and values from the file in their errors.
    _reject_control_characters(data, filename)

    name = data.get("name")
    if not isinstance(name, str) or not _SLUG_RE.match(name):
        raise SkinInstallError(
            f"{filename}: name {name!r} must be lowercase letters, digits, dot, dash or "
            "underscore (max 64)")
    stem = Path(filename).stem
    if stem != name:
        raise SkinInstallError(
            f"{filename}: file name must match name: {name!r} (expected {name}.yaml)")

    _check_values(data, filename)
    return Candidate(filename=filename, raw=raw, data=data, name=name)


def _collect_from_local(source: Source, subdir: str) -> list[Candidate]:
    root = source.path
    assert root is not None
    search_root = root / subdir if subdir else root
    if not search_root.is_dir():
        raise SkinInstallError(f"{search_root} is not a directory")

    if subdir:
        paths = [p for p in sorted(search_root.iterdir()) if p.is_file()]
    else:
        nested = search_root / "skins"
        paths = [p for p in sorted(nested.iterdir()) if p.is_file()] if nested.is_dir() else [
            p for p in sorted(search_root.iterdir()) if p.is_file()]

    candidates: list[Candidate] = []
    for path in paths:
        if path.is_symlink() or not _is_yaml(path.name):
            continue
        if len(candidates) >= MAX_SKINS:
            raise SkinInstallError(f"{source.label}: more than {MAX_SKINS} skin files")
        candidates.append(_load_candidate(path.name, path.read_bytes()))
    return candidates


def _collect_from_tarball(source: Source, subdir: str) -> list[Candidate]:
    blob = _github_tarball(source)
    try:
        archive = tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz")
    except tarfile.TarError as exc:
        raise SkinInstallError(f"{source.label}: response was not a tar.gz archive") from exc

    with archive:
        members = [m for m in archive.getmembers() if m.isfile()]
        if len(members) > MAX_MEMBERS:
            raise SkinInstallError(
                f"{source.label}: archive has {len(members)} files, over the {MAX_MEMBERS} cap")
        # Nothing is extracted to disk: candidates are read out of the stream, so a
        # member path can never escape the target directory.
        by_name = {}
        for member in members:
            rel = _relative_member_name(member.name)
            if rel and _is_yaml(rel):
                by_name[rel] = member
        chosen = _subdir_candidates(by_name, subdir)
        if not chosen:
            where = subdir or "skins/ or the repo root"
            raise SkinInstallError(f"{source.label}: no YAML files found in {where}")
        if len(chosen) > MAX_SKINS:
            raise SkinInstallError(f"{source.label}: more than {MAX_SKINS} skin files")

        candidates: list[Candidate] = []
        for rel in sorted(chosen):
            member = by_name[rel]
            if member.size > MAX_SKIN_FILE_BYTES:
                raise SkinInstallError(
                    f"{rel!r}: {member.size // 1024} KiB is over the "
                    f"{MAX_SKIN_FILE_BYTES // 1024} KiB skin-file cap")
            handle = archive.extractfile(member)
            raw = handle.read(MAX_SKIN_FILE_BYTES + 1) if handle else b""
            candidates.append(_load_candidate(Path(rel).name, raw))
        return candidates


def collect(source: Source, subdir: str = "") -> list[Candidate]:
    """Find and screen every skin file in ``source``."""
    cleaned = _check_subdir(subdir)
    candidates = (_collect_from_local(source, cleaned) if source.kind == "local"
                  else _collect_from_tarball(source, cleaned))
    if not candidates:
        raise SkinInstallError(f"{source.label}: no skin YAML files found")
    return candidates


def _skins_dir() -> Path:
    return get_hermes_home() / "skins"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so a crash cannot leave a truncated skin."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _backup(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.bak-{stamp}")
    backup.write_bytes(path.read_bytes())
    return backup


def install(candidates: list[Candidate], *, force: bool = False, dry_run: bool = False,
            only: Iterable[str] | None = None) -> int:
    """Install each candidate into ``$HERMES_HOME/skins``.

    Returns the number of skins installed. Existing files are skipped unless
    ``force`` is set, in which case they are backed up first. A skin whose name
    matches a built-in also requires ``force``, because it would shadow it.
    """
    wanted = {n for n in (only or []) if n}
    if wanted:
        missing = wanted - {c.name for c in candidates}
        if missing:
            available = ", ".join(sorted(c.name for c in candidates))
            raise SkinInstallError(
                f"not in this source: {', '.join(sorted(missing))} (available: {available})")

    target_dir = _skins_dir()
    installed = 0
    for candidate in sorted(candidates, key=lambda c: c.name):
        if wanted and candidate.name not in wanted:
            continue
        dest = target_dir / f"{candidate.name}.yaml"

        if candidate.name in _BUILTIN_SKINS and not force:
            print(f"  skipped {candidate.name}: shadows the built-in skin of that name "
                  "(pass --force to replace it)", file=sys.stderr)
            continue
        if dest.exists() and not force:
            print(f"  skipped {candidate.name}: already installed at "
                  f"{display_hermes_home()}/skins/{dest.name} (pass --force to replace it; "
                  "the current file is backed up first)", file=sys.stderr)
            continue

        description = str(candidate.data.get("description") or "").strip()
        suffix = f" — {description}" if description else ""
        if dry_run:
            print(f"  would install {candidate.name}{suffix}")
            installed += 1
            continue

        target_dir.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            print(f"  backup {dest.name} -> {_backup(dest).name}")
        _atomic_write_bytes(dest, candidate.raw)
        print(f"  ✓ {candidate.name}{suffix}")
        installed += 1
    return installed


def install_source(source_text: str, *, ref: str = "", subdir: str = "", force: bool = False,
                   dry_run: bool = False, only: Iterable[str] | None = None) -> int:
    """Parse, fetch, screen and install. Returns the installed count."""
    source = parse_source(source_text, ref)
    candidates = collect(source, subdir)
    verb = "Would install" if dry_run else "Installing"
    print(f"{verb} from {source.label} ({len(candidates)} skin "
          f"{'file' if len(candidates) == 1 else 'files'})")

    installed = install(candidates, force=force, dry_run=dry_run, only=only)
    if dry_run:
        print("Dry run: nothing was written.")
        return installed
    if not installed:
        print("Nothing installed.", file=sys.stderr)
        return 0
    names = sorted({c.name for c in candidates if c.name in {
        p.stem for p in _skins_dir().glob("*.yaml")}})
    if names:
        print(f"\nActivate one with:  hermes config set display.skin {names[0]}")
        print("Then list them with: hermes skin list")
    return installed
