"""Stage the reviewed official language-pack revision into a native payload as data.

The pin is the payload snapshot's own ``plugin-catalog/hermes-language-packs.yaml``,
so a build ships exactly the revision its source revision reviewed. Git object ids
authenticate the fetched tree (in the Nix build, ``builtins.fetchGit`` fetches and
asserts that revision before :func:`stage_fetched_checkout` sees it); only
translation catalogs, the manifest and the license are copied, under
``locales/language-packs/``. Pack tooling, workflows and
any other file in that revision never enter the payload. Every mismatch fails the
build: there is no fallback to another revision or to a partial set.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

CATALOG_ENTRY = "plugin-catalog/hermes-language-packs.yaml"
DESTINATION = "locales/language-packs"
PACK_NAME = "hermes-language-packs"
OFFICIAL_REPO = f"https://github.com/NousResearch/{PACK_NAME}"
# Surface name -> catalog file suffix under locales/ (core is <lang>.yaml).
SURFACE_SUFFIX = {"core": ".yaml", "tui": ".tui.yaml", "desktop": ".desktop.yaml"}
# plugin.yaml keys a data-only pack may declare; anything else could ask the
# loader for code (hooks, tools, dependencies) and is refused.
MANIFEST_KEYS = frozenset({"name", "label", "version", "manifest_version", "requires_hermes",
                           "description", "provides_locales"})
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_LANG_RE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*")
_DATA_MODE = "100644"


class LanguagePackError(ValueError):
    """The pinned pack cannot be staged exactly as reviewed."""


@dataclass(frozen=True)
class PackPin:
    repo: str
    sha: str
    version: str
    locales: tuple[str, ...]
    surfaces: tuple[str, ...]

    def expected_files(self) -> frozenset[str]:
        files = {"plugin.yaml", "LICENSE"}
        for lang in self.locales:
            files.update(f"locales/{lang}{SURFACE_SUFFIX[s]}" for s in self.surfaces)
            files.add(f"web/{lang}.json")
        return frozenset(files)


def _load_yaml(text: str, origin: str):
    from ruamel.yaml import YAML
    from ruamel.yaml.error import YAMLError

    try:
        return YAML(typ="safe", pure=True).load(StringIO(text))
    except YAMLError as exc:
        raise LanguagePackError(f"{origin} is not valid YAML: {exc}") from exc


def _string_list(value, origin: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise LanguagePackError(f"{origin} must be a non-empty list of strings")
    if len(set(value)) != len(value):
        raise LanguagePackError(f"{origin} repeats an entry")
    return tuple(value)


def read_pin(code: Path) -> PackPin:
    """The reviewed pin from the payload snapshot's catalog entry, validated."""
    entry = code / CATALOG_ENTRY
    if entry.is_symlink() or not entry.is_file():
        raise LanguagePackError(f"payload snapshot lacks the official pack entry {CATALOG_ENTRY}")
    data = _load_yaml(entry.read_text(encoding="utf-8-sig"), CATALOG_ENTRY)
    if not isinstance(data, dict):
        raise LanguagePackError(f"{CATALOG_ENTRY} must be a mapping")
    if data.get("name") != PACK_NAME or data.get("tier") != "official":
        raise LanguagePackError(f"{CATALOG_ENTRY} is not the official {PACK_NAME} entry")
    if data.get("repo") != OFFICIAL_REPO:
        raise LanguagePackError(f"{CATALOG_ENTRY} repo must be {OFFICIAL_REPO}, got {data.get('repo')!r}")
    sha, version = data.get("sha"), data.get("version")
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        raise LanguagePackError(f"{CATALOG_ENTRY} sha must be a full lowercase commit id")
    if not isinstance(version, str) or not version:
        raise LanguagePackError(f"{CATALOG_ENTRY} version is missing")
    locales = _string_list(data.get("provides_locales"), f"{CATALOG_ENTRY} provides_locales")
    for lang in locales:
        if lang == "en" or not _LANG_RE.fullmatch(lang):
            raise LanguagePackError(f"{CATALOG_ENTRY} provides an invalid locale id {lang!r}")
    surfaces = _string_list(data.get("locale_surfaces"), f"{CATALOG_ENTRY} locale_surfaces")
    unknown = set(surfaces) - SURFACE_SUFFIX.keys()
    if unknown:
        raise LanguagePackError(f"{CATALOG_ENTRY} names unknown locale surfaces {sorted(unknown)}")
    return PackPin(repo=OFFICIAL_REPO, sha=sha, version=version, locales=locales, surfaces=surfaces)


def _git(git_dir: Path, *args: str, timeout: int = 120) -> bytes:
    hooks = git_dir / "no-hooks"
    hooks.mkdir(exist_ok=True)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_DIR": str(git_dir)}
    result = subprocess.run(
        ["git", "-c", f"core.hooksPath={hooks}", "-c", "core.autocrlf=false", *args],
        env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise LanguagePackError(f"git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def fetch_pinned(pin: PackPin, git_dir: Path, *, remote: str | None = None) -> None:
    """Fetch exactly the pinned commit. ``remote`` only changes the transport (a mirror)."""
    subprocess.run(["git", "init", "-q", "--bare", str(git_dir)], check=True, timeout=60,
                   stdin=subprocess.DEVNULL, capture_output=True)
    _git(git_dir, "fetch", "-q", "--depth=1", "--no-tags", "--no-recurse-submodules",
         remote or pin.repo, pin.sha, timeout=600)
    resolved = _git(git_dir, "rev-parse", "--verify", f"{pin.sha}^{{commit}}").decode().strip()
    if resolved != pin.sha:
        raise LanguagePackError(f"fetched commit {resolved} is not the pinned {pin.sha}")


def _tree(git_dir: Path, sha: str) -> dict[str, tuple[str, str, str]]:
    """``{path: (mode, type, oid)}`` for every entry of the pinned commit."""
    entries = {}
    for record in _git(git_dir, "ls-tree", "-r", "-z", "--full-tree", sha).split(b"\0"):
        if record:
            meta, _, path = record.decode("utf-8").partition("\t")
            mode, kind, oid = meta.split()
            entries[path] = (mode, kind, oid)
    return entries


def select_data(pin: PackPin, tree: dict[str, tuple[str, str, str]]) -> dict[str, str]:
    """Validate the pinned tree's data surface; return ``{path: blob oid}`` to stage."""
    expected = pin.expected_files()
    data_dirs = ("locales/", "web/")
    unexpected = sorted(p for p in tree if p.startswith(data_dirs) and p not in expected)
    if unexpected:
        raise LanguagePackError(f"pinned pack carries undeclared data files: {unexpected}")
    missing = sorted(expected - tree.keys())
    if missing:
        raise LanguagePackError(f"pinned pack is incomplete, missing: {missing}")
    selected = {}
    for path in sorted(expected):
        mode, kind, oid = tree[path]
        if kind != "blob" or mode != _DATA_MODE:
            raise LanguagePackError(f"pinned pack entry is not a plain data file: {path} ({mode} {kind})")
        selected[path] = oid
    return selected


def _validate_manifest(pin: PackPin, text: str) -> None:
    manifest = _load_yaml(text, "plugin.yaml")
    if not isinstance(manifest, dict):
        raise LanguagePackError("plugin.yaml must be a mapping")
    extra = sorted(set(manifest) - MANIFEST_KEYS)
    if extra:
        raise LanguagePackError(f"plugin.yaml declares non-data keys: {extra}")
    if manifest.get("name") != PACK_NAME or str(manifest.get("version")) != pin.version:
        raise LanguagePackError("plugin.yaml name/version differ from the reviewed catalog entry")
    if _string_list(manifest.get("provides_locales"), "plugin.yaml provides_locales") != pin.locales:
        raise LanguagePackError("plugin.yaml provides_locales differ from the reviewed catalog entry")


def _validate_data(pin: PackPin, path: str, blob: bytes) -> None:
    if len(blob) > MAX_FILE_BYTES:
        raise LanguagePackError(f"{path} exceeds {MAX_FILE_BYTES} bytes")
    if b"\0" in blob:
        raise LanguagePackError(f"{path} is not text")
    try:
        text = blob.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LanguagePackError(f"{path} is not UTF-8") from exc
    if path == "plugin.yaml":
        _validate_manifest(pin, text)
    elif path.endswith(".json"):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LanguagePackError(f"{path} is not valid JSON: {exc}") from exc
        if not isinstance(value, dict) or not value:
            raise LanguagePackError(f"{path} must be a non-empty JSON object")
    elif path.endswith(".yaml"):
        value = _load_yaml(text, path)
        if not isinstance(value, dict) or not value:
            raise LanguagePackError(f"{path} must be a non-empty mapping")


def _checkout_tree(root: Path) -> dict[str, tuple[str, str, str]]:
    """:func:`_tree`'s shape for a checkout, keyed by path: a checkout keeps Git's modes, so a symlink
    or an executable stays visible to :func:`select_data` and is refused exactly as in a tree."""
    entries = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            entries[rel] = ("120000", "blob", rel)
        elif path.is_file():
            entries[rel] = ("100755" if path.stat().st_mode & 0o111 else _DATA_MODE, "blob", rel)
    return entries


def stage_language_packs(code: Path, *, remote: str | None = None) -> PackPin:
    """Write the pinned pack data under ``<code>/locales/language-packs`` or fail closed.

    ``code`` is a payload snapshot, never a developer checkout: the snapshot's
    own catalog decides the pin, and an existing destination is refused rather
    than merged or replaced.
    """
    def fetched(pin: PackPin, work: Path):
        git_dir = work / "git"
        fetch_pinned(pin, git_dir, remote=remote)
        return select_data(pin, _tree(git_dir, pin.sha)), lambda oid: _git(git_dir, "cat-file", "blob", oid)
    return _stage(code, fetched)


def stage_fetched_checkout(code: Path, checkout: Path, *, revision: str) -> PackPin:
    """:func:`stage_language_packs` from a checkout of ``revision`` that its fetcher authenticated.

    Only the Nix build calls this: ``builtins.fetchGit`` fetched exactly the catalog's ``rev`` from
    the official repo and asserted it, and the sandbox has no network for :func:`fetch_pinned`.
    ``revision`` must still be this payload's pin, and the checkout passes the same data checks.
    The CLI never takes a checkout, so a native build always fetches and verifies the commit itself.
    """
    def checked_out(pin: PackPin, _work: Path):
        if revision != pin.sha:
            raise LanguagePackError(f"checkout revision {revision} is not the pinned {pin.sha}")
        return select_data(pin, _checkout_tree(checkout)), lambda rel: (checkout / rel).read_bytes()
    return _stage(code, checked_out)


def _stage(code: Path, source) -> PackPin:
    """Validate the payload, take ``{path: id}`` and a reader from ``source(pin, work)``, then stage."""
    code = code.resolve()
    if (code / ".git").exists():
        raise LanguagePackError(f"refusing to stage into a git checkout: {code}")
    pin = read_pin(code)
    locales_dir = code / "locales"
    destination = code / DESTINATION
    if locales_dir.is_symlink() or not locales_dir.is_dir():
        raise LanguagePackError(f"payload snapshot lacks a real locales/ directory: {locales_dir}")
    if destination.exists() or destination.is_symlink():
        raise LanguagePackError(f"payload already carries {DESTINATION}; the source tree must not")
    with tempfile.TemporaryDirectory(prefix=".language-packs-", dir=locales_dir) as temp:
        work = Path(temp)
        selected, read = source(pin, work)
        staged, total = work / "staged", 0
        for path, oid in selected.items():
            blob = read(oid)
            total += len(blob)
            if total > MAX_TOTAL_BYTES:
                raise LanguagePackError(f"pinned pack data exceeds {MAX_TOTAL_BYTES} bytes")
            _validate_data(pin, path, blob)
            target = staged / path
            if not target.resolve().is_relative_to(staged.resolve()):
                raise LanguagePackError(f"pack path escapes the destination: {path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
            if os.name != "nt":
                target.chmod(0o644)
        written = {p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file()}
        if written != set(selected):
            raise LanguagePackError("staged pack inventory differs from the validated selection")
        staged.rename(destination)
    return pin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--code", type=Path, required=True,
                        help="payload snapshot root (holds plugin-catalog/ and locales/)")
    parser.add_argument("--remote", help="mirror URL or path serving the pinned commit (default: catalog repo)")
    args = parser.parse_args()
    try:
        pin = stage_language_packs(args.code, remote=args.remote)
    except (LanguagePackError, OSError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"language packs: {exc}\n")
    print(f"✓ staged {PACK_NAME}@{pin.sha} ({len(pin.locales)} locales) into "
          f"{(args.code / DESTINATION).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
