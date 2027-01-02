"""Measure the names of every plugin-catalog entry at its pinned commit, without running plugin code.

    python evals/plugin_identity/census_catalog.py --out <dir> [--jobs 8] [--limit N]

Per entry: the catalog name, file stem and source folder, the manifest ``name`` (with the type YAML
parses it as), the id its Desktop part exports (read from source by
:func:`hermes_cli.plugin_naming.read_desktop_id`) and its ``hermes_agent.*`` entry-point names. Writes
``<dir>/results.json`` and prints a markdown summary that lists every place two names differ.

Each repository is fetched once per pinned commit into ``<dir>/src/`` as a bare, shallow, blob-filtered
clone, and only the few files the census reads are downloaded. Nothing is checked out. A commit or file
that is already there is not fetched again, so an interrupted run continues where it stopped. Two runs must
not share a ``<dir>`` at the same time.

Symbolic links count as they do for the installers. A plugin folder or manifest that is a link is followed, inside
the repository only. A Desktop part that is a link or contains one is not installed, so it is reported as an error
and not as a Desktop part. The differences we know of:

- a ``plugin.json`` that links out of its plugin folder is read here, and the installers refuse it
- a ``plugin.yaml`` that links to a file outside the repository is not read here, and the installers follow it
- a link under ``__pycache__`` does not matter here when ``plugin.js`` is at the root of the plugin folder, and the
  webapp's Desktop installer refuses such a plugin
- a plugin folder that is a link is followed here, and the app's own Desktop installer refuses it
"""

from __future__ import annotations

import argparse
import collections
import errno
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import hermes_yaml as yaml
from hermes_cli.desktop_plugin_halves import ROOT_LAYOUT_SKIP
from hermes_cli.plugin_catalog import PluginCatalogEntry, entry_from_mapping, get_catalog_dir
from hermes_cli.plugin_naming import read_desktop_id
from hermes_cli.plugins_manifest import MANIFEST_FILES
from utils import atomic_json_write

DASHBOARD_MANIFEST = "dashboard/manifest.json"
# The order Desktop picks its entry in (``DESKTOP_SOURCE_DIRS``, apps/desktop/electron/desktop-plugins-root.ts).
DESKTOP_ENTRIES = ("plugin.js", "desktop/plugin.js")
PLUGIN_FILES = (*MANIFEST_FILES, DASHBOARD_MANIFEST, *DESKTOP_ENTRIES, "pyproject.toml")
IDENTIFIER_RE = re.compile(r"[a-z0-9_-]{1,64}")
_SYMLINK_MODE = "120000"
_FETCH_ATTEMPTS = 4
# GitHub gives this same answer for a repository that is gone or private and for a client it slows down.
# A catalog repository known to be public tells the two apart.
_ASKS_FOR_LOGIN = "could not read Username"
_PUBLIC_REPO = "https://github.com/NousResearch/hermes-official-plugins"
_SLOWED_DOWN_WAIT_SECONDS = 120
_SLOWED_DOWN_WAITS = 30
# Answers that say so when a host slows a client down, whatever the status code.
_SLOWED_DOWN_RE = re.compile(r"rate limit|too many requests|returned error: 429", re.IGNORECASE)
# Answers about this repository that a second try cannot change. The last is git's own text for a 404.
_PERMANENT_FETCH_ERRORS = {
    re.compile(r"not our ref"): "commit_unavailable",
    re.compile(r"Repository not found"): "repo_unavailable",
    re.compile(r"repository '[^']*' not found"): "repo_unavailable",
}
# A host refuses a blocked repository and a busy client alike, so only a refusal that lasts counts.
_REFUSED = "returned error: 403"
# What the system answers when a value of an entry is too long for a folder name or for a git command.
_VALUE_TOO_LONG = (errno.ENAMETOOLONG, errno.E2BIG)
_STORED_DETAIL = 400   # characters of an error text kept in the report, from its end


class CensusError(Exception):
    """An entry that cannot be read, with a stable ``kind`` for counting."""

    def __init__(self, kind: str, detail: str) -> None:
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


@dataclass(frozen=True)
class CatalogFile:
    """One ``plugin-catalog/*.yaml``: ``entry`` is ``None`` when Hermes would not accept the file, or when a
    value in it cannot be encoded or holds a NUL character."""

    stem: str
    name: Any
    entry: PluginCatalogEntry | None


def catalog_files(root: Path) -> list[CatalogFile]:
    """Every entry file, including one the catalog loader skips (it must show up as a failure)."""
    files = []
    for path in sorted(root.glob("*.yaml")):
        if path.name == "removed.yaml":
            continue
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            name = data.get("name") if isinstance(data, dict) else None
            entry = entry_from_mapping(data, str(path))
            _check_text(name, *((entry.repo, entry.subdir) if entry else ()))
        except (OSError, ValueError, RecursionError, yaml.YAMLError):
            name = entry = None
        files.append(CatalogFile(path.stem, name, entry))
    return files


def _check_text(*values: Any) -> None:
    """Raise ``ValueError`` for a value that cannot be encoded or that holds a NUL character."""
    if b"\0" in "\n".join(map(str, values)).encode():
        raise ValueError("a value holds a NUL character")


class PinnedRepo:
    """A bare, shallow, blob-filtered clone holding the pinned commits of one repository."""

    def __init__(self, url: str, path: Path) -> None:
        self._url = url
        self._path = path
        self._lock = threading.Lock()

    def read(self, sha: str, folder: str, names: Iterable[str]) -> dict[str, bytes]:
        """The content of each of *names* that exists in *folder* at *sha*."""
        with self._lock:
            self._ensure_commit(sha)
            linked = self._tree(sha, folder) is None
            if linked and self._tree(sha, folder, follow=True) is None:
                raise CensusError("subdir_missing", f"no folder {folder!r} at the pinned commit")
            oids = self._blob_ids(sha, folder, names, linked=linked)
            self._ensure_blobs(sorted(set(oids.values())))
            return {name: self._git("cat-file", "blob", oid) for name, oid in oids.items()}

    def desktop_link(self, sha: str, folder: str, entry: str) -> str | None:
        """A symbolic link in the Desktop part whose ``plugin.js`` is *entry*. The installers refuse a part with one
        (``check_desktop_tree``); a part at the root is the whole plugin folder, without what its copy leaves out."""
        half = posixpath.dirname(entry)
        with self._lock:
            tree = self._tree(sha, folder) or self._tree(sha, folder, follow=True)
            listing = self._git("ls-tree", "-r", "-z", str(tree), *(["--", half] if half else []))
        for row in filter(None, listing.decode("utf-8", "replace").split("\0")):
            meta, path = row.split("\t", 1)
            if meta.startswith(_SYMLINK_MODE) and (half or not set(ROOT_LAYOUT_SKIP) & set(path.split("/"))):
                return path
        return None

    def _tree(self, sha: str, folder: str, *, follow: bool = False) -> str | None:
        """The id of *folder*'s tree. With *follow*, also when links inside the repository lead to it."""
        links = ["--follow-symlinks"] if follow else []
        found = self._git("cat-file", "--batch-check=%(objecttype) %(objectname)", *links,
                          stdin=f"{sha}:{folder}\n", offline=not follow).decode().split()
        return found[1] if len(found) == 2 and found[0] == "tree" else None

    def _ensure_commit(self, sha: str) -> None:
        if not self._git("config", "--get", "remote.origin.url", check=False):
            self._path.mkdir(parents=True, exist_ok=True)
            self._remove_stale_locks()
            self._git("init", "-q", "--bare", "--template=")
            self._git("remote", "add", "origin", self._url)
        if self._git("cat-file", "-t", sha, check=False).strip() != b"commit":
            self._fetch("--depth", "1", sha)

    def _remove_stale_locks(self) -> None:
        """Drop the lock files of a git process that was killed. No other one works here: ``_lock`` is held."""
        for name in ("shallow.lock", "config.lock"):
            (self._path / name).unlink(missing_ok=True)

    def _ensure_blobs(self, oids: list[str]) -> None:
        if not oids:
            return
        report = self._git("cat-file", "--batch-check", stdin="\n".join(oids) + "\n").decode()
        missing = [line.split()[0] for line in report.splitlines() if line.endswith(" missing")]
        if missing:
            self._fetch(*missing)

    def _blob_ids(self, sha: str, folder: str, names: Iterable[str], *, linked: bool) -> dict[str, str]:
        paths = {posixpath.join(folder, name): name for name in names}
        if linked:
            return self._followed_blob_ids(sha, paths)
        parents = {posixpath.dirname(path) for path in paths} - {folder, ""}
        listing = self._git("ls-tree", "-z", "-t", sha, "--", *paths, *sorted(parents)).decode()
        oids: dict[str, str] = {}
        links = False
        for row in filter(None, listing.split("\0")):
            meta, path = row.split("\t", 1)
            mode, kind, oid = meta.split()
            links = links or mode == _SYMLINK_MODE
            if kind == "blob" and path in paths:
                oids[paths[path]] = oid
        return self._followed_blob_ids(sha, paths) if links else oids

    def _followed_blob_ids(self, sha: str, paths: dict[str, str]) -> dict[str, str]:
        """Blob ids with symlinks inside the repository followed (git fetches the link texts itself)."""
        oids = {}
        for path, name in paths.items():
            found = self._git("cat-file", "--batch-check=%(objecttype) %(objectname)", "--follow-symlinks",
                              stdin=f"{sha}:{path}\n", offline=False).decode().split()
            if len(found) == 2 and found[0] == "blob":
                oids[name] = found[1]
        return oids

    def _fetch(self, *wanted: str) -> None:
        attempt = waits = 0
        while True:
            self._remove_stale_locks()
            try:
                self._git("fetch", "-q", "--no-tags", "--no-write-fetch-head", "--filter=blob:none",
                          "origin", *wanted, offline=False)
                return
            except CensusError as exc:
                slowed_down = bool(_SLOWED_DOWN_RE.search(exc.detail))
                for answer, kind in _PERMANENT_FETCH_ERRORS.items():
                    if not slowed_down and answer.search(exc.detail):
                        raise CensusError(kind, exc.detail) from exc
                asks_for_login = _ASKS_FOR_LOGIN in exc.detail
                if waits < _SLOWED_DOWN_WAITS and (
                        slowed_down or (asks_for_login and not self._public_repo_answers())):
                    waits += 1
                    time.sleep(_SLOWED_DOWN_WAIT_SECONDS)
                    continue
                attempt += 1
                if attempt == _FETCH_ATTEMPTS:
                    unavailable = not slowed_down and (asks_for_login or _REFUSED in exc.detail)
                    raise CensusError("repo_unavailable" if unavailable else "fetch_failed", exc.detail) from exc
                time.sleep(5 * attempt * attempt)

    def _public_repo_answers(self) -> bool:
        return bool(self._git("ls-remote", _PUBLIC_REPO, "HEAD", check=False, offline=False))

    def _git(self, *args: str, stdin: str = "", check: bool = True, offline: bool = True) -> bytes:
        # No user or system git config: no credential helper, URL rewrite or hook takes part.
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
               "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "GIT_DIR": str(self._path), "LC_ALL": "C",
               "GIT_NO_LAZY_FETCH": "1" if offline else "0"}
        command = ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-c", "protocol.allow=never",
                   "-c", "protocol.https.allow=always", "-c", "http.lowSpeedLimit=1000",
                   "-c", "http.lowSpeedTime=60", *args]
        try:
            done = subprocess.run(command, env=env, input=stdin.encode(), capture_output=True, timeout=600,
                                  check=False)
        except subprocess.TimeoutExpired as exc:
            raise CensusError("git_timeout", f"git {args[0]} did not finish in {exc.timeout:.0f}s") from exc
        if check and done.returncode:
            raise CensusError("git_failed", done.stderr.decode("utf-8", "replace").strip())
        return done.stdout


def _named(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {"error": f"top level is {type(data).__name__}, not a mapping"}
    if "name" not in data:
        return {"error": "no name field"}
    name = data["name"]
    str(name).encode()                                       # raises for text that no report could hold
    plain = name if isinstance(name, (str, int, float, bool, type(None))) else str(name)
    return {"name": plain, "name_type": type(name).__name__}


def read_manifest(file: str, content: bytes) -> dict[str, Any]:
    """The raw ``name`` of one manifest and the type it parses as, or the ``error`` that hides it."""
    try:
        text = content.decode("utf-8-sig")
        return _named(json.loads(text) if file.endswith(".json") else yaml.safe_load(text))
    except (ValueError, RecursionError, yaml.YAMLError) as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def read_entry_points(content: bytes) -> list[dict[str, str]]:
    """The declared entry points of every ``hermes_agent.*`` group."""
    groups = tomllib.loads(content.decode("utf-8-sig")).get("project", {}).get("entry-points", {})
    return [{"group": group, "name": name, "target": str(target)}
            for group, points in groups.items() if group.startswith("hermes_agent.")
            for name, target in points.items()]


def read_desktop_part(files: dict[str, bytes]) -> dict[str, Any] | None:
    """The Desktop entry the app would load and the id it exports."""
    present = [name for name in DESKTOP_ENTRIES if name in files]
    if not present:
        return None
    content = files[present[0]]
    found = read_desktop_id(content.decode("utf-8-sig", "replace"))
    return {"entry": present[0], "files": present, "bytes": len(content), "id": found.id,
            "unresolved": found.unresolved.value if found.unresolved else None, "detail": found.detail}


def census_row(item: CatalogFile, repos: dict[str, PinnedRepo]) -> dict[str, Any]:
    entry = item.entry
    row: dict[str, Any] = {"file_stem": item.stem, "name": item.name, "name_type": type(item.name).__name__,
                           "failure": None}
    if entry is None:
        return {**row, "failure": {"kind": "invalid_entry", "detail": "this file or a value in it cannot be used"}}
    folder = posixpath.normpath(entry.subdir).strip("/") if entry.subdir else ""
    folder = "" if folder == "." else folder
    repo_name = entry.repo.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
    row |= {"repo": entry.repo, "sha": entry.sha, "subdir": entry.subdir, "tier": entry.tier,
            "category": entry.category, "source_folder": posixpath.basename(folder) or repo_name}
    repo = repos[entry.repo]
    try:
        files = repo.read(entry.sha, folder, PLUGIN_FILES)
        root_project = repo.read(entry.sha, "", ["pyproject.toml"]) if folder else {}
        desktop = read_desktop_part(files)
        link = desktop and repo.desktop_link(entry.sha, folder, desktop["entry"])
    except CensusError as exc:
        return {**row, "failure": {"kind": exc.kind, "detail": exc.detail[-_STORED_DETAIL:]}}
    except OSError as exc:
        if exc.errno not in _VALUE_TOO_LONG:                 # the cache folder or git does not work for any entry
            raise
        return {**row, "failure": {"kind": "os_error", "detail": f"{type(exc).__name__}: {exc.strerror}"}}
    manifests = {name: read_manifest(name, files[name]) for name in (*MANIFEST_FILES, DASHBOARD_MANIFEST)
                 if name in files}
    errors = [f"{name}: {found['error']}" for name, found in manifests.items() if "error" in found]
    points = []
    for where, projects in (("plugin", files), ("repository root", root_project)):
        if "pyproject.toml" in projects:
            try:
                points += [{**point, "declared_in": where} for point in read_entry_points(projects["pyproject.toml"])]
            except (ValueError, RecursionError, AttributeError) as exc:
                errors.append(f"pyproject.toml ({where}): {exc}")
    if link:
        errors.append(f"the Desktop part is not installed: {link} is a symbolic link")
    return {**row, "manifest_file": next(iter(manifests), None), "manifests": manifests,
            "desktop": None if link else desktop, "entry_points": points, "errors": errors}


def package_name(row: dict[str, Any]) -> Any:
    """The ``name`` of the package manifest (``None`` without one: a dashboard manifest names a tab)."""
    if row.get("manifest_file") not in MANIFEST_FILES:
        return None
    return row["manifests"][row["manifest_file"]].get("name")


def _cell(value: Any) -> str:
    return "" if value is None else str(value).replace("|", "\\|").replace("\n", " ")


def _section(title: str, header: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [f"\n## {title}: {len(rows)}\n"]
    if rows:
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(map(_cell, cells)) + " |" for cells in rows]
    return lines


def _owner(row: dict[str, Any]) -> str:
    return "Nous" if re.match(r"https://github\.com/nousresearch/", row["repo"], re.IGNORECASE) else ""


def _desktop_sections(read: list[dict[str, Any]]) -> list[str]:
    parts = [r for r in read if r["desktop"]]
    literal = [r for r in parts if r["desktop"]["id"] is not None]
    named = [r for r in literal if package_name(r) is not None]
    bare = [r for r in literal if package_name(r) is None]
    lines = ["\n## Desktop part\n", f"- entries with a Desktop part: {len(parts)}",
             f"- Desktop id equal to the manifest name: {sum(r['desktop']['id'] == package_name(r) for r in named)}",
             f"- no package manifest name to compare with: {len(bare)}"]
    lines += _section("Desktop id different from the manifest name",
                      ["catalog name", "manifest name", "Desktop id", "repository", "owner"],
                      [[r["name"], package_name(r), r["desktop"]["id"], r["repo"], _owner(r)]
                       for r in named if r["desktop"]["id"] != package_name(r)])
    lines += _section("Desktop id without a package manifest name", ["catalog name", "Desktop id", "same", "repository"],
                      [[r["name"], r["desktop"]["id"], "yes" if r["name"] == r["desktop"]["id"] else "no", r["repo"]]
                       for r in bare])
    lines += _section("Desktop id unresolved", ["catalog name", "manifest name", "reason", "detail", "repository"],
                      [[r["name"], package_name(r), r["desktop"]["unresolved"], r["desktop"]["detail"], r["repo"]]
                       for r in parts if r["desktop"]["id"] is None])
    return lines


def _name_sections(rows: list[dict[str, Any]], read: list[dict[str, Any]]) -> list[str]:
    names = [(r, package_name(r)) for r in read]
    lines = _section("Catalog name different from the manifest name",
                     ["catalog name", "manifest name", "repository", "owner"],
                     [[r["name"], name, r["repo"], _owner(r)] for r, name in names
                      if name is not None and name != r["name"]])
    lines += _section("File stem different from the catalog name", ["file stem", "catalog name"],
                      [[r["file_stem"], r["name"]] for r in rows if r["file_stem"] != r["name"]])
    spelled = [(r, kind, name) for r in read for kind, name in (
        ("catalog", r["name"]), ("manifest", package_name(r)), ("Desktop id", (r["desktop"] or {}).get("id")))]
    lines += _section("Names outside `^[a-z0-9_-]{1,64}$`", ["catalog name", "which name", "value"],
                      [[r["name"], kind, name] for r, kind, name in spelled
                       if name is not None and not IDENTIFIER_RE.fullmatch(str(name))])
    lines += _section("Names that do not parse as text", ["catalog name", "file", "type", "value"],
                      [[r["name"], file, found["name_type"], found["name"]] for r in read
                       for file, found in r["manifests"].items() if found.get("name_type", "str") != "str"])
    lines += _section("Manifest name different from another manifest in the same package",
                      ["catalog name", "names"],
                      [[r["name"], ", ".join(f"{f}: {m['name']}" for f, m in r["manifests"].items() if "name" in m)]
                       for r in read if len({m["name"] for m in r["manifests"].values() if "name" in m}) > 1])
    shared = collections.defaultdict(list)
    for r, name in names:
        if name is not None:
            shared[name].append(r["name"])
    lines += _section("Manifest names used by more than one entry", ["manifest name", "catalog names"],
                      [[name, ", ".join(users)] for name, users in sorted(shared.items(), key=str) if len(users) > 1])
    lines += _section("Entry-point names different from the manifest name",
                      ["catalog name", "manifest name", "entry point", "group", "declared in"],
                      [[r["name"], name, p["name"], p["group"], p["declared_in"]] for r, name in names
                       for p in r["entry_points"] if name is not None and p["name"] != name])
    return lines


def summary(rows: list[dict[str, Any]]) -> str:
    read = [r for r in rows if r["failure"] is None]
    failed = [r for r in rows if r["failure"]]
    kinds = collections.Counter(r["manifest_file"] or "none" for r in read)
    lines = ["# Names of the catalog plugins\n", f"- catalog entries: {len(rows)}", f"- read: {len(read)}",
             f"- failed: {len(failed)}", "\n| manifest | entries |\n|---|---|"]
    lines += [f"| {kind} | {count} |" for kind, count in kinds.most_common()]
    lines += _desktop_sections(read) + _name_sections(rows, read)
    lines += _section("Read or parse errors inside an entry", ["catalog name", "error"],
                      [[r["name"], error] for r in read for error in r["errors"]])
    lines += _section("Entries that could not be read", ["file stem", "repository", "kind", "detail"],
                      [[r["file_stem"], r.get("repo"), r["failure"]["kind"], r["failure"]["detail"]] for r in failed])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Names of every catalog plugin at its pinned commit")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not shutil.which("git"):
        parser.error("git is not on the PATH")
    items = catalog_files(get_catalog_dir())
    if args.limit:
        items = items[: args.limit]
    src = args.out.resolve() / "src"
    src.mkdir(parents=True, exist_ok=True)
    urls = {item.entry.repo for item in items if item.entry}
    repos = {url: PinnedRepo(url, src / re.sub(r"[^A-Za-z0-9_.-]+", "_", url.removeprefix("https://")))
             for url in urls}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for row in pool.map(lambda item: census_row(item, repos), items):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"{len(rows)}/{len(items)}", file=sys.stderr, flush=True)
    atomic_json_write(args.out / "results.json", rows, indent=1)
    print(summary(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
