"""Skill revocation: the reviewed list of skills Hermes refuses to install, update or load.

``hermes_cli/data/revoked-skills.json`` ships with Hermes and the docs build publishes the same file, so
a new entry reaches installed clients without an update. An entry names a GitHub repository (``repo``) or
the ``hash`` ``tools.skills_guard.content_hash`` gives a skill, never a skill name: names are reused.

The shipped list and the last saved online copy both apply. Reading them never touches the network:
:func:`refresh` runs for installs and update checks, which are online anyway, and
:func:`refresh_in_background` keeps the saved copy current for everything else, along with the agent
catalog's removals for a home that holds a Marketplace agent.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import unquote, urlsplit

from agent.memory_provider import spawn_context_thread
from agent.redaction.url_display import mask_url_credentials
from hermes_cli import plugin_catalog
from home_retirement import per_home
from hermes_constants import (get_default_hermes_root, get_hermes_home, mkdir_under_hermes_home,
                              profile_name_for_home, reset_hermes_home_override, set_hermes_home_override)
from utils import atomic_write_text, file_cache_version

if TYPE_CHECKING:
    from agent.skill_utils import SkillTree
    from hermes_cli.marketplace.ownership import Origin

logger = logging.getLogger(__name__)

SHIPPED_LIST = Path(plugin_catalog.__file__).parent / "data" / "revoked-skills.json"
LIVE_URLS = (
    "https://hermes-assets.nousresearch.com/api/revoked-skills.json",
    "https://hermes-agent.nousresearch.com/docs/api/revoked-skills.json",
)
MARKET_RECEIPT = ".market-ownership.json"  # what a Marketplace agent shipped to the profile holding it
MARKET_ORIGIN = ".market-origin.json"  # the same for an ordinary clone of one, which is not an installed agent
MARKET_PENDING = ".market-update.json"  # what an unfinished update of that agent added, and the user deleted since
REFRESH_SECONDS = 60 * 60
# An install or update check asks for a copy at most this old.
INSTALL_REFRESH_SECONDS = 5 * 60
_DOWNLOAD_SECONDS = 10.0
_FAILURE_SECONDS = 60.0

# First words of every load refusal, so callers can tell it from "not found".
REVOKED_SKILL_PREFIX = "Revoked skill "

_REPO_RE = re.compile(r"[a-z0-9][a-z0-9-]*/[a-z0-9._-]+")
_HASH_RE = re.compile(r"sha256:[0-9a-f]{16}")
# Hosts that serve a GitHub repository's files, and the path segment that must come before owner/repo:
# jsDelivr also serves npm packages, and the API also serves users and gists.
_REPO_HOSTS = {
    "github.com": "", "raw.githubusercontent.com": "", "codeload.github.com": "", "skills.sh": "",
    "api.github.com": "repos", "cdn.jsdelivr.net": "gh",
}
_SKILLS_SH_PREFIXES = ("skills-sh/", "skills.sh/", "skils-sh/", "skils.sh/")
# Identifiers these registries own: their second segment is a category, slug or host, not a repository.
_REGISTRY_PREFIXES = ("official/", "clawhub/", "lobehub/", "browse-sh/", "@")
# Install metadata naming the repository an adapter resolved an identifier to.
_REPO_METADATA = ("source_url", "repo_url", "upstream_repo")

_refresh_lock = threading.Lock()
_fetch_failed_until = 0.0
_recall_lock = threading.Lock()  # one agent catalog download at a time
# (skills tree, home reading it) -> (file versions, its revoked installs)
_installed_memo: dict[tuple[str, Path], tuple[tuple, list[_Install]]] = per_home({})
# (skills tree, home reading it) -> (file versions, its revoked shipped agent skills)
_market_memo: dict[tuple[str, Path], tuple[tuple, list[_Install]]] = per_home({})
# (resolved skill dir, home reading it) -> (tree fingerprint, content_hash digest)
_hash_memo: dict[tuple[str, Path], tuple[tuple, str]] = per_home({})


@dataclass(frozen=True)
class Revocation:
    reason: str
    date: str
    repo: str = ""
    hash: str = ""
    action: str = ""  # what someone who already has the skill must do; an install refusal leaves it out

    def why(self) -> str:
        return f"{self.reason.rstrip('. ') or 'no reason recorded'} (listed {self.date or 'undated'})"


@dataclass(frozen=True)
class _Install:
    """One revoked skill install: its folder as recorded, and with links resolved."""
    folder: str
    resolved: str
    name: str
    entry: Revocation
    source: str = "hub"


class SkillRevoked(Exception):
    """A skill on the revoked list was refused; the message is the user-facing reason."""


def _home(home: Optional[Path]) -> Path:
    return Path(home) if home is not None else get_hermes_home()


# ── The list ─────────────────────────────────────────────────────────────────

def _parse_row(row: Any) -> Optional[Revocation]:
    if not isinstance(row, dict):
        return None
    repo, digest = (str(row.get(key) or "").strip().lower() for key in ("repo", "hash"))
    repo = repo if _REPO_RE.fullmatch(repo) else ""
    digest = digest if _HASH_RE.fullmatch(digest) else ""
    if not (repo or digest):
        return None
    action = row.get("action")
    return Revocation(reason=str(row.get("reason") or ""), date=str(row.get("date") or ""), repo=repo, hash=digest,
                      action=action.strip() if isinstance(action, str) else "")


def _is_intact(row: Any) -> bool:
    """Whether every field *row* supplies to match on is usable; a half-valid row still applies."""
    entry = _parse_row(row)
    return entry is not None and all(bool(row.get(key)) == bool(getattr(entry, key)) for key in ("repo", "hash"))


def _rows(document: Any) -> list[Any]:
    rows = document.get("revoked") if isinstance(document, dict) else None
    return rows if isinstance(rows, list) else []


def _read(path: Path) -> list[Revocation]:
    try:
        rows = _rows(json.loads(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError):
        return []
    return [entry for entry in map(_parse_row, rows) if entry]


def _saved_path(home: Path) -> Path:
    return home / "cache" / "revoked-skills.json"


def revocations(home: Optional[Path] = None) -> list[Revocation]:
    """The shipped list plus the last saved online copy, whatever its age. No network."""
    return _read(SHIPPED_LIST) + _read(_saved_path(_home(home)))


def _check_payload(body: bytes) -> None:
    """Raise ValueError unless *body* holds a usable entry: the published list is never empty."""
    if not any(map(_parse_row, _rows(json.loads(body)))):
        raise ValueError("unexpected revoked skills payload")


def _is_fresh(saved: Path, max_age: float) -> bool:
    try:
        return time.time() - saved.stat().st_mtime < max_age
    except OSError:
        return False


def refresh(home: Optional[Path] = None, *, max_age: float = INSTALL_REFRESH_SECONDS) -> None:
    """Fetch the published list unless the saved copy is younger than *max_age*. A failure keeps the
    saved copy and is remembered for a minute."""
    global _fetch_failed_until
    saved = _saved_path(_home(home))
    budget = _DOWNLOAD_SECONDS
    deadline = time.monotonic() + budget
    waited = not _refresh_lock.acquire(blocking=False)
    if waited and not _refresh_lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
        return
    try:
        if _is_fresh(saved, max_age) or time.monotonic() < _fetch_failed_until:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        timed_out: tuple[type[BaseException], ...] = (TimeoutError,)
        try:
            import httpx  # health: allow PLC0415 -- skill listing imports this module and never fetches

            timed_out = (TimeoutError, httpx.TimeoutException)
            rows = _rows(json.loads(_download(httpx, remaining)))
            entries = [entry for entry in map(_parse_row, rows) if entry]
            if not all(map(_is_intact, rows)):  # a damaged row may be one we already know: keep what we have
                entries = list(dict.fromkeys(entries + _read(saved)))
            mkdir_under_hermes_home(saved.parent)
            atomic_write_text(saved, json.dumps({"revoked": [vars(entry) for entry in entries]}))
            _fetch_failed_until = 0.0
        except Exception as exc:
            logger.debug("Revoked skills list: fetch failed, using the saved copy", exc_info=True)
            if not (waited and isinstance(exc, timed_out)):
                _fetch_failed_until = time.monotonic() + _FAILURE_SECONDS
    finally:
        _refresh_lock.release()


def _download(httpx: Any, timeout: float = _DOWNLOAD_SECONDS) -> bytes:
    """The published list, or ``TimeoutError`` after *timeout* seconds: httpx limits each connect and
    read on its own, and name resolution not at all, so the wait is bounded here."""
    done: list[bytes | Exception] = []

    def run() -> None:
        try:
            done.append(plugin_catalog.download_published_json(
                httpx, LIVE_URLS, _check_payload, timeout))
        except Exception as exc:  # health: allow BLE001 -- the waiting caller re-raises it
            done.append(exc)

    worker = spawn_context_thread(run, name="revoked-skills-download")
    worker.start()
    worker.join(timeout)
    if not done:
        raise TimeoutError(f"revoked skills list download exceeded {timeout:g}s")
    outcome = done[0]
    if isinstance(outcome, Exception):
        raise outcome
    return outcome


def refresh_in_background(home: Optional[Path] = None, skill_md: Optional[Path] = None) -> None:
    """Start a refresh when the saved copy is stale, and return at once. Skips profiles that have no hub
    lock, no installed or shipped skill, and no Marketplace ``catalog_repo``."""
    root = _home(home)
    _refresh_recalls_in_background(root)
    if (_refresh_lock.locked() or time.monotonic() < _fetch_failed_until
            or _is_fresh(_saved_path(root), REFRESH_SECONDS) or not _needs_refresh(root, skill_md)):
        return
    spawn_context_thread(refresh, name="revoked-skills-refresh", args=(root,),
                         kwargs={"max_age": REFRESH_SECONDS}).start()


def _market_record(home: str | Path) -> bool:
    """Whether *home* says which Marketplace agent its skills came from."""
    return any(os.path.isfile(os.path.join(home, name)) for name in (MARKET_RECEIPT, MARKET_ORIGIN))


def _refresh_recalls_in_background(home: Path) -> None:
    """Start an agent catalog download when *home* has Marketplace skills and no current copy: chat reads
    recalls offline, so an agent that is only chatted with would otherwise never learn of a new one."""
    if _recall_lock.locked() or not _market_record(home):
        return
    from hermes_cli import agent_catalog  # health: allow PLC0415 -- only Marketplace profiles check recalls

    if (time.time() < agent_catalog._live_fetch_failed_until
            or _is_fresh(home / "cache" / "agent-catalog.json", agent_catalog.LIVE_CATALOG_TTL_SECONDS)):
        return
    spawn_context_thread(_refresh_recalls, name="agent-recalls-refresh", args=(home,)).start()


def _refresh_recalls(home: Path) -> None:
    from hermes_cli import agent_catalog  # health: allow PLC0415 -- only Marketplace profiles check recalls

    if not _recall_lock.acquire(blocking=False):
        return
    try:
        # health: allow HX016 -- a catalog download binds only the home, not secrets or terminal policy
        token = set_hermes_home_override(str(home))
        try:
            agent_catalog.fetch_live_catalog()
        finally:
            reset_hermes_home_override(token)
    except (OSError, ValueError, RuntimeError):
        logger.debug("Agent recalls: refresh failed, using the saved copy", exc_info=True)
    finally:
        _recall_lock.release()


# ── Matching ─────────────────────────────────────────────────────────────────

def _url_repos(url: str) -> set[str]:
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".").removeprefix("www.")
    except ValueError:
        return set()
    path = [part for part in posixpath.normpath(unquote(parts.path).lower()).split("/") if part]
    if host.endswith(".github.io"):  # a project site, or the account's own <owner>.github.io repository
        return {f"{host.removesuffix('.github.io')}/{name}" for name in (host, *path[:1])}
    if host not in _REPO_HOSTS:
        return set()
    if required := _REPO_HOSTS[host]:
        if path[:1] != [required]:
            return set()
        path = path[1:]
    owner_repo = path[:2]
    if host == "cdn.jsdelivr.net" and len(owner_repo) == 2:
        owner_repo[1] = owner_repo[1].partition("@")[0]
    return {"/".join(owner_repo)}


def source_repos(identifier: str, source: str = "", metadata: Optional[Mapping[str, Any]] = None) -> set[str]:
    """Lower-case ``owner/repo`` of every GitHub repository a hub identifier and its recorded install
    metadata name. Empty for a registry skill (ClawHub, LobeHub) that names none."""
    source = source.strip().lower()
    texts = [str((metadata or {}).get(key) or "").strip().lower() for key in _REPO_METADATA]
    text = identifier.strip().lower().removeprefix("well-known:")
    for prefix in _SKILLS_SH_PREFIXES:
        text = text.removeprefix(prefix)
    if source == "github" or f"{source}/" not in _REGISTRY_PREFIXES and not text.startswith(_REGISTRY_PREFIXES):
        texts.append(text)
    found: set[str] = set()
    for text in texts:
        found |= _url_repos(text) if "://" in text else {"/".join([part for part in text.split("/") if part][:2])}
    return {repo.removesuffix(".git") for repo in found if _REPO_RE.fullmatch(repo.removesuffix(".git"))}


def _match(entries: list[Revocation], repos: set[str], content_hash: str) -> Optional[Revocation]:
    digest = content_hash.strip().lower()
    matches = [e for e in entries if e.repo in repos or digest and e.hash == digest]
    # The shipped and the online list can hold two versions of one entry: the one that warns the user wins.
    return max(matches, key=lambda e: bool(e.action), default=None)


def refuse_install(identifier: str, source: str = "", metadata: Optional[Mapping[str, Any]] = None,
                   content_hash: str = "") -> None:
    """Raise :class:`SkillRevoked` when this source or content is listed. No flag skips it."""
    entry = _match(revocations(), source_repos(identifier, source, metadata), content_hash)
    if entry is not None:
        raise SkillRevoked(f"'{mask_url_credentials(identifier)}' is on the revoked skills list: {entry.why()}. "
                           "--force and --yes do not override this.")


def refuse_resolved(identifier: str, meta: Any = None, bundle: Any = None) -> None:
    """:func:`refuse_install` for an identifier and whatever it resolved to: the repository the metadata
    names, and the source and content of the download."""
    refuse_install(identifier)
    if meta:  # a source's result need not carry every SkillMeta field
        repo = getattr(meta, "repo", None)
        named = {**(getattr(meta, "extra", None) or {}), **({"repo_url": repo} if repo else {})}
        refuse_install(meta.identifier, meta.source, named)
    if bundle:
        from tools.skills_hub_install import bundle_content_hash  # health: allow PLC0415 -- import cycle

        refuse_install(bundle.identifier, bundle.source, bundle.metadata, bundle_content_hash(bundle))


# ── Installed skills ─────────────────────────────────────────────────────────

def _lock_path(skills: Path) -> Path:
    return skills / ".hub" / "lock.json"


def _version(path: Path) -> tuple:
    try:
        return file_cache_version(path)
    except OSError:
        return ()


def _recall_homes(owner: Path, home: Path) -> tuple[Path, ...]:
    """Homes whose offline ``cache/agent-catalog.json`` may record a recall of *owner*."""
    candidates: list[Path] = [owner]
    if home != owner:
        candidates.append(home)
    default_root = get_default_hermes_root()
    if os.path.normcase(os.fspath(owner.parent)) == os.path.normcase(os.fspath(default_root / "profiles")):
        candidates.append(default_root)
    return tuple(dict.fromkeys(candidates))


def _recall_watch_paths(owner: Path, home: Path) -> tuple[Path, ...]:
    from hermes_cli import agent_catalog  # health: allow PLC0415 -- only Marketplace profiles check recalls

    return (
        owner / MARKET_PENDING,
        agent_catalog.get_catalog_dir() / "removed.yaml",
        *(candidate / "cache" / "agent-catalog.json" for candidate in _recall_homes(owner, home)),
    )


def _recall_revocation(owner: Path, home: Path, origin: Origin) -> Optional[Revocation]:
    """Offline recall entry for the Marketplace agent *owner*'s skills came from, else None."""
    from hermes_cli import agent_catalog  # health: allow PLC0415 -- only Marketplace profiles check recalls
    from hermes_cli.marketplace import recall  # health: allow PLC0415 -- only Marketplace profiles check recalls

    for candidate in _recall_homes(owner, home):
        # health: allow HX016 -- a read-only cache lookup binds only the home, not secrets or terminal policy
        token = set_hermes_home_override(str(candidate)) if candidate != get_hermes_home() else None
        try:
            removed = agent_catalog.is_removed(origin.catalog_id, origin.catalog_repo, live=False, home=owner)
        finally:
            if token is not None:
                reset_hermes_home_override(token)
        if removed is not None:
            return Revocation(
                reason=f"agent '{removed.name}' was removed from Agents Marketplace: "
                       f"{recall.recall_reason(removed)}",
                date=removed.date,
            )
    return None


def list_version(home: Optional[Path] = None) -> tuple:
    """Changes when either list or a profile's Marketplace ownership/recall state does."""
    root = _home(home)
    paths: list[Path] = [SHIPPED_LIST, _saved_path(root), root / "profile.yaml", root / MARKET_RECEIPT,
                         root / MARKET_ORIGIN]
    if _market_record(root):
        paths.extend(_recall_watch_paths(root, root))
    return tuple(map(_version, paths))


def published_hash(record: Mapping[str, Any]) -> str:
    """The hash a hub lock record's files were published with. An install under a name the user picked
    (``skills_hub_install.give_bundle_name``) differs from them by that name, so it records both."""
    metadata = record.get("metadata")
    upstream = metadata.get("upstream_hash") if isinstance(metadata, dict) else ""
    return str(upstream or record.get("content_hash") or "")


def match_installed(record: Mapping[str, Any], entries: list[Revocation]) -> Optional[Revocation]:
    """The entry matching a hub lock record by the source or hash it recorded, so local edits do not matter."""
    metadata = record.get("metadata")
    return _match(entries, source_repos(str(record.get("identifier") or ""), str(record.get("source") or ""),
                                        metadata if isinstance(metadata, dict) else None),
                  published_hash(record))


def _install_dir(skills: Path, name: str, record: Mapping[str, Any]) -> Optional[Path]:
    """The directory a lock record installed to, or None when it names none strictly below *skills*. The
    installer and uninstaller hold records to the same path rule."""
    from tools.skills_hub_models import _normalize_lock_install_path  # health: allow PLC0415 -- only a listed record needs it

    try:  # a link back up the tree would cover every skill; an unencodable name cannot be resolved
        recorded = record.get("install_path")  # None: an older record, installed under its name
        folder = skills / _normalize_lock_install_path(name if recorded is None else str(recorded), name)
        return None if skills.resolve().is_relative_to(folder.resolve()) else folder
    except (OSError, ValueError, RuntimeError):
        return None


def _tree_installs(tree: str, home: Path) -> list[_Install]:
    """The revoked installs recorded by ``<tree>/.hub/lock.json``, as *home* judges them: its lists, plus
    the saved list of the profile that owns the tree. Re-read only when the lock or a list changed."""
    skills, owner = Path(tree), Path(tree).parent
    lock = _lock_path(skills)
    lists = (SHIPPED_LIST, _saved_path(home), _saved_path(owner))
    versions = tuple(map(_version, (lock, *lists)))
    cached = _installed_memo.get((tree, home))
    if cached is not None and cached[0] == versions:
        return cached[1]
    try:
        installed = json.loads(lock.read_text(encoding="utf-8-sig")).get("installed")
    except (OSError, ValueError, AttributeError, RecursionError):
        installed = None
    installed = installed if isinstance(installed, dict) else {}
    found: list[_Install] = []
    entries = revocations(home) + (_read(lists[2]) if owner != home else []) if installed else []
    for name, record in installed.items():
        entry = match_installed(record, entries) if isinstance(record, dict) else None
        if entry is not None and (folder := _install_dir(skills, name, record)) is not None:
            found.append(_Install(str(folder), os.path.realpath(folder), name, entry))
    _installed_memo[tree, home] = (versions, found)
    return found


def _profile_meta(home: Path) -> dict[str, Any]:
    """Read *home*'s ``profile.yaml`` mapping (skipping symlinks), else ``{}``."""
    path = home / "profile.yaml"
    if path.is_symlink() or not path.is_file():
        return {}
    from hermes_cli.profiles import _load_yaml_dict  # health: allow PLC0415 -- only read when profile.yaml exists

    return _load_yaml_dict(path) or {}


def market_owner(skill_dir: Path) -> Optional[Path]:
    """The home whose ``skills`` tree holds *skill_dir*, when it has a Marketplace record, else None."""
    return next((tree.parent for tree in skill_dir.resolve().parents
                 if tree.name == "skills" and _market_record(tree.parent)), None)


def _skill_origin(owner: Path) -> Optional[Origin]:
    """Which skills *owner*'s Marketplace agent shipped, never user-created ones. An edited or retired skill
    stays listed; a deleted one does not, so a skill created in its place is the user's."""
    from hermes_cli.marketplace import ownership  # health: allow PLC0415 -- only Marketplace profiles have a record

    try:
        return ownership.skill_origin(owner)
    except (OSError, ownership.LifecycleError):
        return None


def _market_installs(tree: str, home: Path) -> list[_Install]:
    """Shipped skills under ``<owner>/skills`` whose agent was recalled or whose repository is revoked."""
    skills = Path(tree)
    owner = skills.parent
    if skills.name != "skills" or not _market_record(owner):
        return []
    saved_owner = _saved_path(owner)
    versions = tuple(map(_version, (
        owner / "profile.yaml", owner / MARKET_RECEIPT, owner / MARKET_ORIGIN, SHIPPED_LIST, _saved_path(home),
        saved_owner, *_recall_watch_paths(owner, home),
    )))
    cached = _market_memo.get((tree, home))
    if cached is not None and cached[0] == versions:
        return cached[1]
    entry: Optional[Revocation] = None
    if (origin := _skill_origin(owner)) is not None:
        if origin.catalog_repo:
            entries = revocations(home) + (_read(saved_owner) if owner != home else [])
            entry = _match(entries, source_repos(origin.catalog_repo), "")
        entry = entry or _recall_revocation(owner, home, origin)
    found = [
        _Install(str(folder), os.path.realpath(folder), folder.name, entry, source="market")
        for folder in map(owner.joinpath, origin.skills)
    ] if origin is not None and entry is not None else []
    _market_memo[tree, home] = (versions, found)
    return found


def _within(path: str, folder: str) -> bool:
    path, folder = os.path.normcase(path), os.path.normcase(folder)
    return path == folder or path.startswith(folder + os.sep)


class _Installed:
    """Revoked hub installs as one home sees them. The record that counts is in the ``.hub/lock.json``
    that owns a skill's tree, which may be another profile's (``skills.external_dirs``, a linked skill).
    Make one per check: it looks at each folder once, and does not ask the disk what the *walks* that
    listed the skills already read."""

    def __init__(self, home: Optional[Path] = None, walks: Iterable[SkillTree] = ()):
        self.home = _home(home)
        self.walks = tuple(walks)
        self.own = str(self.home / "skills")
        self._real: dict[str, str] = {}
        self._trees: dict[str, tuple[str, ...]] = {}
        self._market_trees: dict[str, tuple[str, ...]] = {}
        self._installs: dict[str, list[_Install]] = {}
        self._ids: dict[str, Optional[tuple[int, int]]] = {}
        self._ancestors: dict[str, frozenset[tuple[int, int]]] = {}

    def identity(self, path: str) -> Optional[tuple[int, int]]:
        """``(st_dev, st_ino)`` for *path*, or None when missing, unreadable, or lacking an inode."""
        if path not in self._ids:
            try:
                st = os.stat(path)
            except (OSError, ValueError):
                self._ids[path] = None
            else:
                self._ids[path] = (st.st_dev, st.st_ino) if st.st_ino else None
        return self._ids[path]

    def ancestors(self, folder: str) -> frozenset[tuple[int, int]]:
        """Filesystem identities of *folder* and its parents, cached so shared parents cost one stat."""
        if (found := self._ancestors.get(folder)) is None:
            parent = os.path.dirname(folder)
            above = self.ancestors(parent) if parent != folder else frozenset()
            ident = self.identity(folder)
            found = self._ancestors[folder] = above | {ident} if ident is not None else above
        return found

    def same(self, first: str, second: str) -> bool:
        """Whether *first* and *second* name the same folder, lexically or by filesystem identity."""
        if os.path.normcase(first) == os.path.normcase(second):
            return True
        real_first, real_second = self.real(first), self.real(second)
        if os.path.normcase(real_first) == os.path.normcase(real_second):
            return True
        ident = self.identity(real_first)
        return ident is not None and ident == self.identity(real_second)

    def in_folder(self, directory: str, folder: str) -> bool:
        """Whether *directory* is *folder* or inside it, falling back to filesystem identity so
        case-insensitive volumes match while distinct folders on case-sensitive disks stay separate."""
        if _within(directory, folder):
            return True
        if (target := self.identity(folder)) is None:
            return False
        return target in self.ancestors(directory)

    def relative_to(self, path: str, folder: str) -> Optional[tuple[str, ...]]:
        """Path components of *path* below *folder*, or None when outside (lexically or by identity)."""
        if _within(path, folder):
            if os.path.normcase(path) == os.path.normcase(folder):
                return ()
            return tuple(Path(os.path.relpath(path, folder)).parts)
        if (target := self.identity(folder)) is None:
            return None
        tail: list[str] = []
        cur = os.path.normpath(path)
        while True:
            if self.identity(cur) == target:
                return tuple(reversed(tail))
            parent, name = os.path.split(cur)
            if parent == cur or not name:
                return None
            tail.append(name)
            cur = parent

    def real(self, path: str) -> str:
        """*path* with links resolved, a parent at a time so shared parents cost one look."""
        if (found := self._real.get(path)) is None:
            parent, name = os.path.split(path)
            found = path
            if name:
                found = os.path.join(self.real(parent), name)
                plain = any(path in walk.plain for walk in self.walks)
                if not plain and (os.path.islink(found) or getattr(os.path, "isjunction", lambda _p: False)(found)):
                    found = os.path.realpath(found)
            self._real[path] = found
        return found

    def trees(self, folder: str) -> tuple[str, ...]:
        """The skill trees with a hub lock at or above *folder*."""
        if (found := self._trees.get(folder)) is None:
            parent = os.path.dirname(folder)
            above = self.trees(parent) if parent != folder else ()
            hubless = any(folder in walk.hubless for walk in self.walks)
            owns = folder and not hubless and os.path.isfile(os.path.join(folder, ".hub", "lock.json"))
            found = self._trees[folder] = (folder, *above) if owns else above
        return found

    def market_trees(self, folder: str) -> tuple[str, ...]:
        """The ``skills`` trees at or above *folder* whose profile holds a Marketplace record."""
        if (found := self._market_trees.get(folder)) is None:
            parent, base = os.path.split(folder)
            above = self.market_trees(parent) if parent != folder else ()
            owns = base == "skills" and _market_record(parent)
            found = self._market_trees[folder] = (folder, *above) if owns else above
        return found

    def installs(self, tree: str) -> list[_Install]:
        if (found := self._installs.get(tree)) is None:
            found = self._installs[tree] = _tree_installs(tree, self.home) + _market_installs(tree, self.home)
        return found

    def describe(self, tree: str, install: _Install) -> str:
        """The notice for *install*; the removal command names the profile that owns *tree*."""
        if install.source != "hub":
            return _notice(install.name, install.entry, f"Remove it by deleting {install.folder}.")
        if self.same(tree, self.own):
            return installed_notice(install.name, install.entry)
        owner = Path(tree)
        profile = profile_name_for_home(owner.parent) if owner.name == "skills" else None
        remove = (f"Remove it with `hermes -p {profile} skills uninstall {install.name}`." if profile
                  else f"Remove it by deleting {install.folder}.")
        return _notice(install.name, install.entry, remove)

    def notice(self, skill_md: Path) -> str:
        """Why the hub install or Marketplace baseline holding *skill_md* is revoked, else ``""``. Looked
        for where the skill's directory was found, where that directory leads and where the file leads."""
        path = os.fspath(skill_md)
        folder, base = os.path.split(path)
        for at in dict.fromkeys((path, os.path.join(self.real(folder), base), self.real(path))):
            at_dir = os.path.dirname(at)
            for tree in dict.fromkeys((self.own, *self.trees(at_dir), *self.market_trees(at_dir))):
                for install in self.installs(tree):
                    if (self.in_folder(at_dir, install.folder)
                            or (install.resolved != install.folder and self.in_folder(at_dir, install.resolved))):
                        return self.describe(tree, install)
        return ""

    def hash_refusal(self, skill_dir: Path, entries: list[Revocation]) -> str:
        """Why the files in *skill_dir* match a listed hash, else ``""``: a hand copy has no lock record."""
        hashed = [entry for entry in entries if entry.hash]
        if not hashed:
            return ""
        try:
            digest = _cached_content_hash(skill_dir, self.real(os.fspath(skill_dir)), self.home)
            entry = _match(hashed, set(), digest)
        except (OSError, ValueError, RuntimeError):
            return ""
        return _notice(skill_dir.name, entry, f"Remove it by deleting {skill_dir}.") if entry else ""


def _skill_roots(home: Path) -> list[Path]:
    """Every folder *home* loads skills from."""
    from agent.skill_utils import get_skill_search_roots  # health: allow PLC0415 -- import cycle

    # health: allow HX016 -- a read-only folder lookup binds only the home, not secrets or terminal policy
    token = set_hermes_home_override(str(home)) if home != get_hermes_home() else None
    try:
        return [root for _tier, root in get_skill_search_roots(home / "skills")]
    except (OSError, ValueError, RuntimeError):
        logger.debug("Revoked skills: could not list the skill folders", exc_info=True)
        return [home / "skills"]
    finally:
        if token is not None:
            reset_hermes_home_override(token)


def _walk(roots: Iterable[Path]) -> tuple[SkillTree, ...]:
    from agent.skills_walk import skill_tree  # health: allow PLC0415 -- import cycle

    return tuple(skill_tree(root) for root in roots)


def _skill_files(walks: Iterable[SkillTree]) -> list[Path]:
    return [Path(path) for walk in walks for path in walk.files if os.path.basename(path) == "SKILL.md"]


def _dir_version(skill_dir: Path) -> Optional[tuple]:
    """Stat-based fingerprint of *skill_dir* so unchanged skills skip re-hashing their contents."""
    parts: list[tuple] = []
    try:
        for parent, dirs, names in os.walk(skill_dir):
            dirs.sort()
            for name in sorted(names):
                full = Path(parent) / name
                parts.append((os.path.relpath(full, skill_dir), file_cache_version(full)))
    except (OSError, ValueError):
        return None
    return tuple(parts)


def _cached_content_hash(skill_dir: Path, real_dir: str, home: Path) -> str:
    from tools.skills_guard import content_hash  # health: allow PLC0415 -- only a hash entry needs the scanner module

    version = _dir_version(skill_dir)
    if version is not None:
        cached = _hash_memo.get((real_dir, home))
        if cached is not None and cached[0] == version:
            return cached[1]
    digest = content_hash(skill_dir)
    if version is not None:
        _hash_memo[real_dir, home] = (version, digest)
    return digest


def _needs_refresh(home: Path, skill_md: Optional[Path]) -> bool:
    """Whether *home* can match a revoked skill by source or hash, so a refresh is worth making."""
    if skill_md is not None and os.path.isfile(skill_md):
        return True
    if os.path.isfile(_lock_path(home / "skills")):
        return True
    repo = _profile_meta(home).get("catalog_repo")
    if isinstance(repo, str) and repo.strip():
        return True
    seen = _Installed(home)
    roots = _skill_roots(home)
    if any(seen.trees(seen.real(str(root))) for root in roots):
        return True
    return bool(_skill_files(_walk(roots)))


def _notice(name: str, entry: Revocation, remove: str) -> str:
    return " ".join(filter(None, (f"{REVOKED_SKILL_PREFIX}'{name}' will not load: {entry.why()}.", entry.action,
                                  "Its files were kept.", remove)))


def installed_notice(name: str, entry: Revocation) -> str:
    """What to tell the user about hub-installed skill *name*: why, what to do, then how to remove it."""
    return _notice(name, entry, f"Remove it with `hermes skills uninstall {name}`.")


def installed_notices(home: Optional[Path] = None) -> dict[Path, str]:
    """``{skill dir: what to tell the user}`` for every revoked install *home* has or can load from a
    shared tree. Walks the skill folders."""
    roots = _skill_roots(_home(home))
    seen = _Installed(home, _walk(roots))
    found = {Path(install.folder): seen.describe(seen.own, install) for install in seen.installs(seen.own)}
    for root in roots:  # a shared subfolder: the lock sits above it
        real_root = seen.real(str(root))
        for tree in seen.trees(real_root):
            if seen.same(tree, seen.own):
                continue
            for install in seen.installs(tree):
                if (rel := seen.relative_to(install.resolved, real_root)) is not None:
                    found.setdefault(root.joinpath(*rel) if rel else root, seen.describe(tree, install))
    for skill_md in _skill_files(seen.walks):
        if notice := seen.notice(skill_md):
            found.setdefault(skill_md.parent, notice)
    return found


def revoked_skills(skill_mds: Iterable[Path], home: Optional[Path] = None,
                   walks: Iterable[SkillTree] = ()) -> dict[str, str]:
    """``{SKILL.md: notice}`` for those of *skill_mds*, listed by *walks*, that belong to a revoked hub install."""
    seen = _Installed(home, walks)
    return {str(path): notice for path in skill_mds if (notice := seen.notice(path))}


def split_revoked(entries: list[dict], home: Optional[Path] = None) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Scanned catalog entries (``name``, ``path`` = SKILL.md) as ``(others, [(revoked, notice)])``, taken
    out before names are resolved so a revoked skill takes none from another."""
    seen = _Installed(home)
    notices = [seen.notice(entry["path"]) for entry in entries]
    lists = revocations(seen.home)
    if any(item.hash for item in lists):
        for index, entry in enumerate(entries):
            if not notices[index]:
                notices[index] = seen.hash_refusal(Path(entry["path"]).parent, lists)
    return ([entry for entry, notice in zip(entries, notices) if not notice],
            [(entry, notice) for entry, notice in zip(entries, notices) if notice])


def load_refusal(skill_md: Path, skill_dir: Optional[Path], home: Optional[Path] = None) -> str:
    """Why this skill must not load, or ``""``. Hub installs match through their lock record. Any skill,
    a hand-copied one included, also matches by the hash of the files on disk."""
    seen = _Installed(home)
    if notice := seen.notice(skill_md):
        return notice
    return seen.hash_refusal(skill_dir, revocations(seen.home)) if skill_dir is not None else ""
