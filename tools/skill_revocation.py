"""Skill revocation: the reviewed list of skills Hermes refuses to install, update or load.

``hermes_cli/data/revoked-skills.json`` ships with Hermes and the docs build publishes the same file, so
a new entry reaches installed clients without an update. An entry names a GitHub repository (``repo``) or
the ``hash`` ``tools.skills_guard.content_hash`` gives a skill, never a skill name: names are reused.

The shipped list and the last saved online copy both apply. Reading them never touches the network:
:func:`refresh` runs for installs and update checks, which are online anyway, and
:func:`refresh_in_background` keeps the saved copy current for everything else.
"""

from __future__ import annotations

import json
import logging
import posixpath
import re
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlsplit

from agent.memory_provider import spawn_context_thread
from hermes_cli import plugin_catalog
from hermes_constants import get_hermes_home, mkdir_under_hermes_home
from utils import atomic_write_text, file_cache_version

logger = logging.getLogger(__name__)

SHIPPED_LIST = Path(plugin_catalog.__file__).parent / "data" / "revoked-skills.json"
LIVE_URLS = (
    "https://hermes-assets.nousresearch.com/api/revoked-skills.json",
    "https://hermes-agent.nousresearch.com/docs/api/revoked-skills.json",
)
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
_installed_memo: dict[Path, tuple[tuple, dict[Path, tuple[str, Revocation]]]] = {}


@dataclass(frozen=True)
class Revocation:
    reason: str
    date: str
    repo: str = ""
    hash: str = ""
    action: str = ""  # what someone who already has the skill must do; an install refusal leaves it out

    def why(self) -> str:
        return f"{self.reason.rstrip('. ') or 'no reason recorded'} (listed {self.date or 'undated'})"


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
    with _refresh_lock:
        if _is_fresh(saved, max_age) or time.monotonic() < _fetch_failed_until:
            return
        try:
            import httpx  # health: allow PLC0415 -- skill listing imports this module and never fetches

            rows = _rows(json.loads(_download(httpx)))
            entries = [entry for entry in map(_parse_row, rows) if entry]
            if not all(map(_is_intact, rows)):  # a damaged row may be one we already know: keep what we have
                entries = list(dict.fromkeys(entries + _read(saved)))
            mkdir_under_hermes_home(saved.parent)
            atomic_write_text(saved, json.dumps({"revoked": [vars(entry) for entry in entries]}))
            _fetch_failed_until = 0.0
        except Exception:
            logger.debug("Revoked skills list: fetch failed, using the saved copy", exc_info=True)
            _fetch_failed_until = time.monotonic() + _FAILURE_SECONDS


def _download(httpx: Any) -> bytes:
    """The published list, or ``TimeoutError`` after ``_DOWNLOAD_SECONDS``: httpx limits each connect and
    read on its own, and name resolution not at all, so the wait is bounded here."""
    done: list[tuple[Optional[bytes], Optional[Exception]]] = []

    def run() -> None:
        try:
            done.append((plugin_catalog.download_published_json(
                httpx, LIVE_URLS, _check_payload, _DOWNLOAD_SECONDS), None))
        except Exception as exc:
            done.append((None, exc))

    worker = spawn_context_thread(run, name="revoked-skills-download")
    worker.start()
    worker.join(_DOWNLOAD_SECONDS)
    if not done:
        raise TimeoutError(f"revoked skills list download exceeded {_DOWNLOAD_SECONDS:g}s")
    body, failure = done[0]
    if failure is not None:
        raise failure
    return body


def refresh_in_background(home: Optional[Path] = None) -> None:
    """Start a refresh when the saved copy is stale, and return at once. A home with no hub lock file
    (``hermes skills`` creates one) has nothing to match by source, so it makes no request."""
    root = _home(home)
    if (_refresh_lock.locked() or time.monotonic() < _fetch_failed_until or not _lock_path(root).is_file()
            or _is_fresh(_saved_path(root), REFRESH_SECONDS)):
        return
    spawn_context_thread(refresh, name="revoked-skills-refresh", args=(root,),
                         kwargs={"max_age": REFRESH_SECONDS}).start()


# ── Matching ─────────────────────────────────────────────────────────────────

def _url_repos(url: str) -> set[str]:
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").rstrip(".").removeprefix("www.")
    except ValueError:
        return set()
    path = [part for part in posixpath.normpath(unquote(parts.path)).split("/") if part]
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
        raise SkillRevoked(f"'{identifier}' is on the revoked skills list: {entry.why()}. "
                           "--force and --yes do not override this.")


def refuse_resolved(identifier: str, meta: Any = None, bundle: Any = None) -> None:
    """:func:`refuse_install` for an identifier and whatever it resolved to: the repository the metadata
    names, and the source and content of the download."""
    refuse_install(identifier)
    if meta:
        named = {**(meta.extra or {}), **({"repo_url": meta.repo} if meta.repo else {})}
        refuse_install(meta.identifier, meta.source, named)
    if bundle:
        from tools.skills_hub_install import bundle_content_hash  # health: allow PLC0415 -- import cycle

        refuse_install(bundle.identifier, bundle.source, bundle.metadata, bundle_content_hash(bundle))


# ── Installed skills ─────────────────────────────────────────────────────────

def _lock_path(home: Path) -> Path:
    return home / "skills" / ".hub" / "lock.json"


def _version(path: Path) -> tuple:
    try:
        return file_cache_version(path)
    except OSError:
        return ()


def match_installed(record: Mapping[str, Any], entries: list[Revocation]) -> Optional[Revocation]:
    """The entry matching a hub lock record by the source or hash it recorded, so local edits do not matter."""
    metadata = record.get("metadata")
    return _match(entries, source_repos(str(record.get("identifier") or ""), str(record.get("source") or ""),
                                        metadata if isinstance(metadata, dict) else None),
                  str(record.get("content_hash") or ""))


def _install_rel(name: str, raw: str) -> str:
    """*raw*, a lock record's install path, as a relative POSIX path ending in *name*, or ``""`` when it
    is not one. The installer and uninstaller hold records to the same rule; a damaged one must not name
    ``skills/`` itself, a category or another skill, on Windows either."""
    rel = posixpath.normpath(raw.replace("\\", "/"))
    # ":" marks a Windows drive. Windows also drops trailing dots and spaces, so ".. " names the parent.
    unsafe = "\0" in rel or ":" in rel or rel.startswith("/") or any(not part.rstrip(". ") for part in rel.split("/"))
    return "" if unsafe or rel.rsplit("/", 1)[-1] != name else rel


def _install_dir(skills: Path, name: str, record: Mapping[str, Any]) -> Optional[Path]:
    """The directory a lock record installed to, or None when it names none strictly below *skills*."""
    rel = _install_rel(name, str(record.get("install_path") or name))
    try:  # a link back up the tree would cover every skill; an unencodable name cannot be resolved
        return skills / rel if rel and not skills.resolve().is_relative_to((skills / rel).resolve()) else None
    except (OSError, ValueError, RuntimeError):
        return None


def installed_revocations(home: Optional[Path] = None) -> dict[Path, tuple[str, Revocation]]:
    """``{install dir: (skill name, entry)}`` for every hub-installed skill on the list. Re-read only when
    the lock file or either list changed."""
    root = _home(home)
    lock = _lock_path(root)
    versions = tuple(map(_version, (lock, SHIPPED_LIST, _saved_path(root))))
    cached = _installed_memo.get(root)
    if cached is not None and cached[0] == versions:
        return cached[1]
    try:
        installed = json.loads(lock.read_text(encoding="utf-8-sig")).get("installed")
    except (OSError, ValueError, AttributeError):
        installed = None
    installed = installed if isinstance(installed, dict) else {}
    found: dict[Path, tuple[str, Revocation]] = {}
    entries = revocations(root) if installed else []
    for name, record in installed.items():
        entry = match_installed(record, entries) if isinstance(record, dict) else None
        if entry is not None and (folder := _install_dir(root / "skills", name, record)) is not None:
            found[folder] = (name, entry)
    _installed_memo[root] = (versions, found)
    return found


def _notice(name: str, entry: Revocation, remove: str) -> str:
    return " ".join(filter(None, (f"{REVOKED_SKILL_PREFIX}'{name}' will not load: {entry.why()}.", entry.action,
                                  "Its files were kept.", remove)))


def installed_notice(name: str, entry: Revocation) -> str:
    """What to tell the user about hub-installed skill *name*: why, what to do, then how to remove it."""
    return _notice(name, entry, f"Remove it with `hermes skills uninstall {name}`.")


def installed_notices(home: Optional[Path] = None) -> dict[Path, str]:
    """``{install dir: what to tell the user}`` for every revoked skill installed under *home*."""
    return {path: installed_notice(name, entry)
            for path, (name, entry) in installed_revocations(home).items()}


def notice_for(skill_path: Path, notices: Mapping[Path, str]) -> str:
    """The notice covering *skill_path* (a revoked install dir or anything in it), else ``""``."""
    return next((text for path, text in notices.items() if skill_path.is_relative_to(path)), "")


def load_refusal(skill_md: Path, skill_dir: Optional[Path], home: Optional[Path] = None) -> str:
    """Why this skill must not load, or ``""``. Hub installs match through their lock record. Any skill,
    a hand-copied one included, also matches by the hash of the files on disk."""
    notices = installed_notices(home)
    resolved = skill_md.resolve()
    if notice := notice_for(resolved, {path.resolve(): text for path, text in notices.items()}):
        return notice
    hashed = [entry for entry in revocations(home) if entry.hash]
    if not hashed or skill_dir is None:
        return ""
    from tools.skills_guard import content_hash  # health: allow PLC0415 -- only a hash entry needs the scanner module

    try:
        entry = _match(hashed, set(), content_hash(skill_dir))
    except OSError:
        return ""
    return _notice(skill_dir.name, entry, f"Remove it by deleting {skill_dir}.") if entry else ""
