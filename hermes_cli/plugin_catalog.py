"""Plugin catalog — curated, Nous-approved Hermes plugins shipped with the repo.

One YAML file per entry under the in-tree ``plugin-catalog/`` directory, pinned to an exact
40-character commit SHA. Presence in the directory IS the human-merged approval gate; SHA bumps are
new, re-reviewed PRs; ``removed.yaml`` is the kill list (installs of a removed name/repo are refused
with the recorded reason). Full policy: ``plugin-catalog/README.md``.

Live refresh: the docs build publishes the same data as ONE JSON document
(``apps/docs/scripts/extract-plugins.py`` → ``/docs/api/plugin-catalog.json``, like the skills index), so
an installed Hermes sees new entries and removals without updating. The doc is built from the same merged
directory on ``main``, so it is trusted only as served over HTTPS by the docs host or its GitHub Pages
origin (redirects elsewhere are refused). A fetch failure reuses the last valid
cached copy regardless of age, then falls back to the in-tree copy when no valid cache exists.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import hermes_yaml as yaml
from datetime import UTC
from hermes_cli._startup_fast import project_root_str
from hermes_cli._subprocess_compat import bounded_git_probe
from hermes_cli.update_downgrade_guard import local_presence

logger = logging.getLogger(__name__)

CATALOG_TIERS = ("official", "verified", "community")
# Tiers whose entries may set ``default: true`` (installed in every home): Nous or the vendor stands behind them.
DEFAULT_TIERS = frozenset({"official", "verified"})
# Browse taxonomy for the catalog page / picker. Entries without one land on the Desktop shelf
# (the common case for community submissions); "general" is for plugins that fit no shelf.
CATALOG_CATEGORIES = ("desktop", "memory", "platform", "web", "tools", "voice", "automation", "models", "general")
# Tried in order. deploy-site.yml mirrors the docs feed to hermes-assets after every Pages deploy.
LIVE_CATALOG_URLS = (
    "https://hermes-assets.nousresearch.com/api/plugin-catalog.json",
    "https://hermes-agent.nousresearch.com/docs/api/plugin-catalog.json",
)
LIVE_CATALOG_TTL_SECONDS = 6 * 60 * 60
# Offline pins expire, but cached removals remain a permanent kill list.
LIVE_CATALOG_MAX_STALE_SECONDS = 24 * 60 * 60
LIVE_CATALOG_FAILURE_TTL_SECONDS = 60.0
_REQUEST_TIMEOUT = 5.0
# Wall-clock budget for one whole live-catalog download (~2 MB gzipped: about 35 KB/s). Past it the
# fetch fails like any other, so a trickling response cannot hold a gateway tick or `plugins update`.
_DOWNLOAD_DEADLINE_SECONDS = 60.0
# The published doc passed 2 MiB on 2026-11-09 (2,109,306 bytes for 1,268 entries, about 1.7 KB each), and a
# client that refuses it silently installs its own in-tree pins and misses newer removals. 16 MiB leaves
# room for roughly 9,000 entries while still bounding a hostile or broken response.
_MAX_LIVE_BYTES = 16 * 1024 * 1024
# The docs host 301s the document to GitHub Pages. A redirect anywhere else (or to plain http) is
# refused: the document names the repo + sha every catalog install clones, so its integrity rests on
# HTTPS to hosts Nous publishes to, and an open redirect must not extend that trust to a third host.
_LIVE_CATALOG_HOSTS = frozenset({
    "hermes-assets.nousresearch.com", "hermes-agent.nousresearch.com", "nousresearch.github.io"})
_MAX_LIVE_REDIRECTS = 5

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,31}$")
# Catalog images may only come from GitHub: the Desktop catalog browser never fans out to
# third-party hosts, and a raw URL pinned to the entry's commit is as immutable as the sha.
IMAGE_HOSTS = ("raw.githubusercontent.com", "github.com")
IMAGE_HOST_SUFFIX = ".githubusercontent.com"


def is_allowed_image_url(url: str) -> bool:
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    return parts.scheme == "https" and bool(host) and (host in IMAGE_HOSTS or host.endswith(IMAGE_HOST_SUFFIX))


def is_https_url(url: str) -> bool:
    """``docs_url`` lands in an ``<a href>`` on the dashboard: any https host, never ``javascript:``/``data:``."""
    from urllib.parse import urlsplit
    try:
        parts = urlsplit(url)
    except ValueError:  # "https://[": a malformed authority drops the link, never the whole catalog
        return False
    return parts.scheme == "https" and bool((parts.hostname or "").strip())
_NAME_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
# One clause of a ``default: ">=X"`` spec: the validator's requires_hermes comparator, so a typo is no default.
_DEFAULT_SPEC_CLAUSE_RE = re.compile(r"^\s*(>=|<=|==|!=|>|<)\s*\d+(\.\d+)*\s*$")


def _default_here(raw: Any) -> bool:
    """``default: true``, or ``default: ">=X"``: a default from Hermes X on, judged like ``requires_hermes`` (an
    unknown version passes). Cores before the spec form read only ``true``, so they skip the entry: that is how a
    plugin replacing a platform those cores still bundle becomes a default only on the release that drops it."""
    if raw is True:
        return True
    if not isinstance(raw, str) or not raw.strip() or not all(
            _DEFAULT_SPEC_CLAUSE_RE.match(clause) for clause in raw.split(",")):
        return False
    from hermes_cli.plugins_manifest import requires_hermes_error
    return requires_hermes_error({"requires_hermes": raw}) is None


@dataclass
class RemovedEntry:
    name: str
    repo: str = ""
    reason: str = ""
    date: str = ""


@dataclass
class CatalogCapabilities:
    provides_tools: list[str] = field(default_factory=list)
    provides_hooks: list[str] = field(default_factory=list)
    provides_middleware: list[str] = field(default_factory=list)
    requires_env: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ReviewedScanFinding:
    """One install-scanner finding a catalog maintainer read at the entry's pin and judged harmless.

    Keyed by the scanner's ``pattern_id``, the finding's ``file`` (relative to the plugin dir, as the
    scanner reports it) and the 1-based ``lines`` the maintainer read: the file's bytes are bound to
    the pin, so those lines are too, and an occurrence at any other line (a broadened pattern, a new
    match) is not the one reviewed. ``reason`` is shown wherever the finding is reported. It binds to
    the entry's ``sha`` only: an install at any other commit, or from a URL, never sees it."""
    pattern_id: str
    file: str
    lines: tuple[int, ...]
    reason: str


@dataclass
class PluginCatalogEntry:
    name: str                 # catalog key, [a-z0-9_-]{1,64}
    repo: str                 # https:// git URL
    sha: str                  # 40-hex pinned commit — mandatory
    description: str
    maintainer: str
    tier: str = "community"
    category: str = "desktop"
    requires_hermes: str = ""
    subdir: str = ""
    docs_url: str = ""
    version: str = ""            # human label for the pinned sha ("1.4.0"); cosmetic, never parsed
    image: str = ""              # https image URL on a GitHub host; shown on catalog cards
    screenshots: list[str] = field(default_factory=list)  # GitHub-hosted https URLs; gallery on /marketplace/<name>
    readme: bool = False         # the Marketplace renders the README from the pinned commit on the entry's page
    platforms: list[str] = field(default_factory=list)  # empty = all OSes
    title: str = ""              # human name ("NVIDIA App"); empty = derived from ``name``
    onboarding: bool = False     # curated: offered on the desktop onboarding card
    default: bool = False        # installed and enabled once in every home (official/verified only); a
    #                              ``default: ">=X"`` spec is resolved against the running Hermes here
    capabilities: CatalogCapabilities = field(default_factory=CatalogCapabilities)
    known_issues: list[str] = field(default_factory=list)  # #124058: informational; drivers come from plugin-catalog/*.yaml
    # Maintainer-set: scanner findings reviewed at ``sha`` that stop counting toward the scan verdict there.
    reviewed_scan_findings: tuple[ReviewedScanFinding, ...] = ()
    # Lookup-time, not catalog data: True when the live catalog could not be read and this entry is the
    # copy shipped with the checkout (see ``plugins_cmd_catalog.stale_catalog_pin``).
    shipped_fallback: bool = field(default=False, compare=False)

    @property
    def install_identifier(self) -> str:
        """``_install_plugin_core`` identifier (``repo#subdir`` for monorepo entries)."""
        return f"{self.repo}#{self.subdir}" if self.subdir else self.repo

    def to_dict(self) -> dict[str, Any]:
        caps = self.capabilities
        return {
            "name": self.name, "repo": self.repo, "sha": self.sha, "description": self.description,
            "maintainer": self.maintainer, "tier": self.tier, "category": self.category,
            "requires_hermes": self.requires_hermes,
            "subdir": self.subdir, "docs_url": self.docs_url, "version": self.version, "image": self.image,
            "screenshots": list(self.screenshots), "readme": self.readme,
            "platforms": list(self.platforms), "title": self.title, "onboarding": self.onboarding,
            "default": self.default,
            "capabilities": {
                "provides_tools": list(caps.provides_tools), "provides_hooks": list(caps.provides_hooks),
                "provides_middleware": list(caps.provides_middleware), "requires_env": list(caps.requires_env),
            },
            "known_issues": list(self.known_issues),
        }


def get_catalog_dir() -> Path:
    """The ``plugin-catalog/`` directory shipped with this checkout."""
    return Path(project_root_str()) / "plugin-catalog"


# ── Parsing ──────────────────────────────────────────────────────────────────

def _str_list(raw: Any) -> list[str]:
    return [str(x) for x in raw if isinstance(x, (str, int, float))] if isinstance(raw, list) else []


# A path the scanner reports (``a/b/c``), never a pattern: no wildcard, no ``.``/``..`` segment.
_REVIEWED_FILE_RE = re.compile(r"^[A-Za-z0-9._@+-]+(?:/[A-Za-z0-9._@+-]+)*$")
_PATTERN_ID_RE = re.compile(r"^[a-z0-9_]{1,64}$")


def _reviewed_scan_finding(raw: Any) -> Optional[ReviewedScanFinding]:
    """One well-formed ``reviewed_scan_findings`` item, or ``None``."""
    if not isinstance(raw, dict) or set(raw) != {"pattern_id", "file", "lines", "reason"}:
        return None
    pattern_id, file, lines, reason = raw["pattern_id"], raw["file"], raw["lines"], raw["reason"]
    if not (isinstance(pattern_id, str) and _PATTERN_ID_RE.match(pattern_id)
            and isinstance(file, str) and _REVIEWED_FILE_RE.match(file)
            and not any(seg in (".", "..") for seg in file.split("/"))
            and _reviewed_lines(lines)
            and isinstance(reason, str) and reason.strip()):
        return None
    return ReviewedScanFinding(pattern_id, file, tuple(lines), reason.strip())


def _reviewed_lines(lines: Any) -> bool:
    """A non-empty list of distinct 1-based line numbers (``bool`` is not a line number)."""
    return (isinstance(lines, list) and bool(lines)
            and all(type(n) is int and n > 0 for n in lines) and len(set(lines)) == len(lines))


def _reviewed_scan_findings(raw: Any, label: str) -> tuple[ReviewedScanFinding, ...]:
    """The entry's reviewed findings. A malformed item is dropped: an item only ever lets more in, so
    dropping it fails closed."""
    items = raw if isinstance(raw, list) else []
    parsed = tuple(r for r in map(_reviewed_scan_finding, items) if r is not None)
    if len(parsed) != len(items) or (raw is not None and not isinstance(raw, list)):
        logger.warning("Plugin catalog: %s: ignoring malformed reviewed_scan_findings item(s)", label)
    return parsed


def entry_from_mapping(data: Any, label: str) -> Optional[PluginCatalogEntry]:
    """Validate one entry mapping (YAML file or live-JSON element); ``None`` + warning on any failure."""
    if not isinstance(data, dict):
        logger.warning("Plugin catalog: %s: entry must be a mapping", label)
        return None
    name = str(data.get("name") or "")
    repo = str(data.get("repo") or "")
    sha = str(data.get("sha") or "").strip().lower()
    tier = str(data.get("tier") or "community")
    category = str(data.get("category") or "desktop")
    problem = (
        f"invalid name {name!r} (must match [a-z0-9_-]{{1,64}})" if not _NAME_RE.match(name)
        else f"repo must be an https:// URL (got {repo!r})" if not repo.startswith("https://")
        else f"sha must be a full 40-character hex commit SHA (got {data.get('sha')!r})" if not _SHA_RE.match(sha)
        else f"tier must be one of {'/'.join(CATALOG_TIERS)} (got {tier!r})" if tier not in CATALOG_TIERS
        else f"category must be one of {'/'.join(CATALOG_CATEGORIES)} (got {category!r})"
        if category not in CATALOG_CATEGORIES
        else None)
    if problem:
        logger.warning("Plugin catalog: %s: %s", label, problem)
        return None
    caps_raw = data.get("capabilities")
    caps: dict[str, Any] = caps_raw if isinstance(caps_raw, dict) else {}
    version = str(data.get("version") or "").strip()
    if version and not _VERSION_RE.match(version):
        logger.warning("Plugin catalog: %s: ignoring version %r (max 32 chars of [A-Za-z0-9._+-])", label, version)
        version = ""
    image = str(data.get("image") or "").strip()
    if image and not is_allowed_image_url(image):
        logger.warning("Plugin catalog: %s: ignoring image %r (must be https on a GitHub host)", label, image)
        image = ""
    docs_url = str(data.get("docs_url") or "").strip()
    if docs_url and not is_https_url(docs_url):
        logger.warning("Plugin catalog: %s: ignoring docs_url %r (must be an https URL)", label, docs_url)
        docs_url = ""
    default = _default_here(data.get("default"))
    if default and tier not in DEFAULT_TIERS:
        logger.warning("Plugin catalog: %s: ignoring default: true (tier %s; only %s entries ship by default)",
                       label, tier, "/".join(sorted(DEFAULT_TIERS)))
        default = False
    screenshots = [s for s in _str_list(data.get("screenshots")) if is_allowed_image_url(s)]
    if len(screenshots) != len(_str_list(data.get("screenshots"))):
        logger.warning("Plugin catalog: %s: ignoring screenshots off GitHub hosts", label)
    return PluginCatalogEntry(
        name=name, repo=repo, sha=sha,
        description=str(data.get("description") or "").strip(),
        maintainer=str(data.get("maintainer") or "").strip(), tier=tier, category=category,
        requires_hermes=str(data.get("requires_hermes") or "").strip(),
        subdir=str(data.get("subdir") or "").strip(), docs_url=docs_url,
        version=version, image=image, screenshots=screenshots, readme=data.get("readme") is not False,
        platforms=_str_list(data.get("platforms")),
        title=str(data.get("title") or "").strip(), onboarding=data.get("onboarding") is True, default=default,
        known_issues=_str_list(data.get("known_issues")),
        reviewed_scan_findings=_reviewed_scan_findings(data.get("reviewed_scan_findings"), label),
        capabilities=CatalogCapabilities(
            provides_tools=_str_list(caps.get("provides_tools")), provides_hooks=_str_list(caps.get("provides_hooks")),
            provides_middleware=_str_list(caps.get("provides_middleware")),
            requires_env=_str_list(caps.get("requires_env"))),
    )


_YAML_CACHE: dict[Path, tuple[tuple, Any]] = {}
_YAML_CACHE_MAX = 8192
# Gateway start reads the whole catalog on several threads at once (the launch recovery beside the start,
# the platform reconcile, each served profile's recovery). Without the lock each one missed the cache for
# every file the others were still parsing, so a boot parsed the ~2,700 files once per thread.
_YAML_CACHE_LOCK = threading.Lock()

# Lightweight name/sha header index so single-entry misses and live-catalog merges do not YAML-parse
# all ~3,200 unchanged in-tree manifests.
_SCALAR_RE = re.compile(r"[ \t]*([^\r\n#]+?)(?:[ \t]+#.*)?\r?$", re.MULTILINE)
_HEADER_CACHE: dict[Path, tuple[tuple[int, int, int], Optional[tuple[str, str]]]] = {}
_INDEX_CACHE: dict[
    Path,
    tuple[tuple[tuple[str, int, int, int], ...], dict[str, tuple[tuple[Path, str], ...]], tuple[Path, ...]],
] = {}
_INDEX_CACHE_LOCK = threading.Lock()


def _unquote_scalar(raw: str) -> Optional[str]:
    val = raw.strip()
    if not val or val[0] in ("&", "*", "!", "|", ">", "[", "{"):
        return None
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
        inner = val[1:-1]
        if "\\" in inner and val[0] == '"':
            return None
        return inner.strip()
    return val


def _top_level_scalar(text: str, key: str) -> Optional[str]:
    """The value on the one line of *text* that starts with ``key:``. A plain search finds the line: a regex tried
    at every line of every manifest was most of a scan."""
    lead = f"\n{key}:"
    if text.count(lead) != 1:
        return None
    match = _SCALAR_RE.match(text, text.index(lead) + len(lead))
    return _unquote_scalar(match[1]) if match else None


def _read_manifest_header(path: Path) -> Optional[tuple[str, str]]:
    """Fast extraction of top-level ``(name, sha)`` without a full YAML parse; ``None`` means fall back."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeError):
        return None
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        name = str(data.get("name") or "")
        sha = str(data.get("sha") or "").strip().lower()
        return (name, sha) if _NAME_RE.fullmatch(name) and _SHA_RE.fullmatch(sha) else None
    if "\n---" in text or "\n<<:" in text:
        return None
    name, sha = _top_level_scalar("\n" + text, "name"), _top_level_scalar("\n" + text, "sha")
    if name is None or sha is None:
        return None
    sha_lower = sha.lower()
    if not (_NAME_RE.fullmatch(name) and _SHA_RE.fullmatch(sha_lower)):
        return None
    return (name, sha_lower)


def _catalog_name_index(
    root: Path,
) -> tuple[dict[str, tuple[tuple[Path, str], ...]], tuple[Path, ...]]:
    """Return ``(by_name, unindexed_paths)`` for *root*, memoized by directory stat signature."""
    if not root.is_dir():
        return {}, ()
    entries: list[tuple[str, Path, tuple[int, int, int]]] = []
    try:
        with os.scandir(root) as it:
            for de in it:
                if not de.name.endswith(".yaml") or de.name == "removed.yaml":
                    continue
                try:
                    st = de.stat()
                except OSError:
                    continue
                entries.append((de.name, Path(de.path), (st.st_mtime_ns, st.st_size, st.st_ino)))
    except OSError:
        return {}, ()
    entries.sort(key=lambda item: item[0])
    dir_sig = tuple((name, sig[0], sig[1], sig[2]) for name, _, sig in entries)
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(root)
        if cached is not None and cached[0] == dir_sig:
            return cached[1], cached[2]
        by_name_lists: dict[str, list[tuple[Path, str]]] = {}
        unindexed: list[Path] = []
        if len(_HEADER_CACHE) >= _YAML_CACHE_MAX:
            _HEADER_CACHE.clear()
        for _, path, sig in entries:
            hcached = _HEADER_CACHE.get(path)
            if hcached is not None and hcached[0] == sig:
                header = hcached[1]
            else:
                header = _read_manifest_header(path)
                _HEADER_CACHE[path] = (sig, header)
            if header is None:
                unindexed.append(path)
            else:
                by_name_lists.setdefault(header[0], []).append((path, header[1]))
        by_name = {k: tuple(v) for k, v in by_name_lists.items()}
        unindexed_tuple = tuple(unindexed)
        if len(_INDEX_CACHE) >= 32:
            _INDEX_CACHE.clear()
        _INDEX_CACHE[root] = (dir_sig, by_name, unindexed_tuple)
        return by_name, unindexed_tuple


def _is_default_load_catalog() -> bool:
    """False when tests monkeypatch ``load_catalog`` to inject synthetic in-tree entries."""
    return (
        getattr(load_catalog, "__module__", None) == __name__
        and getattr(load_catalog, "__qualname__", None) == "load_catalog"
    )


def _load_entry(path: Path) -> Optional[PluginCatalogEntry]:
    data = _read_yaml(path)
    return entry_from_mapping(data, str(path)) if data is not None else None


def _read_yaml(path: Path) -> Any:
    """Parsed *path* (``{}`` when empty, ``None`` + warning when unreadable). An unchanged file (same
    ``utils.file_cache_version``) is parsed once per process, however many threads read it at once: every
    install of a default-plugins pass reads the whole in-tree catalog, thousands of files, again; only the builders below
    see the shared mapping. They construct fresh lists and records for callers."""
    from utils import file_cache_version
    with _YAML_CACHE_LOCK:
        try:
            signature = file_cache_version(path)
            cached = _YAML_CACHE.get(path)
            if cached is not None and cached[0] == signature:
                data = cached[1]
            else:
                data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
                if len(_YAML_CACHE) >= _YAML_CACHE_MAX:
                    _YAML_CACHE.clear()
                _YAML_CACHE[path] = (signature, data)
        except Exception as exc:
            logger.warning("Plugin catalog: failed to read %s: %s", path, exc)
            return None
    return data


def _removed_from_list(raw_list: Any) -> list[RemovedEntry]:
    if not isinstance(raw_list, list):
        return []
    return [
        RemovedEntry(name=str(r["name"]), repo=str(r.get("repo") or ""), reason=str(r.get("reason") or ""),
                     date=str(r.get("date") or ""))
        for r in raw_list if isinstance(r, dict) and r.get("name")]


# ── In-tree catalog ──────────────────────────────────────────────────────────

def load_catalog(catalog_dir: Optional[Path] = None) -> list[PluginCatalogEntry]:
    """Every valid ``*.yaml`` entry in the catalog dir (``removed.yaml`` excluded), sorted by file name.
    Malformed entries are skipped with a warning — never raises. The shipped catalog's parses are kept for
    the next process too (:mod:`hermes_cli.plugin_catalog_store`): every gateway start waits on this read."""
    from hermes_cli import plugin_catalog_store
    root = catalog_dir or get_catalog_dir()
    if not root.is_dir():
        return []
    paths = [path for path in sorted(root.glob("*.yaml")) if path.name != "removed.yaml"]
    if catalog_dir is None:
        with _YAML_CACHE_LOCK:
            plugin_catalog_store.adopt(root, _YAML_CACHE)
    parsed = [(path, _read_yaml(path)) for path in paths]
    entries = [entry for path, data in parsed
               if data is not None and (entry := entry_from_mapping(data, str(path))) is not None]
    if catalog_dir is None:
        with _YAML_CACHE_LOCK:
            held = [(path, _YAML_CACHE[path]) for path in paths if path in _YAML_CACHE]
        plugin_catalog_store.save(root, held)
    return entries


def load_removed_list(catalog_dir: Optional[Path] = None) -> list[RemovedEntry]:
    """``removed.yaml``'s ``removed:`` list; missing/malformed → empty."""
    path = (catalog_dir or get_catalog_dir()) / "removed.yaml"
    data = _read_yaml(path) if path.is_file() else None
    return _removed_from_list(data.get("removed")) if isinstance(data, dict) else []


def get_catalog_entry(name: str, catalog_dir: Optional[Path] = None) -> Optional[PluginCatalogEntry]:
    if not _NAME_RE.fullmatch(name):
        return None
    root = catalog_dir or get_catalog_dir()
    path = root / f"{name}.yaml"
    if path.name != "removed.yaml" and path.is_file():
        entry = _load_entry(path)
        if entry is not None and entry.name == name:
            return entry
    if not _is_default_load_catalog():
        return next((e for e in load_catalog(root) if e.name == name), None)
    # Local catalogs can give a manifest a filename other than its declared name.
    by_name, unindexed = _catalog_name_index(root)
    for candidate_path, _ in by_name.get(name, ()):
        entry = _load_entry(candidate_path)
        if entry is not None and entry.name == name:
            return entry
    for candidate_path in unindexed:
        entry = _load_entry(candidate_path)
        if entry is not None and entry.name == name:
            return entry
    return None


def filter_entries(entries: list[PluginCatalogEntry], query: str) -> list[PluginCatalogEntry]:
    """Case-insensitive substring match over name, description and declared tools; empty query = all."""
    q = (query or "").strip().lower()
    if not q:
        return entries
    return [e for e in entries
            if any(q in h.lower() for h in (e.name, e.description, *e.capabilities.provides_tools))]


def search_catalog(query: str) -> list[PluginCatalogEntry]:
    return filter_entries(load_catalog(), query)


# ── Removed / blocklist ──────────────────────────────────────────────────────

_SCP_URL_RE = re.compile(r"^(?:[^@/\s]+@)?([^:/\s]+):(?!//)(.+)$")  # git@host:owner/repo


def _normalize_repo(url: str) -> str:
    """Canonical ``host/path`` for a repo URL: scheme, user, ``www.``, ``.git`` and trailing slashes are
    spelling, not identity — the kill list must match ``git@github.com:Evil/Bad.git`` when it names
    ``https://github.com/evil/bad``."""
    from urllib.parse import urlsplit
    text = url.strip()
    scp = _SCP_URL_RE.match(text)
    if scp:
        host, path = scp.group(1), scp.group(2)
    else:
        try:
            parts = urlsplit(text) if "://" in text else None
        except ValueError:  # a malformed URL (``https://[bad``) is compared as plain text
            parts = None
        host, path = (parts.hostname or "", parts.path) if parts else ("", text)
    host = host.lower().removeprefix("www.")
    path = path.strip("/").removesuffix(".git").rstrip("/").lower()
    return f"{host}/{path}" if host else path


def find_removed(name_or_repo: str, catalog_dir: Optional[Path] = None) -> Optional[RemovedEntry]:
    """Match a catalog name or repo URL (``.git``/trailing-slash insensitive) against the kill list.

    The in-tree list and the live-fetched list are UNIONED: a removal published after this checkout
    shipped must still block, and a stale live cache must not un-block an in-tree removal.
    """
    if not name_or_repo:
        return None
    entries = load_removed_list(catalog_dir)
    if catalog_dir is None:
        entries = entries + live_removed_list()
    return match_removed(name_or_repo, entries)


def resolved_removed_entries() -> list[RemovedEntry]:
    """The full kill list (in-tree UNION live) in one resolution. Callers that match many candidates
    — e.g. a plugins-hub rebuild annotating every installed plugin — resolve the list once instead
    of paying a live-catalog fetch per candidate."""
    return load_removed_list() + live_removed_list()


def cached_removed_entries() -> list[RemovedEntry]:
    """In-tree list UNION the last fetched live copy, with NO network round-trip — for the load-time and
    ``enable`` checks that run in every process and must never block on a dead catalog host."""
    return load_removed_list() + _cached_live_removals(_live_cache_path())


_LIVE_REMOVALS: dict[Path, tuple[tuple, list[RemovedEntry]]] = {}


def _cached_live_removals(cache: Path) -> list[RemovedEntry]:
    """The removals of the cached live copy, parsed once per version of the file: a profile's plugin load asks
    once per installed plugin, and the document holds every catalog entry (megabytes) for a short list."""
    from utils import file_cache_version
    try:
        version = file_cache_version(cache)
    except OSError:
        return []
    held = _LIVE_REMOVALS.get(cache)
    if held is None or held[0] != version:
        data = _stale_live_cache(cache)
        if data is None:  # unreadable now: never remembered, or a recalled plugin would load until the file changes
            return []
        held = _LIVE_REMOVALS[cache] = (version, _removed_from_list(data.get("removed")))
    return list(held[1])


def match_removed(
    candidate: str, entries: list[RemovedEntry]
) -> Optional[RemovedEntry]:
    """One candidate against a pre-resolved kill list: exact name or normalized repo URL match."""
    if not candidate:
        return None
    text = candidate.strip()
    text_repo = _normalize_repo(text)
    for entry in entries:
        if text == entry.name or (
            entry.repo and text_repo == _normalize_repo(entry.repo)
        ):
            return entry
    return None


# ── Live catalog ─────────────────────────────────────────────────────────────

def _live_cache_path() -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "cache" / "plugin-catalog.json"


def invalidate_live_cache_for_home(home: Path) -> None:
    """Best-effort removal of the cached live catalog under *home* (any profile's home).

    ``hermes update`` drops it for every profile after the checkout changes: a snapshot fetched
    before the bump would otherwise out-vote the newer in-tree catalog (pins the update just
    changed, entries it just added) for the rest of :data:`LIVE_CATALOG_TTL_SECONDS` (#119340).
    The next :func:`fetch_live_catalog` re-fetches the published doc, or falls back to the
    in-tree catalog while the network is down — both newer than what was deleted. Safe when the
    cache is absent (first run, other profiles that never opened the plugins hub).
    """
    try:
        (Path(home) / "cache" / "plugin-catalog.json").unlink(missing_ok=True)
    except Exception as exc:
        logger.debug("Plugin catalog: could not drop the live cache under %s: %s", home, exc)


# Wall-clock deadline of the last failed live fetch. Without it a dead catalog host costs one
# full request timeout PER CALL (the plugins hub and ``plugins list`` used to ask once per
# installed plugin), so the dashboard event loop stalled for minutes.
_live_fetch_failed_until = 0.0


def live_fetch_recently_failed() -> bool:
    """True when the most recent live catalog HTTP fetch failed within the failure-TTL window."""
    return time.time() < _live_fetch_failed_until


def _stale_live_cache(cache: Path) -> Optional[dict[str, Any]]:
    """A previously fetched copy still beats the in-tree one when the network is down — for
    :data:`LIVE_CATALOG_MAX_STALE_SECONDS`. Past that its pins may trail the checkout's own catalog
    (a 90-day-old cache outranked a freshly updated in-tree pin), so the entries are dropped and the
    caller falls back to in-tree; the removals are kept. A file holding any JSON value other than an
    object (only an object is ever written) counts as no cached copy."""
    try:
        if not cache.is_file():
            return None
        data = json.loads(cache.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            return None
        if time.time() - cache.stat().st_mtime > LIVE_CATALOG_MAX_STALE_SECONDS:
            data = {**data, "entries": []}
        return data
    except Exception:
        return None


def _download_live_catalog(httpx: Any) -> bytes:
    return download_published_json(httpx, LIVE_CATALOG_URLS, _check_live_payload, _DOWNLOAD_DEADLINE_SECONDS)


def download_published_json(httpx: Any, urls: tuple[str, ...], check: Callable[[bytes], None],
                            budget_seconds: float) -> bytes:
    """Body of the first of *urls* that answers with a document *check* accepts, following redirects only
    onto :data:`_LIVE_CATALOG_HOSTS` over HTTPS and refusing a decoded body past :data:`_MAX_LIVE_BYTES`
    (see :func:`_read_capped`). The whole download, every URL and redirect included, has
    *budget_seconds*: httpx's timeout bounds each read, so a body trickling in under
    it would otherwise hold the caller for minutes."""
    deadline = time.monotonic() + budget_seconds
    failure: Exception = ValueError("live catalog: no URL configured")
    for url in urls:
        try:
            body = _download_from(httpx, url, deadline, budget_seconds)
            # A mirror answering 200 with a broken document must not stop the next URL being tried.
            check(body)
            return body
        except (httpx.HTTPError, OSError, ValueError, zlib.error) as exc:
            logger.debug("Plugin catalog: %s failed: %s", url, exc)
            failure = exc
    raise failure


def _check_live_payload(body: bytes) -> None:
    """Raise ValueError unless *body* is a catalog document: a JSON object with an ``entries`` list."""
    data = json.loads(body)
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("unexpected live catalog payload")


def _download_from(httpx: Any, url: str, deadline: float, budget_seconds: float) -> bytes:
    for _hop in range(_MAX_LIVE_REDIRECTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:  # no further URL or redirect once the time is used up
            raise TimeoutError(f"live catalog download exceeded {budget_seconds:g}s")
        timeout = min(_REQUEST_TIMEOUT, remaining)
        with httpx.stream("GET", url, headers={"Accept-Encoding": "gzip"}, timeout=timeout,
                          follow_redirects=False) as resp:
            if resp.next_request is not None:
                target = resp.next_request.url
                if target.scheme != "https" or target.host not in _LIVE_CATALOG_HOSTS:
                    raise ValueError(f"live catalog redirected off the catalog hosts: {target}")
                url = str(target)
                continue
            resp.raise_for_status()
            return _read_capped(resp, deadline, budget_seconds)
    raise ValueError("live catalog: too many redirects")


def _read_capped(resp: Any, deadline: float, budget_seconds: float = _DOWNLOAD_DEADLINE_SECONDS) -> bytes:
    """Read the body while holding at most :data:`_MAX_LIVE_BYTES` (+1) decoded bytes in memory, and
    give up once ``time.monotonic()`` passes *deadline*.

    httpx's own decoder (``iter_bytes``) inflates each wire chunk whole and chains stacked
    encodings, so a 64 KB gzip chunk could expand to 64 MiB before any size check. The raw bytes are
    inflated here with a ``max_length`` bound instead; only ``identity`` and one ``gzip`` layer (all
    we ask for) are accepted."""
    encoding = resp.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("identity", "gzip"):
        raise ValueError(f"live catalog: unsupported content-encoding {encoding!r}")
    inflate = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
    body = bytearray()
    raw_len = 0
    late = f"live catalog download exceeded {budget_seconds:g}s"
    if time.monotonic() > deadline:
        raise TimeoutError(late)
    for chunk in resp.iter_raw():
        raw_len += len(chunk)
        if inflate is None:
            body += chunk
        while inflate is not None and chunk and not inflate.eof and len(body) <= _MAX_LIVE_BYTES:
            body += inflate.decompress(chunk, _MAX_LIVE_BYTES + 1 - len(body))
            chunk = inflate.unconsumed_tail
        if len(body) > _MAX_LIVE_BYTES or raw_len > _MAX_LIVE_BYTES:
            raise ValueError("live catalog payload too large")
        if time.monotonic() > deadline:
            raise TimeoutError(late)
    if time.monotonic() > deadline:  # the end of the body arrived late
        raise TimeoutError(late)
    if inflate is not None and not inflate.eof:
        raise ValueError("live catalog: truncated gzip body")
    return bytes(body)


def _fetch_document() -> dict[str, Any]:
    import httpx
    data = json.loads(_download_live_catalog(httpx))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError("unexpected live catalog payload")
    return data


class SharedCatalogDownload:
    """At most one request, made by whoever needs it first. Everyone else waits for it and gets the same
    document, or the same failure."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._outcome: Optional[tuple[Optional[dict[str, Any]], float, str]] = None

    def document(self) -> tuple[dict[str, Any], float]:
        """``(document, when it was asked for)``; raises when the request failed."""
        with self._lock:
            if self._outcome is None:
                asked_at = time.time()
                try:
                    self._outcome = (_fetch_document(), asked_at, "")
                except Exception as exc:  # health: allow BLE001 -- every failure is one outcome for the caller
                    self._outcome = (None, asked_at, str(exc) or type(exc).__name__)
            data, asked_at, failure = self._outcome
        if data is None:
            raise RuntimeError(failure)
        return data, asked_at


_shared_download: ContextVar[Optional[SharedCatalogDownload]] = ContextVar("plugin_catalog_download", default=None)


@contextmanager
def share_catalog_download(download: SharedCatalogDownload) -> Iterator[None]:
    """Inside, a :func:`fetch_live_catalog` that needs the network takes *download* instead of making its
    own request. Whether a home needs it is still decided by that home's cached copy alone."""
    token = _shared_download.set(download)
    try:
        yield
    finally:
        _shared_download.reset(token)


def _copy_newer_than(cache: Path, asked_at: float) -> Optional[dict[str, Any]]:
    """A readable copy another process wrote after *asked_at*: a shared document must not replace it."""
    try:
        if cache.stat().st_mtime > asked_at:
            data = json.loads(cache.read_text(encoding="utf-8-sig"))
            return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        pass
    return None


def fetch_live_catalog(*, force: bool = False) -> Optional[dict[str, Any]]:
    """The published ``plugin-catalog.json`` (``{"entries": [...], "removed": [...]}``), cached under
    ``HERMES_HOME/cache`` for :data:`LIVE_CATALOG_TTL_SECONDS`. ``None`` on ANY failure — callers fall
    back to the in-tree catalog. A failed network attempt is remembered for
    :data:`LIVE_CATALOG_FAILURE_TTL_SECONDS` so a dead host costs one timeout per TTL window, not one
    per call (``force`` bypasses both caches)."""
    global _live_fetch_failed_until
    cache = _live_cache_path()
    try:
        if not force and cache.is_file() and time.time() - cache.stat().st_mtime < LIVE_CATALOG_TTL_SECONDS:
            data = json.loads(cache.read_text(encoding="utf-8-sig"))
            _live_fetch_failed_until = 0.0
            return data
    except Exception as exc:
        logger.debug("Plugin catalog: unreadable live cache %s: %s", cache, exc)
    if not force and time.time() < _live_fetch_failed_until:
        return _stale_live_cache(cache)
    try:
        from hermes_constants import mkdir_under_hermes_home
        from utils import atomic_write_text

        shared = None if force else _shared_download.get()
        data, asked_at = shared.document() if shared is not None else (_fetch_document(), None)
        if asked_at is not None and (newer := _copy_newer_than(cache, asked_at)) is not None:
            return newer
        mkdir_under_hermes_home(cache.parent)
        # Atomic: a concurrent reader (gateway, TUI, a second CLI) must never see a half-written
        # document, which would read as a fetch failure and start its own 60 s failure window.
        atomic_write_text(cache, json.dumps(data), tmp_prefix=f"{cache.name}.tmp-")
        if asked_at is not None:  # each home's copy is as old as the request, not as its own write
            os.utime(cache, (asked_at, asked_at))
        _live_fetch_failed_until = 0.0
        return data
    except Exception as exc:
        logger.debug("Plugin catalog: live fetch failed: %s", exc)
        _live_fetch_failed_until = time.time() + LIVE_CATALOG_FAILURE_TTL_SECONDS
        return _stale_live_cache(cache)


_in_tree_catalog_time: Optional[float] = -1.0  # -1 = not resolved yet; None = no usable in-tree time


def in_tree_catalog_time() -> Optional[float]:
    """Commit time (epoch) of the last change to this checkout's ``plugin-catalog/``, or ``None`` when
    the install is not a git checkout (a release/pip install cannot be newer than the published doc).
    On a git checkout whose path history is unreadable without network — the treeless ``tree:0`` layout
    ``hermes update`` produces — the newest checked-out catalog file's mtime stands in for it, so a
    freshly updated checkout still outranks a doc fetched before the bump. Resolved once per process."""
    global _in_tree_catalog_time
    if _in_tree_catalog_time != -1.0:
        return _in_tree_catalog_time
    root = get_catalog_dir().parent
    resolved: Optional[float] = None
    if (root / ".git").exists():
        try:
            # Path history needs missing trees on tree:0 clones. The shared probe disables
            # lazy fetch only for its child and bounds timeout cleanup on every platform.
            out = bounded_git_probe(
                ["git", "-C", str(root), "log", "-1", "--format=%ct", "--", "plugin-catalog"],
                timeout=10,
            )
            resolved = float(out) if out else None
        except ValueError as exc:
            logger.debug("Plugin catalog: could not date the in-tree catalog: %s", exc)
        if resolved is None:
            # "History unreadable without network" must not collapse into "not a git checkout":
            # ``None`` feeds the frozen-copy rule that defers to the live doc, which would let a
            # cache fetched before ``hermes update`` re-pin the old sha on exactly the installs
            # that just bumped it. A treeless clone still has its checked-out files — only the
            # historical trees are missing — and their mtime dates the checkout that wrote them.
            resolved = _catalog_worktree_mtime()
    _in_tree_catalog_time = resolved
    return resolved


def _catalog_worktree_mtime() -> Optional[float]:
    """Newest mtime under the checkout's ``plugin-catalog/``: a no-network freshness signal for clones
    whose path history is unreachable (treeless or offline). ``None`` when nothing is checked out."""
    try:
        times = [p.stat().st_mtime for p in get_catalog_dir().rglob("*") if p.is_file()]
    except OSError:
        return None
    return max(times) if times else None


def _live_generated_time(data: dict[str, Any]) -> Optional[float]:
    raw = data.get("generated_at")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        from datetime import datetime, timezone
        parsed = datetime.fromisoformat(raw)
        return (parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)).timestamp()
    except ValueError:
        return None


def _has_commit(root: Path, commit: Any) -> Optional[bool]:
    """Whether the git checkout at *root* contains *commit*; ``None`` when that cannot be told: no git
    checkout, no commit named, or a depth-limited clone (``hermes update`` fills in its history)."""
    if not isinstance(commit, str) or not _SHA_RE.match(commit) or not (root / ".git").exists():
        return None

    def git(args: list[str]) -> str:
        return bounded_git_probe(["git", "-C", str(root), *args], timeout=10)

    if git(["rev-parse", "--is-shallow-repository"]) != "false":
        return None
    # A commit never fetched here is not contained; asking merge-base for it is slow (see local_presence).
    return local_presence(git, commit, ()) != "absent" and git(["merge-base", commit, "HEAD"]) == commit


def _tree_is_newer(data: dict[str, Any]) -> Optional[bool]:
    """Whether this checkout's catalog is newer than the published doc; ``None`` when that cannot be told.
    A checkout that contains the commit the doc was built from has all its changes. Dates cannot say that:
    ``generated_at`` is when the site was built, which can be hours after that commit, and local commits and
    merges are dated today. They decide only for a doc or a clone without the commit."""
    contained = _has_commit(get_catalog_dir().parent, data.get("source_commit"))
    if contained is not None:
        return contained
    published, tree = _live_generated_time(data), in_tree_catalog_time()
    return tree > published if tree is not None and published is not None else None


def _prefer_in_tree_entry(tree: PluginCatalogEntry, live: PluginCatalogEntry, tree_is_newer: Optional[bool]) -> bool:
    """For one entry present in both sources with a different pin: the newer catalog wins. Newer is
    decided by :func:`_tree_is_newer` when it can tell; otherwise by the entries' ``version`` labels when
    both parse; otherwise the live doc wins (a release install's in-tree copy is frozen at release time)."""
    if tree.sha == live.sha:
        return False
    if tree_is_newer is not None:
        return tree_is_newer
    if tree.version and live.version:
        try:
            from packaging.version import Version
            return Version(tree.version) > Version(live.version)
        except Exception:
            return False
    return False


def _merge_live_entry(
    live: PluginCatalogEntry,
    tree: Optional[PluginCatalogEntry],
    raw: dict[str, Any],
    get_tree_is_newer: Callable[[], Optional[bool]],
) -> PluginCatalogEntry:
    if tree is None:
        return live
    if tree.sha != live.sha and _prefer_in_tree_entry(tree, live, get_tree_is_newer()):
        return tree
    return _with_curated_fields(live, tree, raw)


def entries_from_live_payload(data: Any) -> Optional[list[PluginCatalogEntry]]:
    """Parse and merge a live-catalog JSON payload with the in-tree catalog (newer pin wins).
    Returns ``None`` when *data* is not a valid non-empty catalog payload."""
    if not isinstance(data, dict):
        return None
    raw_entries = data.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        return None
    entries = [e for i, raw in enumerate(raw_entries)
               if (e := entry_from_mapping(raw, f"{LIVE_CATALOG_URLS[0]}#{i}")) is not None]
    if not entries:
        return None
    raw_by_name = {str(raw.get("name")): raw for raw in raw_entries if isinstance(raw, dict)}
    get_tree_is_newer = cache(lambda: _tree_is_newer(data))

    if not _is_default_load_catalog():
        in_tree = {e.name: e for e in load_catalog()}
        return [_merge_live_entry(e, in_tree.get(e.name), raw_by_name.get(e.name) or {}, get_tree_is_newer)
                for e in entries]

    by_name, unindexed = _catalog_name_index(get_catalog_dir())
    unindexed_by_name: dict[str, tuple[Path, PluginCatalogEntry]] = {}
    for path in unindexed:
        parsed = _load_entry(path)
        if parsed is not None:
            unindexed_by_name[parsed.name] = (path, parsed)

    def resolve_tree(name: str) -> Optional[PluginCatalogEntry]:
        candidates: list[tuple[str, Path, Optional[PluginCatalogEntry]]] = [
            (p.name, p, None) for p, _ in by_name.get(name, ())
        ]
        if name in unindexed_by_name:
            upath, uentry = unindexed_by_name[name]
            candidates.append((upath.name, upath, uentry))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0])
        chosen: Optional[PluginCatalogEntry] = None
        for _, path, pre in candidates:
            entry = pre if pre is not None else _load_entry(path)
            if entry is not None and entry.name == name:
                chosen = entry
        return chosen

    merged: list[PluginCatalogEntry] = []
    for e in entries:
        raw = raw_by_name.get(e.name) or {}
        hits = by_name.get(e.name, ())
        has_unindexed = e.name in unindexed_by_name
        if not hits and not has_unindexed:
            merged.append(e)
            continue
        if (len(hits) == 1 and not has_unindexed and hits[0][1] == e.sha
                and all(key in raw for key in _CURATED_FIELDS)):
            merged.append(e)
            continue
        merged.append(_merge_live_entry(e, resolve_tree(e.name), raw, get_tree_is_newer))
    return merged


def live_cache_signature(max_age: float = LIVE_CATALOG_TTL_SECONDS) -> Optional[str]:
    """Fast freshness + file-stat signature of ``cache/plugin-catalog.json`` when present and younger than
    *max_age* (the TTL; :data:`LIVE_CATALOG_MAX_STALE_SECONDS` for a caller that serves a stale copy)."""
    cache = _live_cache_path()
    try:
        st = cache.stat()
    except OSError:
        return None
    if time.time() - st.st_mtime >= max_age:
        return None
    return f"{st.st_mtime_ns}:{st.st_size}"


def load_catalog_cached(max_age: float = LIVE_CATALOG_TTL_SECONDS) -> Optional[list[PluginCatalogEntry]]:
    """Merged catalog entries from the on-disk live cache when younger than *max_age* (default
    :data:`LIVE_CATALOG_TTL_SECONDS`), with ZERO network I/O. Returns ``None`` when the cache is missing,
    older, or unreadable."""
    cache = _live_cache_path()
    try:
        if time.time() - cache.stat().st_mtime >= max_age:
            return None
        data = json.loads(cache.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return entries_from_live_payload(data)


def cached_raw_entries() -> list[dict[str, Any]]:
    """The last download's entries, unmerged, while a start may still serve them
    (:data:`LIVE_CATALOG_MAX_STALE_SECONDS`), else none. Zero network I/O."""
    data = _stale_live_cache(_live_cache_path())
    entries = data.get("entries") if data else None
    return [raw for raw in entries if isinstance(raw, dict)] if isinstance(entries, list) else []


# One snapshot for the kill list, pin checks and re-pins in a manual operation.
# Resolve lazily: a check without catalog installs needs no network request.
_update_catalog: ContextVar[Callable[[], Optional[dict[str, Any]]] | None] = ContextVar(
    "plugin_update_catalog", default=None)


@contextmanager
def refresh_catalog_once() -> Iterator[None]:
    """Nested updates share the batch's first fetch, including its offline fallback."""
    if _update_catalog.get() is not None:
        yield
        return
    token = _update_catalog.set(cache(lambda: fetch_live_catalog(force=True)))
    try:
        yield
    finally:
        _update_catalog.reset(token)


def _catalog_payload() -> Optional[dict[str, Any]]:
    return (_update_catalog.get() or fetch_live_catalog)()


def load_catalog_live() -> list[PluginCatalogEntry]:
    """Entries from the live (or cached) catalog, else the in-tree catalog. When both name an entry at
    different pins the NEWER source supplies it — right after ``hermes update`` bumps an in-tree pin,
    a cache fetched before the bump must not re-install the old one (see :func:`_prefer_in_tree_entry`)."""
    merged = entries_from_live_payload(_catalog_payload())
    if merged is not None:
        return merged
    return [dataclasses.replace(e, shipped_fallback=True) for e in load_catalog()]


# Curated display fields a published doc older than the field does not carry. ``generated_at`` is the
# docs build time, not the content time, so a rebuild of an older catalog outranks a checkout that added
# the field; a doc that has the key (even ``false``) decides.
_CURATED_FIELDS = ("onboarding", "title", "default")


def _with_curated_fields(live: PluginCatalogEntry, tree: Optional[PluginCatalogEntry], raw: dict[str, Any]
                         ) -> PluginCatalogEntry:
    if tree is None or tree.sha != live.sha:
        return live
    missing = {key: getattr(tree, key) for key in _CURATED_FIELDS if key not in raw}
    return dataclasses.replace(live, **missing) if missing else live


def live_removed_list() -> list[RemovedEntry]:
    data = _catalog_payload()
    return _removed_from_list(data.get("removed")) if data else []


def get_live_catalog_entry(name: str) -> Optional[PluginCatalogEntry]:
    """Exact lookup: saved install records name their entry, and must never drift to another one."""
    return next((e for e in load_catalog_live() if e.name == name), None)


def find_catalog_entry_for_user(name: str) -> Optional[PluginCatalogEntry]:
    """What a user typed (``hermes plugins install|info <name>``): the exact entry, else the one a bundled
    name that left core (``google_meet``) now names (``google-meet``)."""
    from hermes_cli.left_core_migration import legacy_plugin_alias
    alias = legacy_plugin_alias(name)
    entries = load_catalog_live()
    return next((e for e in entries if e.name == name), None) or (
        next((e for e in entries if e.name == alias), None) if alias else None)


# ── Human summaries ──────────────────────────────────────────────────────────

def shipped_name_note(entry: PluginCatalogEntry) -> Optional[str]:
    """What the user must know when *entry* has the name of a plugin that ships with Hermes: they are two
    plugins, and a ``cron.provider: chronos`` or ``plugins disable chronos`` names only one of them."""
    from hermes_cli.plugin_identity import shipped_plugin
    shipped = shipped_plugin(entry.name)
    return (f"Hermes also ships its own plugin named '{entry.name}' ({shipped}); this entry installs another "
            f"one, from {entry.repo}") if shipped else None


def entry_capability_summary(entry: PluginCatalogEntry) -> str:
    """One paragraph shown at install/enable prompts: what the user is granting."""
    caps = entry.capabilities
    parts = [f"{label} {', '.join(items)}" for label, items in (
        ("registers tool(s):", caps.provides_tools), ("hook(s):", caps.provides_hooks),
        ("middleware:", caps.provides_middleware), ("requires env var(s):", caps.requires_env)) if items]
    bits = [f"{entry.name} ({entry.tier}, maintained by {entry.maintainer})"]
    if entry.description:
        bits.append(entry.description)
    bits.append(f"This plugin {'; '.join(parts) if parts else 'declares no tools, hooks, middleware, or env vars'}.")
    if entry.platforms:
        bits.append(f"Platforms: {', '.join(entry.platforms)}.")
    if entry.requires_hermes:
        bits.append(f"Requires Hermes {entry.requires_hermes}.")
    if note := shipped_name_note(entry):
        bits.append(f"{note}.")
    if entry.known_issues:
        # #124058: informational — the catalog documents traps (unsupported
        # install-method/mode combinations); surface them at install prompts
        # without blocking the install.
        bits.append(f"Known issues: {'; '.join(entry.known_issues)}.")
    return " ".join(bits)
