"""Skills Hub discovery: the centralized Hermes index fetch (cached, revalidated
with ``If-None-Match``, stale-fallback), the source router, and parallel/unified
search across source adapters.

Hub state (cache dir, ``TapsManager``) is read from ``tools/skills_hub.py`` at call time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from tools.skills_hub_clawhub import ClawHubSource
from tools.skills_hub_github import (
    GitHubAuth, GitHubSource, _filter_results_by_provider, _provider_filter_of, parse_github_identifier,
)
from tools.skills_hub_models import SkillMeta, SkillSource, TRUST_RANK, _dedupe_by_trust, hub
from tools.skills_hub_official import HermesIndexSource, OptionalSkillSource
from tools.skills_hub_skillssh import SkillsShSource
from tools.skills_hub_sources import BrowseShSource, LobeHubSource, UrlSource, WellKnownSkillSource
from utils import atomic_json_write, atomic_write_bytes, read_json_or_empty

# Log-record parity with the origin module.
logger = logging.getLogger("tools.skills_hub")

# Tried in order. deploy-site.yml mirrors the docs feed to hermes-assets after each push or
# dispatch deploy on main (the scheduled skills-index refresh is a dispatch).
HERMES_INDEX_URLS = (
    "https://hermes-assets.nousresearch.com/api/skills-index.json",
    "https://hermes-agent.nousresearch.com/docs/api/skills-index.json",
)
HERMES_INDEX_TTL = 6 * 3600  # 6 hours


def _hermes_index_cache_file() -> Path:
    return hub()._index_cache_dir() / "hermes-index.json"


@dataclass(frozen=True)
class _Validator:
    """The ETag ``url`` sent with the cached body, and when that URL last confirmed it."""
    url: str
    etag: str
    at: float
    sha256: str


def _read_validator(path: Path, body: bytes) -> _Validator | None:
    raw = read_json_or_empty(path.with_suffix(".confirmed.json"))
    url, etag, at = raw.get("url"), raw.get("etag"), raw.get("at")
    if url not in HERMES_INDEX_URLS or not isinstance(at, (int, float)):
        return None
    if not isinstance(etag, str) or not etag or etag == "*" or not etag.isascii():
        return None
    # Another process can replace either file. Hash the bytes we parsed, not a second read of the path.
    digest = hashlib.sha256(body).hexdigest()
    return _Validator(url, etag, at, digest) if raw.get("sha256") == digest else None


def _write_confirmed(path: Path, url: str, etag: str, digest: str) -> None:
    try:
        atomic_json_write(path.with_suffix(".confirmed.json"), {
            "url": url, "etag": etag, "at": time.time(), "sha256": digest,
        })
    except OSError as exc:
        logger.debug("Hermes index confirmation write failed: %s", exc)


@dataclass(frozen=True)
class _DiskCopy:
    body: dict
    mtime: float
    validator: _Validator | None


def _read_index(path: Path) -> _DiskCopy | None:
    try:
        mtime = path.stat().st_mtime
        body = path.read_bytes()
        data = json.loads(body)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or "skills" not in data:
        return None
    # A recent download needs neither a sidecar read nor a hash of the whole index.
    validator = _read_validator(path, body) if time.time() - mtime > HERMES_INDEX_TTL else None
    return _DiskCopy(data, mtime, validator)


@dataclass(frozen=True)
class _Changed:
    """A 200 from ``url``: the index and the ETag that came with it ("" when none)."""
    body: dict
    etag: str
    url: str


@dataclass(frozen=True)
class _Unchanged:
    """A 304 to the ETag sent: the cached index is still that URL's current one."""


def _load_hermes_index() -> Optional[dict]:
    """Fetch the centralized skills index (rebuilt daily) from the first of
    HERMES_INDEX_URLS that answers, cached locally for HERMES_INDEX_TTL. A stale
    copy is revalidated with the ETag of the URL that served it; when every URL
    fails, serve the stale cache.
    """
    path = _hermes_index_cache_file()
    copy = _read_index(path)
    validator = copy.validator if copy else None
    if copy and time.time() - (validator.at if validator else copy.mtime) <= HERMES_INDEX_TTL:
        return copy.body
    cached = copy.body if copy else None
    # Each host issues its own ETags, so a validator goes back only to the URL that issued it.
    etags = {validator.url: validator.etag} if validator else {}
    outcome = next((o for url in HERMES_INDEX_URLS if (o := _fetch_hermes_index(url, etags.get(url, ""))) is not None), None)
    if isinstance(outcome, _Unchanged) and validator:
        _write_confirmed(path, validator.url, validator.etag, validator.sha256)
        return cached
    if not isinstance(outcome, _Changed):
        return cached
    try:
        body = json.dumps(outcome.body).encode()
        atomic_write_bytes(path, body)
        _write_confirmed(path, outcome.url, outcome.etag, hashlib.sha256(body).hexdigest())
    except OSError as exc:
        logger.debug("Hermes index cache write failed: %s", exc)
    return outcome.body


def _fetch_hermes_index(url: str, etag: str = "") -> _Changed | _Unchanged | None:
    """The index at ``url`` (conditional on ``etag`` when one is given), or None on any failure.

    Brotli is deliberately NOT negotiated: the index is tens of MB and httpx's
    streaming Brotli decoder (brotlicffi, pinned for Discord attachments) raises
    DecodingError on payloads this size — which surfaced as a silently empty
    Skills Hub. gzip/deflate first; the identity retry covers proxies that
    ignore the header and return Brotli anyway.
    """
    # Split the old 15s fetch allowance so stale search still fits in the 30s fan-out.
    deadline = time.monotonic() + 15.0 / len(HERMES_INDEX_URLS)
    # A weak ETag (W/"...", which CDN77 sends with gzip) goes back byte for byte.
    conditional = {"If-None-Match": etag} if etag else {}
    for accept_encoding in ("gzip, deflate", "identity"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            resp = hub()._skills_hub_http_get(
                url, timeout=remaining, headers={**conditional, "Accept-Encoding": accept_encoding})
            if resp.status_code == 304 and etag:
                return _Unchanged()
            if resp.status_code != 200:
                logger.debug("Hermes index fetch from %s returned %d", url, resp.status_code)
                return None
            data = resp.json()
            if not (isinstance(data, dict) and isinstance(data.get("skills"), list)):
                return None
            new_etag = resp.headers.get("ETag")
            return _Changed(data, new_etag if isinstance(new_etag, str) else "", url)
        except httpx.DecodingError as e:
            logger.debug("Hermes index decode failed (%s, Accept-Encoding=%s): %s", url, accept_encoding, e)
        except (httpx.HTTPError, ValueError) as e:  # ValueError: bad JSON or bad UTF-8
            logger.debug("Hermes index fetch from %s failed: %s", url, e)
            return None
    return None


# Registries Hermes never sources skills from: id -> (label, display form). The one place this
# policy lives: discovery drops them, cached index rows are filtered, and explicit requests are
# refused through the helpers below. Installed copies stay local and are no longer updated.
_UNSEARCHED_REGISTRIES = {
    SkillsShSource.SOURCE_ID: ("skills.sh", "skills-sh/<owner>/<repo>/<skill>"),
    ClawHubSource.SOURCE_ID: ("ClawHub", "clawhub/<slug>"),
}
# External API sources the centralized index already covers (coverage only, not
# policy: see _UNSEARCHED_REGISTRIES); skipped when the
# index is available and no source filter is active (~70 GitHub calls/search
# for unauthenticated users otherwise).
API_SOURCE_IDS = frozenset({"github", "lobehub", "well-known"})
# Consulted only when the index answered a non-empty query with nothing: the
# index is rebuilt asynchronously and lags the registries, so a skill that is
# live on one may not be in it yet. GitHub stays out — one miss (a typo)
# would burn an unauthenticated user's whole hourly GitHub budget.
_INDEX_MISS_FALLBACK_IDS = API_SOURCE_IDS - {"github"}
# Cap on the fallback pass. Without its own budget a slow registry would make
# every unfiltered miss (a typo) stall CLI/TUI/dashboard for the callers'
# full 30 s ``overall_timeout`` where the index alone answered instantly.
_INDEX_MISS_FALLBACK_BUDGET = 8.0


def _unsearched_entry(source: str) -> Optional[tuple[str, str]]:
    source_id = source.strip().lower()
    if f"{source_id}/" in SkillsShSource._ID_PREFIX_ALIASES:  # rows and users also write "skills.sh"
        source_id = SkillsShSource.SOURCE_ID
    return _UNSEARCHED_REGISTRIES.get(source_id)


def unsearched_registry(source: str) -> str:
    """Display name of the registry ``source`` names when Hermes does not search it, else ``""``."""
    entry = _unsearched_entry(source)
    return entry[0] if entry else ""


def unsearched_source_notice(source: str) -> str:
    """What to tell a user who asked to use an excluded registry; ``""`` otherwise."""
    entry = _unsearched_entry(source)
    if entry is None:
        return ""
    return f"Hermes no longer sources skills from {entry[0]}. Existing installed copies are left unchanged."


def source_refusal_notice(identifier: str, source_id: str = "") -> str:
    """Why Hermes will not source ``identifier`` at all; ``""`` when it may."""
    label = unsearched_registry(source_id)
    text = _trimmed(identifier or "")
    if not label:
        if text.startswith("@"):
            label = "ClawHub"
        elif text.lower().startswith(("http://", "https://")):
            host = (urlsplit(text).hostname or "").removeprefix("www.")
            if host in {"skills.sh", "clawhub.ai"}:
                label = _UNSEARCHED_REGISTRIES[SkillsShSource.SOURCE_ID if host == "skills.sh" else ClawHubSource.SOURCE_ID][0]
        else:
            label = unsearched_registry(registry_from_identifier(text))
    return f"Hermes no longer sources skills from {label}. Existing installed copies are left unchanged." if label else ""


def short_name_refusal(meta: SkillMeta) -> str:
    """Why a short name may not resolve to ``meta``; ``""`` when it may."""
    return unsearched_source_notice(meta.source or "")


def unsearched_short_name_refusal(query: str, sources: list[SkillSource]) -> str:
    """Notice when a short name exactly matches only a cached excluded-registry row."""
    needle = query.strip().strip("/").lower()
    if not needle:
        return ""
    for source in sources:
        if source.source_id() != "hermes-index":
            continue
        for row in source.search(query, limit=20):
            names = {str(row.name).strip().lower(), str(row.identifier).rstrip("/").rsplit("/", 1)[-1].lower()}
            if needle in names and (notice := short_name_refusal(row)):
                return notice
    return ""


def searched_sources(sources: list[SkillSource]) -> list[SkillSource]:
    return [src for src in sources if not unsearched_registry(src.source_id())]


def _registry_prefixes() -> tuple[tuple[str, str], ...]:
    """Identifier prefixes each adapter accepts, from the adapters themselves (``<SOURCE_ID>/``, the
    skills.sh spellings, ``well-known:``), so a fetch no adapter answered still names the registry
    it was meant for. Bare owner/repo/path stays unresolved, ``github/<repo>/<skill>`` included:
    ``github`` is a GitHub account there."""
    return (
        *((f"{cls.SOURCE_ID}/", cls.SOURCE_ID) for cls in (OptionalSkillSource, ClawHubSource, LobeHubSource, BrowseShSource)),
        *((prefix, SkillsShSource.SOURCE_ID) for prefix in SkillsShSource._ID_PREFIX_ALIASES),
        (f"{WellKnownSkillSource.SOURCE_ID}:", WellKnownSkillSource.SOURCE_ID),
        ("http://", UrlSource.SOURCE_ID), ("https://", UrlSource.SOURCE_ID),
    )


def registry_from_identifier(identifier: str) -> str:
    """Id of the source ``identifier`` names by its prefix or by being a web address, else ``"unresolved"``."""
    lowered = identifier.lower()
    if lowered.startswith(("http://", "https://")) and "/.well-known/skills/" in lowered:
        return "well-known"
    parsed = parse_github_identifier(identifier)
    if parsed and parsed[2]:  # the page a browser shows for a skill folder, not a file to download
        return "github"
    return next((sid for prefix, sid in _registry_prefixes() if lowered.startswith(prefix)), "unresolved")


def _trimmed(identifier: str) -> str:
    return identifier.strip("/ \t\r\n")


def is_short_name(identifier: str) -> bool:
    """``my-skill``, also written ``my-skill/`` or ``/my-skill``: a stray slash adds no owner or source."""
    return "/" not in _trimmed(identifier)


def lookup_sources(sources: list[SkillSource], identifier: str) -> list[SkillSource]:
    """Adapters that may inspect or fetch ``identifier`` as the user gave it. A short name is a search,
    so it never reaches an unsearched registry through that adapter's own lookup, and an identifier
    that names its source reaches no unsearched registry but that one."""
    if is_short_name(identifier):
        return searched_sources(sources)
    if source_refusal_notice(identifier):
        return []
    named = registry_from_identifier(_trimmed(identifier))
    if named == "unresolved" or (named == LobeHubSource.SOURCE_ID and _trimmed(identifier).count("/") > 1):
        return searched_sources(sources)
    return [src for src in sources if src.source_id() == named and not unsearched_registry(src.source_id())]


def create_source_router(auth: Optional[GitHubAuth] = None) -> list[SkillSource]:
    """All configured source adapters, in priority order."""
    from tools.skills_hub import TapsManager
    if auth is None:
        auth = GitHubAuth()
    return [
        OptionalSkillSource(auth=auth),   # official optional skills (highest priority)
        HermesIndexSource(auth=auth),     # centralized index (search + resolved install paths)
        SkillsShSource(auth=auth),
        WellKnownSkillSource(),
        UrlSource(),                      # direct HTTP(S) URL to a SKILL.md
        GitHubSource(auth=auth, extra_taps=TapsManager().list_taps()),
        ClawHubSource(),
        LobeHubSource(),
        BrowseShSource(),                 # browse.sh site-specific browser skills
    ]


def _search_one_source(
    src: SkillSource, query: str, limit: int, provider_filter: str = "",
) -> tuple[str, list[SkillMeta]]:
    """Search a single source.  Runs in a thread for parallelism."""
    try:
        # These sources mix providers in one catalog. Narrow before their top-N
        # cut so another provider cannot crowd every requested match out.
        if provider_filter and isinstance(src, (HermesIndexSource, GitHubSource)):
            return src.source_id(), src.search(query, limit=limit, provider_filter=provider_filter)
        return src.source_id(), src.search(query, limit=limit)
    except Exception as e:
        logger.debug("Search failed for %s: %s", src.source_id(), e)
        return src.source_id(), []


def _select_active_sources(sources: list[SkillSource], source_filter: str) -> list[SkillSource]:
    """Sources to query for ``source_filter``.

    A provider filter (nvidia/openai/...) is not a source id — the data lives
    in the index/github source under ``extra.provider`` — so it selects like
    "all". Mixed-provider sources narrow before their top-N cut; the walker
    cuts every source's results. "official" is always queried alongside an
    explicit source filter. ``sources`` holds no unsearched registry; asking
    for one selects nothing (callers show ``unsearched_source_notice``).
    """
    if unsearched_registry(source_filter):
        return []
    effective = "all" if _provider_filter_of(source_filter) else source_filter
    index_available = effective == "all" and any(
        src.source_id() == "hermes-index" and getattr(src, "is_available", False) for src in sources
    )
    active: list[SkillSource] = []
    for src in sources:
        sid = src.source_id()
        if effective != "all" and sid != effective and sid != "official":
            continue
        if index_available and sid in API_SOURCE_IDS:
            continue
        active.append(src)
    return active


def _index_miss_fallback_sources(
    sources: list[SkillSource], active: list[SkillSource], query: str, source_counts: dict[str, int],
    provider_filter: str = "",
) -> list[SkillSource]:
    """Registries to consult after the index stood in for them and found nothing.

    Empty for a browse (no query), when the index was not consulted (no skip
    happened), when it returned matches, or when it did not answer at all
    (timed out: no budget is left and the registries would only be blamed as
    late without being asked). Also empty under a provider filter
    (``--source nvidia``): the fallback registries carry no ``extra.provider``,
    so their results would all be cut and the calls would only burn budget.
    """
    if not query.strip() or provider_filter or not any(src.source_id() == "hermes-index" for src in active):
        return []
    if source_counts.get("hermes-index") != 0:
        return []
    return [src for src in sources if src.source_id() in _INDEX_MISS_FALLBACK_IDS and src not in active]


def _fan_out(
    active: list[SkillSource], query: str, per_source_limits: dict[str, int], provider_filter: str,
    deadline: float, on_source_done: Optional[Any], all_results: list[SkillMeta],
    source_counts: dict[str, int], timed_out_ids: list[str],
) -> None:
    """Query ``active`` in parallel until ``deadline`` (monotonic), merging into the accumulators."""
    from concurrent.futures import as_completed
    from agent.daemon_pool import DaemonThreadPoolExecutor

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        timed_out_ids.extend(src.source_id() for src in active)
        return
    # Not a ``with`` block: its shutdown(wait=True) would block on a slow source
    # for minutes and defeat ``overall_timeout``. Daemon workers so an
    # abandoned source cannot block interpreter exit either.
    pool = DaemonThreadPoolExecutor(max_workers=min(len(active), 8))
    futures = {
        pool.submit(
            _search_one_source, src, query, per_source_limits.get(src.source_id(), 50), provider_filter,
        ): src.source_id()
        for src in active
    }
    # Merged in source order, not completion order: the dedupe keeps the first copy of an
    # identifier on a trust tie, which must not depend on which source answered first.
    finished: dict[Any, list[SkillMeta]] = {}
    try:
        for fut in as_completed(futures, timeout=remaining):
            try:
                sid, results = fut.result(timeout=0)
                if provider_filter:
                    # One owner for the merged provider cut: sources that cannot
                    # filter per-tap (official, url, ...) are narrowed here, so
                    # every caller (CLI, TUI gateway, dashboard) sees one rule.
                    results = _filter_results_by_provider(results, provider_filter)
                # Cached indexes can predate registry removal: never surface those rows.
                results = [r for r in results if not unsearched_registry(r.source or "")]
                source_counts[sid] = len(results)
                finished[fut] = results
                if on_source_done:
                    on_source_done(sid, len(results))
            except Exception:
                pass
    except TimeoutError:
        late = [futures[f] for f in futures if not f.done()]
        timed_out_ids.extend(late)
        if late:
            logger.debug("Skills browse timed out waiting for: %s", ", ".join(late))
    finally:
        for fut in futures:
            all_results.extend(finished.get(fut, ()))
        pool.shutdown(wait=False, cancel_futures=True)


def parallel_search_sources(
    sources: list[SkillSource], query: str = "", per_source_limits: Optional[dict[str, int]] = None,
    source_filter: str = "all", overall_timeout: float = 30, on_source_done: Optional[Any] = None,
) -> tuple[list[SkillMeta], dict[str, int], list[str]]:
    """Search all sources in parallel with an overall timeout.

    Returns ``(all_results, source_counts, timed_out_ids)``. *on_source_done*
    is an optional ``(source_id, count) -> None`` progress callback. Under a
    provider filter every source's results are narrowed before they are
    counted and merged, so callers need no provider logic of their own.

    When the centralized index stood in for the external registries and found
    nothing for a non-empty query, those registries (never the unsearched
    ones) are queried within the same ``overall_timeout`` — capped at ``_INDEX_MISS_FALLBACK_BUDGET`` so a
    slow registry cannot turn an instant index miss into a 30 s stall — so
    every caller (CLI, TUI gateway, dashboard) still finds skills the index
    has not picked up yet.
    """
    per_source_limits = per_source_limits or {}
    sources = searched_sources(sources)  # once, for both passes
    active = _select_active_sources(sources, source_filter)
    provider_filter = _provider_filter_of(source_filter)
    all_results: list[SkillMeta] = []
    source_counts: dict[str, int] = {}
    timed_out_ids: list[str] = []
    if not active:
        return all_results, source_counts, timed_out_ids

    deadline = time.monotonic() + overall_timeout
    _fan_out(active, query, per_source_limits, provider_filter, deadline, on_source_done,
             all_results, source_counts, timed_out_ids)
    fallback = _index_miss_fallback_sources(sources, active, query, source_counts, provider_filter)
    if fallback:
        fallback_deadline = min(deadline, time.monotonic() + _INDEX_MISS_FALLBACK_BUDGET)
        _fan_out(fallback, query, per_source_limits, provider_filter, fallback_deadline, on_source_done,
                 all_results, source_counts, timed_out_ids)
    return all_results, source_counts, timed_out_ids


def unified_search(query: str, sources: list[SkillSource],
                   source_filter: str = "all", limit: int = 10) -> list[SkillMeta]:
    """Search all sources (in parallel) and merge results."""
    all_results, _, _ = parallel_search_sources(sources, query=query, source_filter=source_filter, overall_timeout=30)
    deduped = _dedupe_by_trust(all_results)
    # Stable-sort by trust before truncating so the limit cut never drops a
    # builtin/official entry because a high-volume community source finished
    # first; insertion order is preserved within each rank.
    deduped.sort(key=lambda r: -TRUST_RANK.get(r.trust_level, 0))
    return deduped[:limit]
