"""Result caching for web_search / web_extract; both caches TTL-bounded (default 20 min,
``web.cache_ttl_minutes``; disable with ``web.cache_enabled: false``), only successful responses cache.
* **Search memo** — in-memory, per-process, single-flighted: concurrent identical queries share one
  paid request. Limits bucket to 10/20/50/100 so near-identical requests share an entry. Entries and
  in-flight locks are per served profile (one process serves many under multiplexing).
* **Extract cache** — disk-backed under ``cache/web`` (cross-process) with a JSON sidecar index:
  URL digest → (file, fetched_at, title). Hits re-run the normal truncate pipeline.
Lives here, not in tool dispatch, so hits sit *after* every safety check and skip only the vendor call.
"""

import hashlib
import json
import logging
import re
import secrets
import threading
import time
import hermes_time
from contextlib import suppress
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse
from tools.registry import CHECK_FN_CACHE_BYPASS, check_fn_cache_scope
from utils import atomic_json_write

logger = logging.getLogger(__name__)

# Requested limits round UP to a bucket so cache keys collide on purpose.
_LIMIT_BUCKETS = (10, 20, 50, 100)

DEFAULT_TTL_MINUTES = 20

_INDEX_FILENAME = "extract-index.json"
_INDEX_MAX_ENTRIES = 500  # oldest entries evicted past this


def _web_config() -> dict:
    try:
        from tools.web_tools import _load_web_config
        return _load_web_config()
    except Exception:
        return {}


def cache_enabled() -> bool:
    """Both caches honor ``web.cache_enabled`` (default: on)."""
    return True if (val := _web_config().get("cache_enabled")) is None else bool(val)


def ttl_seconds() -> float:
    """TTL from ``web.cache_ttl_minutes`` (default 20, clamped 1–1440)."""
    raw = _web_config().get("cache_ttl_minutes")
    try:
        minutes = float(raw) if raw is not None else DEFAULT_TTL_MINUTES
    except (TypeError, ValueError):
        minutes = DEFAULT_TTL_MINUTES
    return max(1.0, min(minutes, 1440.0)) * 60.0


def bucket_limit(limit: int) -> int:
    """Round a requested result count up to the nearest bucket."""
    return next((b for b in _LIMIT_BUCKETS if limit <= b), _LIMIT_BUCKETS[-1])


def normalize_query(query: str) -> str:
    """Case-fold and collapse whitespace so trivial variants share an entry."""
    return re.sub(r"\s+", " ", (query or "").strip().lower())


def _host_slug(url: str) -> str:
    """Filesystem-safe hostname slug for cache filenames (``"page"`` when hostless). Shared with
    tools.web_tools_truncate."""
    host = (urlparse(url).hostname or "page").replace(":", "_")
    return re.sub(r"[^A-Za-z0-9._-]", "-", host)[:60].strip("-") or "page"


def _deep_copy(response: dict) -> dict:
    """Defensive copy so callers mutating a hit never corrupt the cached entry."""
    return json.loads(json.dumps(response))


# ─── Search memo (in-memory, single-flight) ───────────────────────────────────

class SearchMemo:
    """TTL memo + single-flight coalescer for search responses. Thread-safe: the parallel tool-dispatch pool
    and subagents share this process, so identical queries genuinely race; per-key locks make the losers
    wait for (and share) the winner's response."""

    def __init__(self) -> None:
        self._store: dict[tuple, tuple[float, dict]] = {}  # key -> (expires_at, response)
        self._store_lock = threading.Lock()
        self._key_locks: dict[tuple, threading.Lock] = {}

    @staticmethod
    def _key(provider: str, query: str, limit: int) -> Optional[tuple]:
        """Memo key, or None to bypass the memo. A response is paid for with one profile's provider
        key and config, so another profile served by this process must neither read it nor wait on
        its request (#158297). Same boundary as the check_fn cache; an unresolvable served profile
        bypasses rather than share a bucket."""
        scope = check_fn_cache_scope()
        if scope == CHECK_FN_CACHE_BYPASS:
            return None
        return (scope, provider, normalize_query(query), bucket_limit(limit))

    def lookup(self, provider: str, query: str, limit: int) -> Optional[dict]:
        if not cache_enabled():
            return None
        key = self._key(provider, query, limit)
        if key is None:
            return None
        with self._store_lock:
            hit = self._store.get(key)
            if hit is None or hermes_time.deadline_clock() >= hit[0]:
                self._store.pop(key, None)
                return None
        logger.info("web_search cache hit: %r via %s", query, provider)
        return _deep_copy(hit[1])

    def store(self, provider: str, query: str, limit: int, response: dict) -> None:
        """Cache a SUCCESSFUL response for the bucketed key."""
        if not cache_enabled() or not isinstance(response, dict) or not response.get("success"):
            return
        key = self._key(provider, query, limit)
        if key is None:
            return
        with self._store_lock:
            now = hermes_time.deadline_clock()  # opportunistic expiry sweep bounds memory
            for k in [k for k, (exp, _) in self._store.items() if now >= exp]:
                del self._store[k]
            self._store[key] = (now + ttl_seconds(), _deep_copy(response))

    def flight_lock(self, provider: str, query: str, limit: int) -> threading.Lock:
        """Per-key lock held around lookup-miss → paid request → store."""
        key = self._key(provider, query, limit)
        if key is None:
            return threading.Lock()  # memo bypassed: nothing to coalesce with
        with self._store_lock:
            lock = self._key_locks.get(key)
            if lock is None:
                # Bound the lock table, but never evict a HELD lock: dropping one lets a concurrent
                # identical request mint a fresh lock and issue a duplicate paid call. locked() is a
                # safe snapshot under _store_lock because holders already have their reference.
                # See #94618.
                if len(self._key_locks) > 256:
                    self._key_locks = {k: v for k, v in self._key_locks.items() if v.locked()}
                lock = self._key_locks[key] = threading.Lock()
            return lock

    def clear(self) -> None:
        """Drop all cached entries (tests; config changes)."""
        with self._store_lock:
            self._store.clear()
            self._key_locks.clear()


search_memo = SearchMemo()


def slice_search_response(response: dict, limit: int) -> dict:
    """Trim a bucketed response's result list down to the caller's limit."""
    try:
        web = response.get("data", {}).get("web")
        if isinstance(web, list) and len(web) > limit:
            out = _deep_copy(response)
            out["data"]["web"] = out["data"]["web"][:limit]
            return out
    except Exception:
        pass
    return response


# ─── Extract cache (disk-backed, reuses cache/web) ────────────────────────────

_index_lock = threading.Lock()


def _cache_dir() -> Optional[Path]:
    try:
        from hermes_constants import get_hermes_dir
        d = get_hermes_dir("cache/web", "web_cache")
        d.mkdir(parents=True, exist_ok=True)
        return d
    except Exception:
        return None


def _load_index() -> dict:
    d = _cache_dir()
    if d is None:
        return {}
    try:
        data = json.loads((d / _INDEX_FILENAME).read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _fetched_at(entry) -> float:
    try:
        return float(entry.get("fetched_at", 0))
    except (TypeError, ValueError, OverflowError):  # a malformed row sorts oldest
        return 0.0


def _save_index(index: dict, superseded: Optional[dict] = None) -> None:
    if (d := _cache_dir()) is None:
        return
    path = d / _INDEX_FILENAME
    # Expired rows can only miss, and past the cap the oldest go; a dropped row's .cache.md goes with it,
    # because the index is the only way back to that file (dropping just the row leaked it forever).
    horizon = time.time() - ttl_seconds()
    kept = {k: v for k, v in index.items() if isinstance(v, dict) and _fetched_at(v) > horizon}
    if len(kept) > _INDEX_MAX_ENTRIES:
        kept = dict(sorted(kept.items(), key=lambda kv: _fetched_at(kv[1]), reverse=True)[:_INDEX_MAX_ENTRIES])
    try:
        # CLI, gateway, cron, and subagents all write this index; the replace is atomic, so the worst case
        # under concurrent writers is a lost insert, never a truncated index.
        atomic_json_write(path, kept, indent=None)
    except Exception as exc:
        logger.debug("Failed to save web extract cache index: %s", exc)
        return
    root = d.resolve()
    dropped = [entry for key, entry in index.items() if key not in kept] + [superseded]
    for entry in dropped:
        if not isinstance(entry, dict):
            continue
        with suppress(Exception):
            file_path = Path(entry["file"]).resolve()
            # The index is plain JSON on disk: never let a tampered row delete outside cache/web.
            if root in file_path.parents and file_path.name.endswith(".cache.md"):
                file_path.unlink(missing_ok=True)


def _url_digest(url: str, format: Optional[str], provider: str = "") -> str:
    # format AND provider are part of the key: html != markdown, and one backend's rendering is not another's.
    raw = f"{url}\n{format or 'markdown'}\n{provider or ''}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _entry_file_path(url: str, format: Optional[str], provider: str) -> Optional[Path]:
    """Dedicated cache file per (url, format, provider) — deliberately NOT the truncate-store file
    (keyed on URL alone), which html/markdown or two providers' copies of one URL would overwrite.

    The truncate-store file keeps its role for read_file paging; these files exist only for cache reuse and
    carry the full key in their name. See #94618. Each write gets a new name: _save_index unlinks a dropped
    row's file after its index write, with no lock shared across processes, so a reused name would let that
    stale unlink delete the file of a row another process has just committed for the same key.
    """
    if (d := _cache_dir()) is None:
        return None
    slug = "page"
    with suppress(Exception):
        slug = _host_slug(url)
    return d / f"{slug}-{_url_digest(url, format, provider)}-{secrets.token_hex(4)}.cache.md"


def _host_matches_pattern(host: str, pattern: str) -> bool:
    """Case-insensitive: exact, ``*.wildcard``, or bare-domain suffix
    (``mysite.dev`` also matches ``preview.mysite.dev``)."""
    host = host.lower().strip(".")
    pattern = (pattern or "").lower().strip().strip(".").removeprefix("*.")
    return bool(pattern) and (host == pattern or host.endswith("." + pattern))


def _is_cache_exempt_host(url: str) -> bool:
    """True when the host matches ``web.cache_exempt_hosts`` — sites the user develops over public DNS
    (staging, tunnels, previews) that must fetch live."""
    try:
        patterns = _web_config().get("cache_exempt_hosts") or []
        host = (urlparse(url).hostname or "").strip("[]")
        if not isinstance(patterns, (list, tuple)) or not host:
            return False
        return any(_host_matches_pattern(host, str(p)) for p in patterns)
    except Exception:
        return False


def _is_local_dev_url(url: str) -> bool:
    """True for loopback/private/LAN URLs — never cached: they are the user's own fast-changing dev servers.
    Hostname heuristics only, no DNS: this is a freshness decision, not a security boundary (SSRF enforcement
    lives in utils/url_safety.py, which blocks these by default anyway)."""
    try:
        host = (urlparse(url).hostname or "").strip("[]").lower()
        # Unparseable → don't cache; single-label (no "." / ":") == LAN name, not public DNS.
        if not host or host == "localhost" or host.endswith((".localhost", ".local")):
            return True
        if "." not in host and ":" not in host:
            return True
        import ipaddress
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            return False  # public DNS name
        return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified
    except Exception:
        return True


def _cacheable(url: str) -> bool:
    """Extract-cache gate: enabled, not a local-dev host, not user-exempted."""
    return cache_enabled() and not (_is_local_dev_url(url) or _is_cache_exempt_host(url))


def extract_cache_get(url: str, format: Optional[str] = None, provider: str = "") -> Optional[dict]:
    """Return {'url','title','content'} for a fresh cached page, else None."""
    if not _cacheable(url):
        return None
    with _index_lock:
        entry = _load_index().get(_url_digest(url, format, provider))
    if not entry or (time.time() - float(entry.get("fetched_at", 0))) >= ttl_seconds():
        return None
    try:
        file_path, cache_root = Path(entry["file"]), _cache_dir()
        # The index is plain JSON on disk; never let a tampered entry read outside cache/web.
        if cache_root is None or cache_root.resolve() not in file_path.resolve().parents:
            return None
        content = file_path.read_text(encoding="utf-8-sig")
    except Exception:
        return None
    # The body file and its index entry are separate writes; serve only the body the entry (and its
    # ``final_url``) was recorded for. Entries from before the digest carry no ``final_url`` either.
    if ("content_sha256" in entry or "final_url" in entry) and entry.get("content_sha256") != _content_sha(content):
        return None
    logger.info("web_extract cache hit: %s", url)
    return {"url": url, "title": entry.get("title", ""), "content": content, "error": None, "cached": True,
            "final_url": entry.get("final_url") or url}


def _content_sha(content: str) -> str:
    # Hash the text as ``extract_cache_get`` reads it back: text-mode reads translate CRLF/CR to LF
    # and ``utf-8-sig`` drops a leading BOM, so a raw-text digest would never match those pages.
    normalized = content.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def extract_cache_record_final_url(
    url: str, final_url: str, content: str, format: Optional[str] = None, provider: str = ""
) -> None:
    """Remember the post-redirect URL behind a cached page, so a hit can re-run the website policy and
    SSRF gates against the page it actually serves (a blocklist added after caching must still bite).
    Compare-and-set on *content*: when another fetch of the same key wrote its body in between (or this
    write was skipped), the entry is left alone rather than pairing that body with this final URL."""
    with _index_lock:
        index = _load_index()
        entry = index.get(_url_digest(url, format, provider))
        if entry is None or entry.get("content_sha256") != _content_sha(content):
            return
        entry["final_url"] = final_url
        _save_index(index)


def extract_cache_put(
    url: str, content: str, title: str = "", format: Optional[str] = None, provider: str = ""
) -> bool:
    """Store one successful extraction's full clean text for TTL reuse; pages over the truncate-store
    ceiling are not cached (serving a capped copy back as if whole would silently lose the tail).
    True only when this call wrote the entry."""
    if not content or not _cacheable(url):
        return False
    try:
        from tools.web_tools_truncate import MAX_STORED_TEXT_CHARS
        file_path = _entry_file_path(url, format, provider)
        if len(content) > MAX_STORED_TEXT_CHARS or file_path is None:
            return False
        from utils.spill_safety import write_text_exclusive
        write_text_exclusive(file_path, content, private=False, overwrite=True)
        with _index_lock:
            index = _load_index()
            digest = _url_digest(url, format, provider)
            superseded = index.get(digest)
            index[digest] = {
                "url": url, "file": str(file_path), "title": title or "", "fetched_at": time.time(),
                "content_sha256": _content_sha(content),
            }
            _save_index(index, superseded)
        return True
    except Exception as exc:
        logger.debug("Failed to cache web extract for %s: %s", url, exc)
        return False
