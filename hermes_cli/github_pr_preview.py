"""GitHub pull-request previews for chat links (``GET /api/git/github-pr``).

The desktop shortens a GitHub pull-request URL in chat to ``PR #N`` and shows its live state next
to it, plus a hover card with the title, branches, author and an excerpt. This module answers one
lookup for that: validated owner/repo/number in, a small normalized payload out.

Credentials, in order, so private repositories the user can see resolve too:

1. ``GH_TOKEN`` / ``GITHUB_TOKEN`` from the environment;
2. ``gh auth token`` (cached briefly, so a transcript full of links never spawns ``gh`` per link);
3. the unauthenticated REST API (public repositories);
4. ``gh api`` itself when no token could be read but ``gh`` is installed (its own credential
   store may still work, e.g. a keyring ``gh auth token`` cannot print).

A token is only ever placed in the ``Authorization`` header of the request to api.github.com. It is
never logged, cached in a payload, or included in an error message.

Answers are cached in memory (bounded, TTL by state) and concurrent lookups of one PR share a
single upstream request.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import CancelledError, Future, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Optional

from hermes_cli._subprocess_compat import bounded_probe_run

logger = logging.getLogger(__name__)

API_ROOT = "https://api.github.com"
USER_AGENT = "hermes-agent-pr-preview"
REQUEST_TIMEOUT_S = 8.0
GH_TIMEOUT_S = 10.0

# GitHub logins: alphanumerics and single inner hyphens, at most 39 characters.
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
# Repository names: letters, digits, '.', '-', '_' (never '.' or '..').
_REPO_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_MAX_NUMBER = 2**31 - 1

# TTLs (seconds). Open/draft PRs move; merged/closed ones settle. Failures retry soon.
TTL_ACTIVE_S = 300.0
TTL_SETTLED_S = 1800.0
TTL_ERROR_S = 60.0
TOKEN_TTL_S = 300.0
CACHE_MAX_ENTRIES = 256
EXCERPT_MAX_CHARS = 280


class PrPreviewError(Exception):
    """A lookup failure with the HTTP status the route should answer with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _UpstreamError(Exception):
    def __init__(self, status: int):
        super().__init__(f"GitHub answered {status}")
        self.status = status


def validate_pr_ref(owner: Any, repo: Any, number: Any) -> tuple[str, str, int]:
    """Return a checked ``(owner, repo, number)`` or raise ``PrPreviewError(400)``."""
    owner_s = str(owner or "").strip()
    repo_s = str(repo or "").strip()
    number_s = str(number if number is not None else "").strip()
    if not _OWNER_RE.match(owner_s):
        raise PrPreviewError(400, "invalid owner")
    if not _REPO_RE.match(repo_s) or repo_s in {".", ".."}:
        raise PrPreviewError(400, "invalid repo")
    if not number_s.isdigit() or number_s.startswith("0"):
        raise PrPreviewError(400, "invalid pull request number")
    value = int(number_s)
    if value < 1 or value > _MAX_NUMBER:
        raise PrPreviewError(400, "invalid pull request number")
    return owner_s, repo_s, value


# ── token ladder ──────────────────────────────────────────────────────────────────────────────────

_token_lock = threading.Lock()
_token_cache: Optional[tuple[float, Optional[str]]] = None  # (monotonic_ts, token or None)


def _env_token() -> Optional[str]:
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return None


def _gh_path() -> Optional[str]:
    return shutil.which("gh")


def _read_gh_token() -> Optional[str]:
    gh = _gh_path()
    if not gh:
        return None
    try:
        proc = bounded_probe_run([gh, "auth", "token", "--hostname", "github.com"], timeout=GH_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None
    if not proc or proc.returncode != 0:
        return None
    token = (proc.stdout or "").strip().splitlines()
    return token[0].strip() if token and token[0].strip() else None


def resolve_token() -> Optional[str]:
    """``GH_TOKEN``/``GITHUB_TOKEN``, else a briefly cached ``gh auth token``, else ``None``."""
    global _token_cache
    env = _env_token()
    if env:
        return env
    with _token_lock:
        now = time.monotonic()
        if _token_cache and now - _token_cache[0] < TOKEN_TTL_S:
            return _token_cache[1]
        token = _read_gh_token()
        _token_cache = (time.monotonic(), token)
        return token


def _forget_gh_token() -> None:
    global _token_cache
    with _token_lock:
        _token_cache = None


# ── upstream fetchers (module-level so tests can replace them) ─────────────────────────────────────


def _rest_fetch(owner: str, repo: str, number: int, token: Optional[str]) -> dict:
    url = f"{API_ROOT}/repos/{owner}/{repo}/pulls/{number}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise _UpstreamError(exc.code) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise _UpstreamError(0) from None


def _gh_fetch(owner: str, repo: str, number: int) -> dict:
    gh = _gh_path()
    if not gh:
        raise _UpstreamError(0)
    proc = bounded_probe_run([gh, "api", f"repos/{owner}/{repo}/pulls/{number}"], timeout=GH_TIMEOUT_S)
    if not proc:
        raise _UpstreamError(0)
    if proc.returncode != 0:
        err = (proc.stderr or "") + (proc.stdout or "")
        if "HTTP 404" in err or "Not Found" in err:
            raise _UpstreamError(404)
        raise _UpstreamError(0)
    try:
        return json.loads(proc.stdout or "")
    except ValueError:
        raise _UpstreamError(0) from None


def _fetch_raw(owner: str, repo: str, number: int) -> dict:
    token = resolve_token()
    if token:
        try:
            return _rest_fetch(owner, repo, number, token)
        except _UpstreamError as exc:
            if exc.status == 404:
                raise
            if exc.status == 401 and not _env_token():
                # A revoked gh token: forget it so the next lookup re-reads `gh auth token`.
                _forget_gh_token()
            # 401/403/5xx/network: a public repository may still answer without the token.
    try:
        return _rest_fetch(owner, repo, number, None)
    except _UpstreamError as exc:
        # `gh api` uses gh's own credential store, which may work even when no token could be
        # printed (and is the only way left when unauthenticated REST is rate-limited or blocked).
        if not token and _gh_path():
            return _gh_fetch(owner, repo, number)
        raise exc


# ── normalization ─────────────────────────────────────────────────────────────────────────────────

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
# Section headings ("## Summary") say nothing about the change itself: drop the whole line.
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}(?:\s.*)?$", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|`)")
_WS_RE = re.compile(r"\s+")


def body_excerpt(body: Any, limit: int = EXCERPT_MAX_CHARS) -> str:
    """A short plain-text excerpt of a PR description (markup stripped, whitespace collapsed)."""
    if not isinstance(body, str) or not body.strip():
        return ""
    text = _COMMENT_RE.sub(" ", body)
    text = _IMAGE_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _TAG_RE.sub(" ", text)
    text = _HEADING_RE.sub("", text)
    text = _EMPHASIS_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:.-")
    return f"{cut or text[:limit]}…"


def normalize_state(raw: dict) -> str:
    if raw.get("merged") or raw.get("merged_at"):
        return "merged"
    if str(raw.get("state") or "").lower() == "closed":
        return "closed"
    if raw.get("draft"):
        return "draft"
    return "open"


def _int_or_none(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _dict_at(source: dict, key: str) -> dict:
    value = source.get(key)
    return value if isinstance(value, dict) else {}


def normalize_pr(owner: str, repo: str, number: int, raw: dict) -> dict:
    if not isinstance(raw, dict) or not raw.get("title"):
        raise _UpstreamError(0)
    head = _dict_at(raw, "head")
    base = _dict_at(raw, "base")
    base_repo = _dict_at(base, "repo")
    user = _dict_at(raw, "user")
    state = normalize_state(raw)
    full_name = str(base_repo.get("full_name") or f"{owner}/{repo}")
    canonical_owner, _, canonical_repo = full_name.partition("/")
    return {
        "owner": canonical_owner or owner,
        "repo": canonical_repo or repo,
        "number": number,
        "title": str(raw.get("title") or "").strip(),
        "state": state,
        "draft": bool(raw.get("draft")),
        "merged": state == "merged",
        "headRef": str(head.get("ref") or ""),
        "baseRef": str(base.get("ref") or ""),
        "author": str(user.get("login") or ""),
        "bodyExcerpt": body_excerpt(raw.get("body")),
        "url": str(raw.get("html_url") or f"https://github.com/{owner}/{repo}/pull/{number}"),
        "isPrivate": bool(base_repo.get("private")),
        "additions": _int_or_none(raw.get("additions")),
        "deletions": _int_or_none(raw.get("deletions")),
        "changedFiles": _int_or_none(raw.get("changed_files")),
        "updatedAt": str(raw.get("updated_at") or ""),
    }


def _error_for(exc: _UpstreamError) -> PrPreviewError:
    if exc.status in (401, 403, 404):
        # GitHub answers 404 for a private repository the credentials cannot see.
        return PrPreviewError(404, "pull request not found or not accessible")
    if exc.status == 429:
        return PrPreviewError(503, "GitHub rate limit reached")
    return PrPreviewError(502, "GitHub is unavailable")


# ── cache + coalescing ────────────────────────────────────────────────────────────────────────────

_cache_lock = threading.Lock()
_cache: OrderedDict[tuple[str, str, int], tuple[float, Any]] = OrderedDict()
_inflight: dict[tuple[str, str, int], Future] = {}
_clock: Callable[[], float] = time.monotonic


def _ttl_for(payload: dict) -> float:
    return TTL_SETTLED_S if payload.get("state") in ("merged", "closed") else TTL_ACTIVE_S


def _store(key: tuple[str, str, int], value: Any, ttl: float) -> None:
    with _cache_lock:
        _cache[key] = (_clock() + ttl, value)
        _cache.move_to_end(key)
        while len(_cache) > CACHE_MAX_ENTRIES:
            _cache.popitem(last=False)


def clear_cache() -> None:
    global _token_cache
    with _cache_lock:
        _cache.clear()
        _inflight.clear()
    with _token_lock:
        _token_cache = None


def get_pr_preview(owner: Any, repo: Any, number: Any) -> dict:
    """Validated, cached, coalesced PR preview. Raises ``PrPreviewError`` on failure."""
    owner_s, repo_s, num = validate_pr_ref(owner, repo, number)
    key = (owner_s.lower(), repo_s.lower(), num)

    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > _clock():
            _cache.move_to_end(key)
            value = hit[1]
            if isinstance(value, PrPreviewError):
                raise value
            return dict(value)
        if hit:
            _cache.pop(key, None)
        pending = _inflight.get(key)
        leader = pending is None
        if leader:
            pending = Future()
            _inflight[key] = pending

    if not leader:
        try:
            result = pending.result(timeout=REQUEST_TIMEOUT_S * 3 + GH_TIMEOUT_S)
        except (FuturesTimeoutError, CancelledError):
            raise PrPreviewError(502, "GitHub is unavailable") from None
        if isinstance(result, PrPreviewError):
            raise result
        return dict(result)

    try:
        try:
            payload = normalize_pr(owner_s, repo_s, num, _fetch_raw(owner_s, repo_s, num))
            outcome: Any = payload
            _store(key, payload, _ttl_for(payload))
        except _UpstreamError as exc:
            outcome = _error_for(exc)
            _store(key, outcome, TTL_ERROR_S)
        except Exception:
            logger.exception("Unexpected error resolving GitHub PR preview for %s/%s#%d", owner_s, repo_s, num)
            outcome = PrPreviewError(502, "GitHub is unavailable")
            _store(key, outcome, TTL_ERROR_S)
    finally:
        with _cache_lock:
            if _inflight.get(key) is pending:
                _inflight.pop(key, None)

    pending.set_result(outcome)
    if isinstance(outcome, PrPreviewError):
        raise outcome
    return dict(outcome)
