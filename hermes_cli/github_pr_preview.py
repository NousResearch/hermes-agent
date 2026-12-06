"""GitHub pull-request previews for chat links (``GET /api/git/github-pr``).

The desktop shortens a GitHub pull-request URL in chat to ``PR #N`` and shows its live state next
to it, plus a hover card with the title, branches, author and an excerpt. This module answers one
lookup for that: validated owner/repo/number in, a small normalized payload out.

Credentials, in order, so private repositories the user can see resolve too:

1. ``GH_TOKEN`` / ``GITHUB_TOKEN`` of the requesting profile (``get_secret``, so the route's profile
   scope decides; another profile's launch environment never answers);
2. ``gh auth token`` (cached briefly per profile, so a transcript full of links never spawns ``gh``
   per link);
3. the unauthenticated REST API (public repositories);
4. ``gh api`` itself when no token could be read but ``gh`` is installed (its own credential
   store may still work, e.g. a keyring ``gh auth token`` cannot print).

A token is only ever placed in the ``Authorization`` header of the request to api.github.com. It is
never logged, cached in a payload, or included in an error message.

Answers are cached in memory (bounded, TTL by state) and concurrent lookups of one PR share a
single upstream request. Cache, in-flight and token keys carry the requesting profile, so one
profile's answer (or failure) never masks another's.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import CancelledError, Future, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Optional

from hermes_cli._subprocess_compat import bounded_probe_run
from hermes_platform.resolver import locate_command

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
# ASCII digits only: ``str.isdigit`` also accepts characters ``int`` rejects (``²``).
_NUMBER_RE = re.compile(r"[1-9][0-9]{0,9}")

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
    if not _NUMBER_RE.fullmatch(number_s):
        raise PrPreviewError(400, "invalid pull request number")
    value = int(number_s)
    if value < 1 or value > _MAX_NUMBER:
        raise PrPreviewError(400, "invalid pull request number")
    return owner_s, repo_s, value


# ── token ladder ──────────────────────────────────────────────────────────────────────────────────

_token_lock = threading.Lock()
# Per profile scope: (monotonic_ts, token or None).
_token_cache: dict[tuple[str, str], tuple[float, Optional[str]]] = {}


def _scope_id() -> tuple[str, str]:
    """The requesting profile: its bound secret scope's home and the effective Hermes home."""
    from agent.secret_scope import current_secret_scope_home
    from hermes_constants import get_hermes_home

    return (current_secret_scope_home() or "", str(get_hermes_home()))


def _profile_secret(name: str) -> Optional[str]:
    """A credential of the requesting profile; ``None`` when unset or no scope may answer."""
    from agent.secret_scope import UnscopedSecretError, get_secret

    try:
        return (get_secret(name) or "").strip() or None
    except UnscopedSecretError:
        return None


def _env_token() -> Optional[str]:
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        value = _profile_secret(name)
        if value:
            return value
    return None


def _gh_path() -> Optional[str]:
    found = locate_command("gh").command
    return found[0] if found else None


# ``gh`` reads these from its environment ahead of its config directory. The process environment is
# the launch profile's, so they never reach a ``gh`` child as they are.
_GH_CREDENTIAL_ENV = frozenset(
    {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN", "GH_CONFIG_DIR"}
)


def _gh_env() -> dict[str, str]:
    """The ``gh`` child's environment: the process environment without GitHub credentials or config
    directory, plus the requesting profile's own ``GH_CONFIG_DIR`` when it has one. Tokens the
    profile owns are read by ``_env_token`` before ``gh`` runs, so a routed profile never
    authenticates as the launch profile."""
    env = {key: value for key, value in os.environ.items() if key.upper() not in _GH_CREDENTIAL_ENV}
    config_dir = _profile_secret("GH_CONFIG_DIR")
    if config_dir:
        env["GH_CONFIG_DIR"] = config_dir
    return env


def _read_gh_token() -> Optional[str]:
    gh = _gh_path()
    if not gh:
        return None
    try:
        proc = bounded_probe_run(
            [gh, "auth", "token", "--hostname", "github.com"], timeout=GH_TIMEOUT_S, env=_gh_env()
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not proc or proc.returncode != 0:
        return None
    token = (proc.stdout or "").strip().splitlines()
    return token[0].strip() if token and token[0].strip() else None


def resolve_token() -> Optional[str]:
    """``GH_TOKEN``/``GITHUB_TOKEN``, else a briefly cached ``gh auth token``, else ``None``."""
    env = _env_token()
    if env:
        return env
    scope = _scope_id()
    with _token_lock:
        now = time.monotonic()
        hit = _token_cache.get(scope)
        if hit and now - hit[0] < TOKEN_TTL_S:
            return hit[1]
        token = _read_gh_token()
        _token_cache[scope] = (time.monotonic(), token)
        return token


def _forget_gh_token() -> None:
    with _token_lock:
        _token_cache.pop(_scope_id(), None)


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
    proc = bounded_probe_run([gh, "api", f"repos/{owner}/{repo}/pulls/{number}"], timeout=GH_TIMEOUT_S, env=_gh_env())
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
# Keys: (scope home, Hermes home, owner, repo, number) — see ``_scope_id``.
_CacheKey = tuple[str, str, str, str, int]
_cache: OrderedDict[_CacheKey, tuple[float, Any]] = OrderedDict()
_inflight: dict[_CacheKey, Future] = {}
_clock: Callable[[], float] = time.monotonic


def _ttl_for(payload: dict) -> float:
    return TTL_SETTLED_S if payload.get("state") in ("merged", "closed") else TTL_ACTIVE_S


def _store(key: _CacheKey, value: Any, ttl: float) -> None:
    with _cache_lock:
        _cache[key] = (_clock() + ttl, value)
        _cache.move_to_end(key)
        while len(_cache) > CACHE_MAX_ENTRIES:
            _cache.popitem(last=False)


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()
        _inflight.clear()
    with _token_lock:
        _token_cache.clear()


def get_pr_preview(owner: Any, repo: Any, number: Any) -> dict:
    """Validated, cached, coalesced PR preview for the requesting profile (run it inside that
    profile's scope). Raises ``PrPreviewError`` on failure."""
    owner_s, repo_s, num = validate_pr_ref(owner, repo, number)
    key = (*_scope_id(), owner_s.lower(), repo_s.lower(), num)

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
