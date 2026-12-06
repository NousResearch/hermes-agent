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

Previews are a convenience, so they spend only a small share of the user's GitHub quota and leave
the rest for real ``gh`` and agent work:

* a token bucket is charged once per lookup that actually goes upstream (cache hits and coalesced
  lookups are free): per profile scope when a token is in use, one process-wide bucket otherwise
  (GitHub's unauthenticated limit is per address);
* GitHub's rate-limit answers (``429``, or ``403`` with ``Retry-After`` /
  ``X-RateLimit-Remaining: 0``) and a successful answer that leaves less than 10% of the limit
  start a cooldown with no upstream calls until GitHub's reset;
* over budget or cooling down, a lookup answers with the last (expired) preview when there is
  one, else ``429``, and neither outcome is cached.
"""

from __future__ import annotations

import email.utils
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
# A PR that does not exist (or these credentials cannot see) rarely appears within minutes.
TTL_NOT_FOUND_S = 600.0
TOKEN_TTL_S = 300.0
CACHE_MAX_ENTRIES = 256
EXCERPT_MAX_CHARS = 280
# A 280-char excerpt never needs to scan a 64 KB PR body; capping the input also prevents
# pathological markup from spinning a worker thread.
EXCERPT_RAW_MAX_CHARS = 8192


class PrPreviewError(Exception):
    """A lookup failure with the HTTP status the route should answer with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


# Upstream budget (token buckets): (burst, refill per second).
BUDGET_AUTH = (30.0, 10.0 / 60.0)  # at most 600/h of an authenticated 5,000/h
BUDGET_ANON = (10.0, 1.0 / 120.0)  # at most 30/h of the unauthenticated 60/h per address
# A rate-limit cooldown lasts until GitHub's reset, within these bounds.
COOLDOWN_MIN_S = 60.0
COOLDOWN_MAX_S = 3600.0
# Stop going upstream once a successful answer leaves less than this share of the limit.
RESERVE_FRACTION = 0.10
RATE_LIMITED_DETAIL = "GitHub rate limit reached"


class _UpstreamError(Exception):
    """A failed upstream call. ``cooldown_s`` is set when GitHub rate-limited it: how long to stay
    away (``0`` when an existing cooldown already covers it)."""

    def __init__(self, status: int, cooldown_s: Optional[float] = None):
        super().__init__(f"GitHub answered {status}")
        self.status = status
        if cooldown_s is None and status == 429:
            cooldown_s = COOLDOWN_MIN_S
        self.cooldown_s = cooldown_s

    @property
    def rate_limited(self) -> bool:
        return self.cooldown_s is not None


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
# Per profile scope: the ``gh auth token`` probe in flight, shared by concurrent lookups.
_token_inflight: dict[tuple[str, str], Future] = {}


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
    {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN", "GH_CONFIG_DIR", "GH_HOST"}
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
    # The lock guards only the dictionaries: ``gh auth token`` (up to ``GH_TIMEOUT_S``) runs outside
    # it, so one profile's slow probe never parks another profile's lookup. Concurrent lookups of
    # one profile share a single probe.
    with _token_lock:
        hit = _token_cache.get(scope)
        if hit and time.monotonic() - hit[0] < TOKEN_TTL_S:
            return hit[1]
        pending = _token_inflight.get(scope)
        leader = pending is None
        if leader:
            pending = Future()
            _token_inflight[scope] = pending

    if not leader:
        try:
            return pending.result(timeout=GH_TIMEOUT_S * 2)
        except (FuturesTimeoutError, CancelledError):
            return None

    token: Optional[str] = None
    read = False
    try:
        token = _read_gh_token()
        read = True
    finally:
        with _token_lock:
            if _token_inflight.get(scope) is pending:
                _token_inflight.pop(scope, None)
                if read:
                    _token_cache[scope] = (time.monotonic(), token)
        pending.set_result(token)
    return token


def _forget_gh_token() -> None:
    with _token_lock:
        _token_cache.pop(_scope_id(), None)


# ── upstream budget + rate limits ─────────────────────────────────────────────────────────────────

_budget_lock = threading.Lock()
# Per budget key (see ``_budget_key``): [tokens left, clock of the last refill].
_buckets: dict[tuple[str, ...], list[float]] = {}
# Per budget key: clock time until which nothing goes upstream.
_cooldowns: dict[tuple[str, ...], float] = {}
_wall: Callable[[], float] = time.time


def _budget_key(token: Optional[str]) -> tuple[str, ...]:
    """The requesting profile's budget when it authenticates; one shared budget otherwise."""
    return ("auth", *_scope_id()) if token else ("anon",)


def _cooldown_left(key: tuple[str, ...]) -> float:
    with _budget_lock:
        return max(0.0, _cooldowns.get(key, 0.0) - _clock())


def _start_cooldown(key: tuple[str, ...], seconds: float) -> None:
    if seconds <= 0:
        return
    with _budget_lock:
        until = _clock() + seconds
        if until > _cooldowns.get(key, 0.0):
            _cooldowns[key] = until


def _admit(key: tuple[str, ...]) -> bool:
    """Charge one upstream lookup to ``key``; ``False`` while cooling down or over budget."""
    burst, per_s = BUDGET_AUTH if key[0] == "auth" else BUDGET_ANON
    with _budget_lock:
        now = _clock()
        if _cooldowns.get(key, 0.0) > now:
            return False
        tokens, last = _buckets.get(key, [burst, now])
        tokens = min(burst, tokens + max(0.0, now - last) * per_s)
        if tokens < 1.0:
            _buckets[key] = [tokens, now]
            return False
        _buckets[key] = [tokens - 1.0, now]
        return True


def _header(headers: Any, name: str) -> Optional[str]:
    value = headers.get(name) if headers is not None else None
    return str(value).strip() if value is not None else None


def _number(value: Optional[str]) -> Optional[float]:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _clamp_cooldown(seconds: float) -> float:
    return min(COOLDOWN_MAX_S, max(COOLDOWN_MIN_S, seconds))


def _reset_delay(headers: Any) -> float:
    """Seconds until ``X-RateLimit-Reset`` (an epoch), clamped to the cooldown bounds."""
    reset = _number(_header(headers, "X-RateLimit-Reset"))
    return _clamp_cooldown(reset - _wall() if reset is not None else COOLDOWN_MIN_S)


def _retry_delay(headers: Any) -> float:
    """``Retry-After`` (seconds or an HTTP date), else the reset delay; clamped."""
    retry_after = _header(headers, "Retry-After")
    if retry_after is not None:
        seconds = _number(retry_after)
        if seconds is None:
            try:
                seconds = email.utils.parsedate_to_datetime(retry_after).timestamp() - _wall()
            except (TypeError, ValueError, IndexError, OverflowError):
                seconds = None
        if seconds is not None:
            return _clamp_cooldown(seconds)
    return _reset_delay(headers)


def _rate_limit_cooldown(status: int, headers: Any) -> Optional[float]:
    """The cooldown for a rate-limited answer (``429``, or ``403`` with ``Retry-After`` or no
    requests remaining); ``None`` for any other answer."""
    if status == 429:
        return _retry_delay(headers)
    if status == 403 and (
        _header(headers, "Retry-After") is not None or _header(headers, "X-RateLimit-Remaining") == "0"
    ):
        return _retry_delay(headers)
    return None


def _reserve_cooldown(headers: Any) -> Optional[float]:
    """A cooldown once a successful answer leaves less than ``RESERVE_FRACTION`` of the limit."""
    remaining = _number(_header(headers, "X-RateLimit-Remaining"))
    limit = _number(_header(headers, "X-RateLimit-Limit"))
    if remaining is None or not limit or limit <= 0:
        return None
    return _reset_delay(headers) if remaining < limit * RESERVE_FRACTION else None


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
            reserve = _reserve_cooldown(response.headers)
            if reserve is not None:
                _start_cooldown(_budget_key(token), reserve)
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise _UpstreamError(exc.code, _rate_limit_cooldown(exc.code, exc.headers)) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise _UpstreamError(0) from None


def _gh_fetch(owner: str, repo: str, number: int) -> dict:
    gh = _gh_path()
    if not gh:
        raise _UpstreamError(0)
    proc = bounded_probe_run(
        [gh, "api", "--hostname", "github.com", f"repos/{owner}/{repo}/pulls/{number}"],
        timeout=GH_TIMEOUT_S,
        env=_gh_env(),
    )
    if not proc:
        raise _UpstreamError(0)
    if proc.returncode != 0:
        err = (proc.stderr or "") + (proc.stdout or "")
        if "HTTP 429" in err or "rate limit" in err.lower():
            raise _UpstreamError(429)
        if "HTTP 404" in err or "Not Found" in err:
            raise _UpstreamError(404)
        raise _UpstreamError(0)
    try:
        return json.loads(proc.stdout or "")
    except ValueError:
        raise _UpstreamError(0) from None


def _denied(exc: _UpstreamError) -> bool:
    """A ``403`` that is a permission answer, not a rate limit."""
    return exc.status == 403 and not exc.rate_limited


def _upstream(key: tuple[str, ...], call: Callable[[], dict]) -> dict:
    """One upstream call; a rate-limited answer starts ``key``'s cooldown."""
    try:
        return call()
    except _UpstreamError as exc:
        if exc.cooldown_s:
            _start_cooldown(key, exc.cooldown_s)
        raise


def _fetch_raw(owner: str, repo: str, number: int, token: Optional[str]) -> dict:
    """One lookup, normally one upstream call. A second only follows an answer that says the
    credentials were the problem: the token was rejected (``401``) or denied (``403``) → retry
    unauthenticated; no token and unauthenticated REST cannot see it (``404``/``403``) → ``gh api``,
    whose own credential store may reach a private repository. Rate limits, ``5xx`` and network
    failures never fan out."""
    if token:
        try:
            return _upstream(_budget_key(token), lambda: _rest_fetch(owner, repo, number, token))
        except _UpstreamError as exc:
            if exc.status == 401 and not _env_token():
                # A revoked gh token: forget it so the next lookup re-reads `gh auth token`.
                _forget_gh_token()
            if exc.status != 401 and not _denied(exc):
                raise
            # 401/denied: a public repository may still answer without the token.
    anon = _budget_key(None)
    if token:
        # Admitted under the auth bucket above; falling back to unauthenticated REST must still
        # stay inside the shared IP budget (and its cooldown).
        if not _admit(anon):
            raise _UpstreamError(429, 0.0)
    elif _cooldown_left(anon) > 0:
        raise _UpstreamError(429, 0.0)
    try:
        return _upstream(anon, lambda: _rest_fetch(owner, repo, number, None))
    except _UpstreamError as exc:
        if not token and _gh_path() and (exc.status == 404 or _denied(exc)):
            return _upstream(anon, lambda: _gh_fetch(owner, repo, number))
        raise


# ── normalization ─────────────────────────────────────────────────────────────────────────────────

# Bounded quantifiers prevent quadratic backtracking on unclosed brackets/tags.
_IMAGE_RE = re.compile(r"!\[[^\]\n]{0,256}\]\([^)\s]{0,512}\)")
_LINK_RE = re.compile(r"\[([^\]\n]{1,256})\]\([^)\s]{0,512}\)")
_TAG_RE = re.compile(r"</?[A-Za-z][^>]{0,256}>")
# Section headings ("## Summary") say nothing about the change itself: drop the whole line.
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}(?:\s.*)?$", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|`)")
_WS_RE = re.compile(r"\s+")


def _strip_html_comments(text: str) -> str:
    """Linear-time ``<!-- ... -->`` removal; drops any trailing unclosed opener."""
    out: list[str] = []
    pos = 0
    while True:
        start = text.find("<!--", pos)
        if start < 0:
            out.append(text[pos:])
            return "".join(out)
        end = text.find("-->", start + 4)
        if end < 0:
            out.append(text[pos:start])
            return "".join(out)
        out.append(text[pos:start])
        out.append(" ")
        pos = end + 3


def body_excerpt(body: Any, limit: int = EXCERPT_MAX_CHARS) -> str:
    """A short plain-text excerpt of a PR description (markup stripped, whitespace collapsed)."""
    if not isinstance(body, str) or not body.strip():
        return ""
    text = _strip_html_comments(body[:EXCERPT_RAW_MAX_CHARS])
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
    if exc.rate_limited:
        return PrPreviewError(429, RATE_LIMITED_DETAIL)
    if exc.status in (401, 403, 404):
        # GitHub answers 404 for a private repository the credentials cannot see.
        return PrPreviewError(404, "pull request not found or not accessible")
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
        _token_inflight.clear()
    with _budget_lock:
        _buckets.clear()
        _cooldowns.clear()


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
        # An expired preview stays cached: it answers while GitHub is out of budget or cooling down.
        expired = dict(hit[1]) if hit and isinstance(hit[1], dict) else None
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
            token = resolve_token()
            if not _admit(_budget_key(token)):
                raise _UpstreamError(429, 0.0)
            payload = normalize_pr(owner_s, repo_s, num, _fetch_raw(owner_s, repo_s, num, token))
            outcome: Any = payload
            _store(key, payload, _ttl_for(payload))
        except _UpstreamError as exc:
            if exc.rate_limited:
                # Never cached: the next lookup after the cooldown or refill goes upstream again.
                outcome = expired if expired is not None else _error_for(exc)
            else:
                outcome = _error_for(exc)
                _store(key, outcome, TTL_NOT_FOUND_S if exc.status == 404 else TTL_ERROR_S)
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
