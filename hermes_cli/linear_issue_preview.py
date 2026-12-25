"""Linear issue previews for chat links (``GET /api/linear/issue``).

The desktop shortens a Linear issue URL in chat to its identifier (``HADESK-455``) and shows the
issue's live state next to it, plus a hover card with the title, team, assignee, labels and an
excerpt. This module answers one lookup for that: a validated workspace + identifier in, a small
normalized payload out.

Credentials, in order, inside the requesting profile's secret scope:

1. the profile's ``LINEAR_API_KEY`` (``get_secret``, so the route's profile scope decides; another
   profile's launch environment never answers), sent straight to Linear's GraphQL API;
2. the hosted Linear connector (Nous tool gateway), only when this profile holds a Nous identity
   and connectors are available, so a local-only profile fails fast with no network call. It also
   answers when the API key is rejected or belongs to another workspace.

A key or bearer token only ever travels in the ``Authorization`` header of its own request. It is
never logged, cached in a payload, or included in an error message.

Linear resolves ``issue(id: "KEY-123")`` inside the credential's own organization, so every answer
carries ``organization.urlKey`` and an issue of another workspace never decorates a link to this
one.

Answers are cached in memory (bounded, TTL by state) and concurrent lookups of one issue share a
single upstream request. Cache, in-flight and budget keys carry the requesting profile, so one
profile's answer (or failure) never masks another's. Previews spend a small token-bucket budget per
profile and credential path; Linear's rate-limit answers and a nearly spent quota start a cooldown,
during which a lookup answers with the last (expired) preview when there is one, else ``429``.
"""

from __future__ import annotations

import email.utils
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import CancelledError, Future, TimeoutError as FuturesTimeoutError
from typing import Any, Callable, Optional

from hermes_cli.github_pr_preview import body_excerpt

logger = logging.getLogger(__name__)

API_URL = "https://api.linear.app/graphql"
USER_AGENT = "hermes-agent-linear-preview"
REQUEST_TIMEOUT_S = 8.0
# A coalesced lookup waits for its leader: a direct call, then at most one connector execute
# (60 s with one retry) on the fallback path.
INFLIGHT_WAIT_S = 150.0

CONNECTOR = "linear"
CONNECTOR_TOOL = "RUN_QUERY_OR_MUTATION"
CONNECTOR_TOOL_NAME = f"connectors__{CONNECTOR}__{CONNECTOR_TOOL}"

_ISSUE_QUERY = (
    "query LinearIssuePreview($id: String!) { organization { urlKey } issue(id: $id) { identifier "
    "title description url priority priorityLabel updatedAt state { name type color } "
    "assignee { name displayName } team { key name } project { name } "
    "labels(first: 4) { nodes { name color } } } }"
)

# Workspace URL keys and issue identifiers as they appear in https://linear.app/<ws>/issue/<KEY-N>.
_WORKSPACE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{0,9}-[1-9][0-9]{0,9}$")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})$")
_URL_PREFIX = "https://linear.app/"

STATE_TYPES = frozenset({"triage", "backlog", "unstarted", "started", "completed", "canceled"})
_SETTLED_STATES = frozenset({"completed", "canceled"})
PRIORITY_LABELS = {0: "No priority", 1: "Urgent", 2: "High", 3: "Medium", 4: "Low"}
MAX_LABELS = 3

# TTLs (seconds). Open issues move; completed/canceled ones settle. Failures retry soon, and an
# unconfigured or disconnected Linear retries soon too, so connecting it takes effect quickly.
TTL_ACTIVE_S = 300.0
TTL_SETTLED_S = 1800.0
TTL_ERROR_S = 60.0
TTL_NOT_FOUND_S = 600.0
CACHE_MAX_ENTRIES = 256

# Upstream budget (token bucket per profile and credential path): (burst, refill per second).
BUDGET_AUTH = (30.0, 10.0 / 60.0)
COOLDOWN_MIN_S = 60.0
COOLDOWN_MAX_S = 3600.0
# Stop going upstream once a successful answer leaves less than this share of the limit.
RESERVE_FRACTION = 0.10

RATE_LIMITED_DETAIL = "Linear rate limit reached"
NOT_FOUND_DETAIL = "issue not found or not accessible"
NOT_CONNECTED_DETAIL = "Linear is not connected"
UNAVAILABLE_DETAIL = "Linear is unavailable"

# Connector execute codes that mean "this profile cannot reach Linear through the gateway".
_DISCONNECTED_CODES = frozenset(
    {
        "CONNECTION_REQUIRED",
        "CONNECTION_EXPIRED",
        "TOOL_NOT_ALLOWED",
        "ACCESS_REQUIRED",
        "ALIAS_REQUIRED",
        "ALIAS_UNKNOWN",
        "TOOL_NOT_FOUND",
    }
)

# ``_UpstreamError.reason`` values.
_UNCONFIGURED = "unconfigured"  # no credential, rejected credential, or disconnected connector
_MISMATCH = "mismatch"  # the credential's organization is another workspace
_AMBIGUOUS = "ambiguous"  # not found, and the answer did not name the organization


class LinearPreviewError(Exception):
    """A lookup failure with the HTTP status the route should answer with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class _UpstreamError(Exception):
    """A failed upstream call. ``cooldown_s`` is set when Linear rate-limited it: how long to stay
    away (``0`` when an existing cooldown already covers it)."""

    def __init__(self, status: int, cooldown_s: Optional[float] = None, *, reason: str = ""):
        super().__init__(f"Linear answered {status}")
        self.status = status
        self.reason = reason
        if cooldown_s is None and status == 429:
            cooldown_s = COOLDOWN_MIN_S
        self.cooldown_s = cooldown_s

    @property
    def rate_limited(self) -> bool:
        return self.cooldown_s is not None

    @property
    def wrong_credentials(self) -> bool:
        """The credential, not the issue, is the problem: another credential may still answer."""
        if self.rate_limited:
            return False
        return self.status in (401, 403) or self.reason in (_MISMATCH, _AMBIGUOUS)


def validate_issue_ref(workspace: Any, identifier: Any) -> tuple[str, str]:
    """Return a checked ``(workspace, IDENTIFIER)`` or raise ``LinearPreviewError(400)``."""
    workspace_s = str(workspace or "").strip()
    identifier_s = str(identifier or "").strip()
    if not _WORKSPACE_RE.match(workspace_s):
        raise LinearPreviewError(400, "invalid workspace")
    if not _IDENTIFIER_RE.match(identifier_s):
        raise LinearPreviewError(400, "invalid issue identifier")
    return workspace_s, identifier_s.upper()


# ── profile scope + credentials ───────────────────────────────────────────────────────────────────


def _scope_id() -> tuple[str, str]:
    """The requesting profile: its bound secret scope's home and the effective Hermes home."""
    from agent.secret_scope import current_secret_scope_home
    from hermes_constants import get_hermes_home

    return (current_secret_scope_home() or "", str(get_hermes_home()))


def _api_key() -> Optional[str]:
    """The requesting profile's ``LINEAR_API_KEY``; ``None`` when unset or no scope may answer."""
    from agent.secret_scope import UnscopedSecretError, get_secret

    try:
        return (get_secret("LINEAR_API_KEY") or "").strip() or None
    except UnscopedSecretError:
        return None


def _connector_ready() -> bool:
    """Whether the hosted Linear connector may be asked: a Nous identity is held and connectors
    are available. Cheapest checks first; none of them creates an identity."""
    try:
        from tools.connectors.gateway.config import connectors_available, guest_identity_pending
        from tools.managed_tool_gateway import peek_nous_access_token

        if not peek_nous_access_token() or guest_identity_pending():
            return False
        return bool(connectors_available())
    except Exception:
        logger.debug("Linear connector availability check failed", exc_info=True)
        return False


# ── upstream budget + rate limits ─────────────────────────────────────────────────────────────────

_budget_lock = threading.Lock()
# Per budget key (path, scope home, Hermes home): [tokens left, clock of the last refill].
_buckets: dict[tuple[str, ...], list[float]] = {}
# Per budget key: clock time until which nothing goes upstream.
_cooldowns: dict[tuple[str, ...], float] = {}
_wall: Callable[[], float] = time.time


def _budget_key(path: str) -> tuple[str, ...]:
    return (path, *_scope_id())


def _start_cooldown(key: tuple[str, ...], seconds: float) -> None:
    if seconds <= 0:
        return
    with _budget_lock:
        until = _clock() + seconds
        if until > _cooldowns.get(key, 0.0):
            _cooldowns[key] = until


def _admit(key: tuple[str, ...]) -> bool:
    """Charge one upstream lookup to ``key``; ``False`` while cooling down or over budget."""
    burst, per_s = BUDGET_AUTH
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
    """Seconds until ``X-RateLimit-Requests-Reset``, clamped. Linear sends epoch milliseconds."""
    reset = _number(_header(headers, "X-RateLimit-Requests-Reset"))
    if reset is None:
        return COOLDOWN_MIN_S
    if reset > 1e12:
        reset /= 1000.0
    return _clamp_cooldown(reset - _wall())


def _retry_delay(headers: Any) -> float:
    """``Retry-After`` (seconds or an HTTP date), else the reset delay; clamped."""
    retry_after = _header(headers, "Retry-After")
    if retry_after is None:
        return _reset_delay(headers)
    seconds = _number(retry_after)
    if seconds is None:
        try:
            seconds = email.utils.parsedate_to_datetime(retry_after).timestamp() - _wall()
        except (TypeError, ValueError, IndexError, OverflowError):
            return _reset_delay(headers)
    return _clamp_cooldown(seconds)


def _reserve_cooldown(headers: Any) -> Optional[float]:
    """A cooldown once a successful answer leaves less than ``RESERVE_FRACTION`` of the limit."""
    remaining = _number(_header(headers, "X-RateLimit-Requests-Remaining"))
    limit = _number(_header(headers, "X-RateLimit-Requests-Limit"))
    if remaining is None or not limit or limit <= 0:
        return None
    return _reset_delay(headers) if remaining < limit * RESERVE_FRACTION else None


def _upstream(key: tuple[str, ...], call: Callable[[], dict]) -> dict:
    """One upstream call; a rate-limited answer starts ``key``'s cooldown."""
    try:
        return call()
    except _UpstreamError as exc:
        if exc.cooldown_s:
            _start_cooldown(key, exc.cooldown_s)
        raise


# ── GraphQL answers ───────────────────────────────────────────────────────────────────────────────


def _error_code(error: dict) -> str:
    extensions = error.get("extensions")
    code = extensions.get("code") if isinstance(extensions, dict) else None
    return str(code or "").upper()


def _error_text(error: dict) -> str:
    extensions = error.get("extensions")
    extra = extensions.get("userPresentableMessage") if isinstance(extensions, dict) else None
    return f"{error.get('message') or ''} {extra or ''}".lower()


def _graphql_error(errors: Any, headers: Any = None) -> _UpstreamError:
    """The upstream error a GraphQL ``errors`` list stands for."""
    found = [e for e in errors if isinstance(e, dict)] if isinstance(errors, list) else []
    codes = {_error_code(e) for e in found}
    text = " ".join(_error_text(e) for e in found)
    if "RATELIMITED" in codes or "rate limit" in text:
        return _UpstreamError(429, _retry_delay(headers))
    if "AUTHENTICATION_ERROR" in codes or "authentication" in text:
        return _UpstreamError(401)
    if "FORBIDDEN" in codes:
        return _UpstreamError(403)
    if "not found" in text or "could not find" in text:
        return _UpstreamError(404, reason=_AMBIGUOUS)
    return _UpstreamError(0)


def _graphql_data(body: Any, headers: Any = None) -> dict:
    """The ``data`` object of a GraphQL answer that names an issue or organization; raises for
    an answer that carries only errors."""
    data = body.get("data") if isinstance(body, dict) else None
    if isinstance(data, dict) and (data.get("issue") or data.get("organization")):
        return data
    errors = body.get("errors") if isinstance(body, dict) else None
    if errors:
        raise _graphql_error(errors, headers)
    if isinstance(data, dict):
        return data
    raise _UpstreamError(0)


def _checked(data: dict, workspace: str) -> dict:
    """``data`` when its issue belongs to ``workspace``; a 404 otherwise. An answer that does not
    name its organization fails closed: its issue can't be proven to belong to ``workspace``."""
    org = data.get("organization")
    url_key = str(org.get("urlKey") or "").strip() if isinstance(org, dict) else ""
    if url_key and url_key.lower() != workspace.lower():
        raise _UpstreamError(404, reason=_MISMATCH)
    if not url_key:
        raise _UpstreamError(404, reason=_AMBIGUOUS)
    issue = data.get("issue")
    if not isinstance(issue, dict) or not issue.get("identifier"):
        raise _UpstreamError(404)
    return data


# ── direct API (LINEAR_API_KEY) ───────────────────────────────────────────────────────────────────


def _auth_header(key: str) -> str:
    """Linear personal API keys go bare; an OAuth value already prefixed ``Bearer `` stays as is."""
    return key.strip()


def _http_error(exc: urllib.error.HTTPError) -> _UpstreamError:
    """Linear reports GraphQL failures (rate limits, auth) as ``400`` with an ``errors`` list."""
    if exc.code == 429:
        return _UpstreamError(429, _retry_delay(exc.headers))
    try:
        body = json.loads(exc.read(65536).decode("utf-8"))
    except (OSError, ValueError, AttributeError):
        body = None
    errors = body.get("errors") if isinstance(body, dict) else None
    if errors:
        found = _graphql_error(errors, exc.headers)
        if found.rate_limited or found.status:
            return found
    return _UpstreamError(exc.code if exc.code in (401, 403) else max(exc.code, 500))


def _api_fetch(identifier: str, key: str) -> dict:
    payload = json.dumps({"query": _ISSUE_QUERY, "variables": {"id": identifier}}).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
        "Authorization": _auth_header(key),
    }
    request = urllib.request.Request(API_URL, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            reserve = _reserve_cooldown(response.headers)
            if reserve is not None:
                _start_cooldown(_budget_key("key"), reserve)
            return _graphql_data(json.loads(response.read().decode("utf-8")), response.headers)
    except urllib.error.HTTPError as exc:
        raise _http_error(exc) from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        raise _UpstreamError(0) from None


# ── hosted connector ──────────────────────────────────────────────────────────────────────────────

_MAX_ENVELOPE_DEPTH = 4


def _maybe_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return None


def _envelope_errors(envelope: dict) -> list[dict]:
    errors = envelope.get("errors")
    found = [e for e in errors if isinstance(e, dict)] if isinstance(errors, list) else []
    message = envelope.get("error")
    if isinstance(message, dict):
        found.append(message)
    elif isinstance(message, str) and message:
        found.append({"message": message})
    return found


def _graphql_body(value: Any) -> dict:
    """A GraphQL-shaped ``{"data", "errors"}`` from a connector result: the nested vendor envelope
    (``{"data": {"data": {...}, "errors"}, "successful"}``) or a direct GraphQL envelope."""
    errors: list[dict] = []
    for _ in range(_MAX_ENVELOPE_DEPTH):
        value = _maybe_json(value)
        if not isinstance(value, dict):
            break
        if "issue" in value or "organization" in value:
            return {"data": value, "errors": errors}
        errors.extend(_envelope_errors(value))
        value = value.get("data")
    return {"data": None, "errors": errors}


def _connector_execute(identifier: str) -> list:
    """Execute the query under the vendor's wire slug (``LINEAR_RUN_QUERY_OR_MUTATION``), as the
    agent's connector dispatch does; the literal tool name is retried only on a confirmed
    ``TOOL_NOT_FOUND``."""
    from tools.connectors.gateway.client import ConnectorClient
    from tools.connectors.gateway.merge import PlannedCall
    from tools.connectors.gateway.names import vendor_slug_candidates

    client = ConnectorClient()
    results: list = []
    for slug in dict.fromkeys(vendor_slug_candidates(CONNECTOR, CONNECTOR_TOOL)):
        call = PlannedCall(
            position=0,
            name=CONNECTOR_TOOL_NAME,
            connector=CONNECTOR,
            tool=slug,
            arguments={"query_or_mutation": _ISSUE_QUERY, "variables": {"id": identifier}},
        )
        results = client.execute([call])
        entry = results[0] if results else None
        error = entry.get("error") if isinstance(entry, dict) else None
        if not (isinstance(error, dict) and error.get("code") == "TOOL_NOT_FOUND"):
            return results
    return results


def _gateway_error(exc: Exception) -> _UpstreamError:
    from tools.connectors.gateway.errors import GatewayAuthError, GatewayUnavailable, RateLimited

    if isinstance(exc, RateLimited):
        return _UpstreamError(429, _clamp_cooldown(float(exc.retry_after or 0.0)))
    if isinstance(exc, (GatewayAuthError, GatewayUnavailable)):
        return _UpstreamError(404, reason=_UNCONFIGURED)
    return _UpstreamError(0)


def _call_error(error: Any) -> _UpstreamError:
    error = error if isinstance(error, dict) else {}
    code = str(error.get("code") or "")
    if code in _DISCONNECTED_CODES:
        return _UpstreamError(404, reason=_UNCONFIGURED)
    if code == "PROVIDER_RATE_LIMITED":
        return _UpstreamError(429)
    if "not found" in str(error.get("message") or "").lower():
        return _UpstreamError(404)
    return _UpstreamError(0)


def _connector_fetch(identifier: str) -> dict:
    import requests

    from tools.connectors.gateway.errors import ToolGatewayError

    try:
        results = _connector_execute(identifier)
    except (ToolGatewayError, requests.RequestException, OSError, ValueError) as exc:
        raise _gateway_error(exc) from None
    entry = results[0] if results else None
    if not isinstance(entry, dict):
        raise _UpstreamError(0)
    if entry.get("error"):
        raise _call_error(entry["error"])
    return _graphql_data(_graphql_body(entry.get("data")))


# ── credential ladder ─────────────────────────────────────────────────────────────────────────────


def _via(path: str, call: Callable[[], dict], workspace: str) -> dict:
    key = _budget_key(path)
    if not _admit(key):
        raise _UpstreamError(429, 0.0)
    return _checked(_upstream(key, call), workspace)


def _fetch_raw(workspace: str, identifier: str) -> dict:
    """One lookup. The profile's API key first; the hosted connector when there is no key, or the
    key was rejected or belongs to another workspace. Rate limits and outages never fan out."""
    key = _api_key()
    if key:
        try:
            return _via("key", lambda: _api_fetch(identifier, key), workspace)
        except _UpstreamError as exc:
            if not exc.wrong_credentials or not _connector_ready():
                raise
    elif not _connector_ready():
        raise _UpstreamError(404, reason=_UNCONFIGURED)
    return _via("connector", lambda: _connector_fetch(identifier), workspace)


# ── normalization ─────────────────────────────────────────────────────────────────────────────────


def _dict_at(source: dict, key: str) -> dict:
    value = source.get(key)
    return value if isinstance(value, dict) else {}


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _color(value: Any) -> str:
    text = _text(value)
    return text if _HEX_COLOR_RE.match(text) else ""


def _priority(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return min(4, max(0, int(value)))


def _labels(issue: dict) -> list[dict]:
    nodes = _dict_at(issue, "labels").get("nodes")
    labels = []
    for node in nodes if isinstance(nodes, list) else []:
        name = _text(node.get("name")) if isinstance(node, dict) else ""
        if name:
            labels.append({"name": name, "color": _color(node.get("color"))})
    return labels[:MAX_LABELS]


def _issue_url(issue: dict, workspace: str, identifier: str) -> str:
    url = _text(issue.get("url"))
    return url if url.startswith(_URL_PREFIX) else f"{_URL_PREFIX}{workspace}/issue/{identifier}"


def _canonical_identifier(issue: dict, identifier: str) -> str:
    """Linear's own identifier (an issue that moved teams answers under its new key)."""
    found = _text(issue.get("identifier")).upper()
    return found if _IDENTIFIER_RE.match(found) else identifier


def _state(issue: dict) -> tuple[str, str, str]:
    state = _dict_at(issue, "state")
    state_type = _text(state.get("type")).lower()
    return _text(state.get("name")), state_type if state_type in STATE_TYPES else "unstarted", _color(state.get("color"))


def _person(issue: dict) -> str:
    assignee = _dict_at(issue, "assignee")
    return _text(assignee.get("name")) or _text(assignee.get("displayName"))


def normalize_issue(workspace: str, identifier: str, data: dict) -> dict:
    issue = _dict_at(data, "issue")
    canonical_workspace = _text(_dict_at(data, "organization").get("urlKey")) or workspace.lower()
    canonical_identifier = _canonical_identifier(issue, identifier)
    state_name, state_type, state_color = _state(issue)
    priority = _priority(issue.get("priority"))
    team = _dict_at(issue, "team")
    return {
        "workspace": canonical_workspace,
        "identifier": canonical_identifier,
        "title": _text(issue.get("title")),
        "stateName": state_name,
        "stateType": state_type,
        "stateColor": state_color,
        "priority": priority,
        "priorityLabel": _text(issue.get("priorityLabel")) or PRIORITY_LABELS[priority],
        "assignee": _person(issue),
        "teamKey": _text(team.get("key")),
        "teamName": _text(team.get("name")),
        "projectName": _text(_dict_at(issue, "project").get("name")),
        "labels": _labels(issue),
        "bodyExcerpt": body_excerpt(issue.get("description")),
        "url": _issue_url(issue, canonical_workspace, canonical_identifier),
        "updatedAt": _text(issue.get("updatedAt")),
    }


def _error_for(exc: _UpstreamError) -> tuple[LinearPreviewError, Optional[float]]:
    """The route's answer for ``exc`` and how long to cache it (``None``: never cached)."""
    if exc.rate_limited:
        return LinearPreviewError(429, RATE_LIMITED_DETAIL), None
    if exc.reason == _UNCONFIGURED or exc.status in (401, 403):
        return LinearPreviewError(404, NOT_CONNECTED_DETAIL), TTL_ERROR_S
    if exc.status == 404:
        return LinearPreviewError(404, NOT_FOUND_DETAIL), TTL_NOT_FOUND_S
    return LinearPreviewError(502, UNAVAILABLE_DETAIL), TTL_ERROR_S


# ── cache + coalescing ────────────────────────────────────────────────────────────────────────────

_cache_lock = threading.Lock()
# Keys: (scope home, Hermes home, workspace, identifier) — see ``_scope_id``.
_CacheKey = tuple[str, str, str, str]
_cache: OrderedDict[_CacheKey, tuple[float, Any]] = OrderedDict()
_inflight: dict[_CacheKey, Future] = {}
_clock: Callable[[], float] = time.monotonic


def _ttl_for(payload: dict) -> float:
    return TTL_SETTLED_S if payload.get("stateType") in _SETTLED_STATES else TTL_ACTIVE_S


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
    with _budget_lock:
        _buckets.clear()
        _cooldowns.clear()


def _answer(value: Any) -> dict:
    if isinstance(value, LinearPreviewError):
        raise value
    return dict(value)


def _claim(key: _CacheKey) -> tuple[Optional[dict], Optional[dict], Future, bool]:
    """``(fresh hit, expired preview, in-flight future, leader?)`` for ``key``."""
    with _cache_lock:
        hit = _cache.get(key)
        if hit and hit[0] > _clock():
            _cache.move_to_end(key)
            return {"value": hit[1]}, None, Future(), False
        # An expired preview stays cached: it answers while Linear is out of budget or cooling down.
        expired = dict(hit[1]) if hit and isinstance(hit[1], dict) else None
        pending = _inflight.get(key)
        if pending is not None:
            return None, expired, pending, False
        pending = Future()
        _inflight[key] = pending
        return None, expired, pending, True


def _resolve(key: _CacheKey, workspace: str, identifier: str, expired: Optional[dict]) -> Any:
    """The leader's lookup: a payload, or the ``LinearPreviewError`` to answer with."""
    try:
        payload = normalize_issue(workspace, identifier, _fetch_raw(workspace, identifier))
        _store(key, payload, _ttl_for(payload))
        return payload
    except _UpstreamError as exc:
        error, ttl = _error_for(exc)
        if ttl is None:
            # Never cached: the next lookup after the cooldown or refill goes upstream again.
            return expired if expired is not None else error
        _store(key, error, ttl)
        return error
    except Exception:
        logger.exception("Unexpected error resolving Linear issue preview for %s/%s", workspace, identifier)
        error = LinearPreviewError(502, UNAVAILABLE_DETAIL)
        _store(key, error, TTL_ERROR_S)
        return error


def get_issue_preview(workspace: Any, identifier: Any) -> dict:
    """Validated, cached, coalesced Linear issue preview for the requesting profile (run it inside
    that profile's scope). Raises ``LinearPreviewError`` on failure."""
    workspace_s, identifier_s = validate_issue_ref(workspace, identifier)
    key = (*_scope_id(), workspace_s.lower(), identifier_s)
    hit, expired, pending, leader = _claim(key)
    if hit is not None:
        return _answer(hit["value"])
    if not leader:
        try:
            return _answer(pending.result(timeout=INFLIGHT_WAIT_S))
        except (FuturesTimeoutError, CancelledError):
            raise LinearPreviewError(502, UNAVAILABLE_DETAIL) from None
    outcome: Any = LinearPreviewError(502, UNAVAILABLE_DETAIL)
    try:
        outcome = _resolve(key, workspace_s, identifier_s, expired)
    finally:
        with _cache_lock:
            if _inflight.get(key) is pending:
                _inflight.pop(key, None)
        pending.set_result(outcome)
    return _answer(outcome)
