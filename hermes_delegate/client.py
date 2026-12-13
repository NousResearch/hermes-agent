"""A2A v1.0 JSON-RPC client for the ``hermes-delegate`` MCP server.

Wire shapes mirror the server side in ``plugins/platforms/a2a/protocol.py`` (Task, Message, Parts,
states, error codes) and the outbound client conventions in ``plugins/platforms/a2a/tools.py``
(``supportedInterfaces`` JSON-RPC interface selection, ``SendMessageResponse`` unwrapping). The
helpers are re-implemented here with the stdlib only, on purpose: ``plugins.platforms.a2a`` imports
the gateway, and this process is a standalone stdio server that must not pull the gateway into its
address space.

The server contract this client is written against (frozen with the A2A delegation-session work):

* **Discovery** — an authenticated ``GET /`` on the gateway root answers
  ``served_agents: [{slug, name, url, tenant, profile, local, description, capabilities}]``. There
  is no ``agents`` member on the Agent Card and no extended card.
* **Sessions** — ``Message.metadata.hermes = {"mode": "ephemeral"|"continual", "requestId": str}``
  on the way in (``requestId`` is the idempotency key: a repeat within 24h returns the existing
  task instead of running again) and ``Task.metadata.hermes = {"mode", "expiresAt", "ephemeral"}``
  on the way back, which is where the caller reads the session's real mode and expiry from.
* **Non-blocking sends** (``configuration.blocking=false``) so a tool call can return a task id and
  let the model poll. Both spellings of the flag are sent, because that rename is the one thing the
  older server spelling and the frozen contract disagree about.
* **A reply to an input-required task is addressed by ``contextId``** and the server mints a new
  task id for it.

Three rules are enforced here rather than trusted from the peer, because the bearer token rides on
every request: an agent URL is only followed when it is on the configured origin (or explicitly
allow-listed), redirects are never followed, and an HTTP round-trip never outlives the tool call's
budget.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

logger = logging.getLogger("hermes_delegate")

#: ``A2A_PORT``'s default in ``plugins/platforms/a2a/adapter.py`` (``_DEFAULT_PORT``).
DEFAULT_PORT = 9900
DEFAULT_URL = f"http://127.0.0.1:{DEFAULT_PORT}"
PROTOCOL_VERSION = "1.0"

STATE_SUBMITTED = "TASK_STATE_SUBMITTED"
STATE_WORKING = "TASK_STATE_WORKING"
STATE_INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED"
STATE_COMPLETED = "TASK_STATE_COMPLETED"
STATE_FAILED = "TASK_STATE_FAILED"
STATE_CANCELED = "TASK_STATE_CANCELED"
STATE_REJECTED = "TASK_STATE_REJECTED"
TERMINAL_STATES = frozenset({STATE_COMPLETED, STATE_FAILED, STATE_CANCELED, STATE_REJECTED})
#: States a caller stops waiting on: terminal, plus input-required (the agent is asking us a
#: question, so nothing will change until the model answers).
SETTLED_STATES = TERMINAL_STATES | {STATE_INPUT_REQUIRED}

ROLE_USER = "ROLE_USER"

#: A2A error code for "no such task / context". The session work reuses it for a reused, closed
#: or foreign ``contextId``; stock A2A uses it for an unknown task id. Callers pass ``missing=``
#: so the message names the thing the caller actually lost.
ERR_TASK_OR_CONTEXT_NOT_FOUND = -32001
ERR_METHOD_NOT_FOUND = -32601
#: The plugin's own code for a refusal, not a stock A2A one: ``protocol.ERR_RATE_LIMITED`` in
#: ``plugins/platforms/a2a/protocol.py``. A per-peer *session cap* refusal answers with it and the
#: message "session limit reached" (it used to be -32001 before the session work landed).
ERR_RATE_LIMITED = -32051

#: ADR-002's read-only memory lookup. Served on every granted route and scoped by ``params.agents``
#: (the route a call arrives on does not scope it), so this client always sends it to the resolved
#: route and lets the ``agents`` argument decide what is searched.
MEMORY_SEARCH_METHOD = "hermes.memory.search"

#: Longest a single tool call may block, in seconds: it has to stay inside the ~60s default
#: timeout of MCP clients. Every HTTP round-trip and the poll loop share this one deadline.
MAX_TOOL_SECONDS = 55.0
#: Longest a caller may ask to *wait* for one task, in seconds (the tool call's own budget, minus
#: the margin the enclosing call needs to serialise its answer).
MAX_WAIT_SECONDS = 50
DEFAULT_WAIT_SECONDS = 20
DEFAULT_MAX_RESULT_CHARS = 50_000

#: Poll backoff. The cap is what keeps a task inside the gateway's per-IP rate limit
#: (``A2A_RATE_LIMIT``, 60 requests/minute by default): with this curve a 50s wait spends ~15
#: requests, not ~90.
_POLL_FIRST, _POLL_MAX = 0.2, 5.0
#: How long a discovered agent list is reused, in seconds.
_AGENTS_TTL = 30.0
#: Reserved out of the tool-call budget for serialising the answer after the last round-trip.
_BUDGET_MARGIN = 2.0
#: Longest slice of an HTTP error body echoed into a model-facing message.
_ERROR_BODY_CHARS = 400


class DelegateError(RuntimeError):
    """A clean, model-facing failure. The message is safe to show (never contains the token)."""


class SessionGone(DelegateError):
    """The ``contextId`` handle expired, was closed, or belongs to another peer (A2A -32001)."""


class TaskGone(DelegateError):
    """The task id is unknown to the gateway (ended, trimmed, or the gateway restarted)."""


class AuthRejected(DelegateError):
    """The gateway refused the bearer token (HTTP 401/403) — never silently downgraded."""


class GatewayUnreachable(DelegateError):
    """No answer from the configured A2A endpoint."""


class InsecureEndpoint(DelegateError):
    """Plain HTTP to a non-loopback host without an explicit opt-in."""


class SessionLimitReached(DelegateError):
    """The gateway's per-peer session cap refused the call (A2A -32051, "session limit reached")."""


class ContractMismatch(DelegateError):
    """The gateway is a build that predates the delegation-session contract (no ``hermes.session.*``)."""


class RedirectRefused(DelegateError):
    """The endpoint answered with a 3xx: following it would replay the bearer token elsewhere."""


class _RedirectRefused(Exception):
    """Internal: the response was a redirect. Never escapes ``A2AClient``."""

    def __init__(self, code: int, url: str) -> None:
        super().__init__(f"HTTP {code} redirect to {url}")
        self.code, self.url = code, url


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Refuse *every* redirect.

    urllib re-sends the original request headers — including ``Authorization`` — to whatever host
    a 3xx names, which would hand the bearer token to any endpoint that answers the gateway's URL.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise _RedirectRefused(int(code), str(newurl))


#: One opener for every request: the default handler chain minus redirect following.
_OPENER = urllib.request.build_opener(_NoRedirects)


def is_loopback_host(host: str) -> bool:
    """True for ``localhost`` and loopback literals (``127.0.0.0/8``, ``::1``, bracketed IPv6)."""
    host = (host or "").strip().strip("[]").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _host_key(parsed: urllib.parse.SplitResult) -> str:
    """Lowercased host, bracketed again for IPv6 literals (``[::1]``)."""
    host = (parsed.hostname or "").lower()
    return f"[{host}]" if ":" in host else host


def _origin(url: str) -> tuple[str, str, int]:
    """``(scheme, host, port)`` with the scheme's default port filled in."""
    parsed = urllib.parse.urlsplit(url)
    scheme = (parsed.scheme or "").lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, _host_key(parsed), port


def same_origin(url: str, other: str) -> bool:
    """True when both URLs name the same ``scheme://host:port``."""
    return _origin(url) == _origin(other)


def validate_endpoint(url: str, *, allow_insecure: bool = False) -> str:
    """Normalize an endpoint URL, refusing cleartext HTTP to a non-loopback host by default.

    The bearer token crosses this connection; sending it in the clear to another machine is only
    allowed for a loopback listener (the gateway's own default bind) or an explicit opt-in.
    Embedded userinfo (``user:password@``) is refused: the token comes from an env var, and a URL
    carrying credentials is a sign of a hand-built or hostile endpoint.
    """
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        raise DelegateError("No A2A endpoint configured. Set HERMES_DELEGATE_A2A_URL or pass --url.")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise DelegateError(f"A2A endpoint must be an http(s) URL, got {cleaned!r}.")
    if parsed.username is not None or parsed.password is not None:
        raise DelegateError(
            "Refusing an A2A endpoint that embeds userinfo (``user:password@host``): the bearer "
            "token belongs in HERMES_DELEGATE_TOKEN (or the env var named by --token-env), never in "
            "the URL."
        )
    if not parsed.hostname:
        raise DelegateError(f"A2A endpoint {cleaned!r} has no host.")
    try:
        parsed.port
    except ValueError:
        raise DelegateError(f"A2A endpoint {cleaned!r} has an invalid port.") from None
    if parsed.scheme == "http" and not is_loopback_host(parsed.hostname) and not allow_insecure:
        raise InsecureEndpoint(
            f"Refusing plain HTTP to non-loopback host {parsed.hostname!r}: the bearer token would "
            "cross the network in the clear. Use https://, point at 127.0.0.1, or pass "
            "--allow-insecure for a trusted network."
        )
    return cleaned


def _host_allowed(url: str, entry: str) -> bool:
    """Does the allow-list ``entry`` name this URL's host? (``host``, ``host:port`` or origin.)"""
    entry = (entry or "").strip().lower()
    if not entry:
        return False
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    scheme = (parsed.scheme or "").lower()
    default = 443 if scheme == "https" else 80
    try:
        port = parsed.port or default
    except ValueError:
        return False
    candidates = {host, f"{host}:{port}", f"{scheme}://{_host_key(parsed)}:{port}"}
    if parsed.port is None:
        candidates.add(f"{scheme}://{_host_key(parsed)}")
    return entry in candidates


def validate_agent_url(url: str, base_url: str, *, allow_hosts: tuple[str, ...] = (),
                       allow_insecure: bool = False) -> str:
    """Turn a served agent's ``url`` into something safe to send the token to.

    Returns the request path when the URL is on the configured origin (the normal case: the
    gateway serves ``/`` and ``/<agent>/``), or the absolute URL when its host is explicitly
    allow-listed. Anything else is refused: an agent URL is peer-supplied data, and following it
    verbatim would attach the bearer token to a request the operator never chose.
    """
    cleaned = validate_endpoint(url, allow_insecure=allow_insecure)
    if same_origin(cleaned, base_url):
        parsed = urllib.parse.urlsplit(cleaned)
        path = parsed.path or "/"
        return path + (f"?{parsed.query}" if parsed.query else "")
    if any(_host_allowed(cleaned, entry) for entry in allow_hosts):
        return cleaned
    raise DelegateError(
        f"Refusing the agent URL {cleaned!r} advertised by the gateway: it is not on the "
        f"configured A2A origin ({base_url}), so following it would send the bearer token to "
        "another host. If that host is a Hermes gateway you trust, name it with "
        "--allow-agent-host HOST (or HERMES_DELEGATE_ALLOW_AGENT_HOSTS=HOST,host:port)."
    )


def default_endpoint() -> str:
    """Loopback endpoint to use when nothing else says otherwise.

    ``A2A_PORT`` first, because that is the inbound adapter's own port setting
    (``plugins/platforms/a2a/adapter.py`` reads the same variable, default ``9900``), so a
    client started next to a gateway configured on a non-default port — this host runs
    ``8787`` — reaches the right listener without being told a URL. An unusable value falls
    back to ``9900`` instead of raising: a typo in the gateway's env must not make every MCP
    client fail to start.
    """
    port = (os.environ.get("A2A_PORT") or "").strip()
    if port.isdigit() and 0 < int(port) < 65536:
        return f"http://127.0.0.1:{int(port)}"
    return DEFAULT_URL


def resolve_endpoint(default: Optional[str] = None) -> str:
    """``HERMES_DELEGATE_A2A_URL``, else ``default``, else :func:`default_endpoint`.

    An env var rather than ``config.yaml`` on purpose: this process is spawned by an *external*
    MCP client (Claude Desktop, Cursor, Codex), which has no way to read Hermes config.
    """
    # health: allow HX002 -- external MCP client launches this process; it cannot read config.yaml
    explicit = (os.environ.get("HERMES_DELEGATE_A2A_URL") or "").strip()
    if explicit:
        return explicit
    return default or default_endpoint()


def resolve_token(env_name: str = "HERMES_DELEGATE_TOKEN") -> str:
    """Bearer token from ``env_name`` (empty when unset — a loopback gateway may not need one)."""
    return (os.environ.get(env_name) or "").strip()


def resolve_allow_agent_hosts(env_name: str = "HERMES_DELEGATE_ALLOW_AGENT_HOSTS") -> tuple[str, ...]:
    """Extra agent hosts from ``env_name`` (comma- or space-separated, ``host`` or ``host:port``)."""
    raw = os.environ.get(env_name) or ""
    return tuple(part for part in raw.replace(",", " ").split() if part)


def redact(text: str, secrets: tuple[str, ...]) -> str:
    """Replace every configured secret occurrence in ``text`` — used on every outbound message.

    Any non-empty secret is scrubbed, whatever its length: a short token is still a token, and a
    gateway that echoes a truncated one must not be able to put it in front of the model.
    """
    out = str(text)
    for secret in secrets:
        if secret:
            out = out.replace(str(secret), "[redacted]")
    return out


def text_part(text: str) -> dict:
    """A2A v1.0 text Part (member-presence discriminated — no ``kind`` field)."""
    return {"text": text, "mediaType": "text/plain"}


def build_message(text: str, *, context_id: str = "", hermes_meta: Optional[dict] = None) -> dict:
    """A2A v1.0 user Message; ``contextId`` is carried *inside* the Message."""
    message: dict[str, Any] = {"role": ROLE_USER, "parts": [text_part(text)], "messageId": uuid.uuid4().hex}
    if context_id:
        message["contextId"] = context_id
    if hermes_meta:
        message["metadata"] = {"hermes": dict(hermes_meta)}
    return message


def unwrap_result(result: Any) -> dict:
    """v1.0 ``SendMessageResponse`` is one of ``task`` / ``message``; bare payloads pass through."""
    if isinstance(result, dict):
        if isinstance(result.get("task"), dict):
            return result["task"]
        if isinstance(result.get("message"), dict):
            return result["message"]
    return result if isinstance(result, dict) else {}


def extract_text(payload: Any) -> str:
    """Concatenated text of any ``parts`` in ``payload`` (Message, Task status/artifacts, params)."""
    if not isinstance(payload, dict):
        return str(payload or "")
    source = payload.get("message", payload) if isinstance(payload.get("message"), dict) else payload
    chunks: list[str] = []
    for part in source.get("parts", []) or []:
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            chunks.append(part["text"])
        elif isinstance(part, dict) and isinstance(part.get("url"), str):
            chunks.append(f"[file: {part.get('filename') or part.get('name') or part['url']}]")
    return "\n".join(chunks).strip()


def task_state(task: dict) -> str:
    return str(((task or {}).get("status") or {}).get("state") or "")


def task_reply(task: dict) -> str:
    """The agent's text: final artifact first, then the status message (question/interim)."""
    for artifact in (task or {}).get("artifacts", []) or []:
        if text := extract_text(artifact):
            return text
    return extract_text((task or {}).get("status") or {})


def task_context_id(task: dict) -> str:
    return str((task or {}).get("contextId") or "")


def task_session_meta(task: dict) -> dict:
    """``Task.metadata.hermes`` — ``{mode, expiresAt, ephemeral}``, as the gateway reports it.

    The server owns the session policy (its ``default_mode`` and TTL decide the real values), so
    the client reads them back instead of recomputing what it asked for.
    """
    meta = (task or {}).get("metadata")
    hermes = meta.get("hermes") if isinstance(meta, dict) else None
    return hermes if isinstance(hermes, dict) else {}


def short_state(state: str) -> str:
    """``TASK_STATE_INPUT_REQUIRED`` -> ``input-required`` for model-facing output."""
    return (state or "").replace("TASK_STATE_", "").replace("_", "-").lower()


def _agent_entries(payload: Any) -> list[dict]:
    """Normalize the ``served_agents`` list served by the gateway's authenticated root route."""
    if not isinstance(payload, dict):
        return []
    raw = payload.get("served_agents")
    if not isinstance(raw, list):
        return []
    entries: list[dict] = []
    for item in raw:
        if isinstance(item, str):
            item = {"slug": item}
        if not isinstance(item, dict):
            continue
        slug = str(item.get("slug") or "").strip()
        entries.append({
            "slug": slug or "default",
            "name": str(item.get("name") or slug or "hermes"),
            "description": str(item.get("description") or ""),
            "capabilities": [str(c) for c in item.get("capabilities") or [] if str(c).strip()],
            "url": str(item.get("url") or ""),
            "tenant": str(item.get("tenant") or "") or None,
            "profile": str(item.get("profile") or ""),
            "local": bool(item.get("local", True)),
        })
    return entries


@dataclass
class A2AClient:
    """JSON-RPC client for one Hermes gateway A2A endpoint."""

    #: ``default_factory`` (not the constant) so an ``A2AClient()`` built next to a gateway on a
    #: non-default ``A2A_PORT`` reaches it, exactly like ``--url`` resolution does.
    base_url: str = field(default_factory=default_endpoint)
    #: The bearer token. ``repr=False`` so a stray ``repr()``/log of the client never prints it.
    token: str = field(default="", repr=False)
    allow_insecure: bool = False
    timeout: float = 60.0
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS
    #: Extra hosts an agent URL may point at, on top of the configured origin (``--allow-agent-host``).
    allow_agent_hosts: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        self.base_url = validate_endpoint(self.base_url, allow_insecure=self.allow_insecure)
        self.allow_agent_hosts = tuple(str(h).strip().lower() for h in self.allow_agent_hosts or () if str(h).strip())
        # Everything logged or returned passes through redact(); keep the raw token private.
        self._secrets: tuple[str, ...] = (self.token,) if self.token else ()
        self._agents: list[dict] = []
        self._agents_at: float = 0.0
        self._contract_checked: bool = False
        # One budget deadline per worker thread: tool calls run concurrently now that they are
        # offloaded with asyncio.to_thread, and each needs its own clock.
        self._local = threading.local()

    # ------------------------------------------------------------------ budget

    @contextmanager
    def budget(self, seconds: float = MAX_TOOL_SECONDS) -> Iterator[None]:
        """Bound the whole tool call: every round-trip and the poll loop share this deadline."""
        previous = getattr(self._local, "deadline", None)
        self._local.deadline = time.monotonic() + max(1.0, float(seconds or MAX_TOOL_SECONDS))
        try:
            yield
        finally:
            self._local.deadline = previous

    def remaining(self) -> Optional[float]:
        """Seconds left in the enclosing tool call, or ``None`` when no budget is active."""
        deadline = getattr(self._local, "deadline", None)
        return None if deadline is None else deadline - time.monotonic()

    def request_timeout(self) -> float:
        """The per-request timeout: ``self.timeout`` clamped to what is left of the budget."""
        remaining = self.remaining()
        if remaining is None:
            return float(self.timeout)
        return min(float(self.timeout), max(0.2, remaining))

    def _deadline_after(self, seconds: float) -> float:
        """``now + seconds``, clamped to the enclosing budget (minus room to answer)."""
        deadline = time.monotonic() + max(0.0, float(seconds))
        remaining = self.remaining()
        if remaining is not None:
            deadline = min(deadline, time.monotonic() + max(0.0, remaining - _BUDGET_MARGIN))
        return deadline

    # ------------------------------------------------------------------ transport

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "A2A-Version": PROTOCOL_VERSION,
            "User-Agent": "hermes-delegate-mcp/1",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _request(self, url: str, *, body: Optional[dict] = None) -> dict:
        """One HTTP round-trip -> parsed JSON object, with every failure mapped to a clean error."""
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(),
                                     method="POST" if data is not None else "GET")
        try:
            with _OPENER.open(req, timeout=self.request_timeout()) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except _RedirectRefused as exc:
            raise RedirectRefused(self._clean(
                f"The Hermes gateway at {self._endpoint()} answered HTTP {exc.code} with a redirect "
                f"to {exc.url[:200]!r}. Refusing to follow it: the bearer token would be replayed to "
                "that host. Point --url at the endpoint that answers directly."
            )) from None
        except urllib.error.HTTPError as exc:
            raise self._redact_error(self._http_error(exc.code, _error_body(exc))) from None
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise GatewayUnreachable(self._clean(
                f"Hermes gateway unreachable at {self._endpoint()} ({reason}). Is the gateway "
                "running with the a2a platform enabled, and is HERMES_DELEGATE_A2A_URL right?"
            )) from None
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            raise DelegateError(self._clean(
                f"Hermes gateway at {self._endpoint()} returned a non-JSON response: {raw[:200]!r}"
            )) from None
        return payload if isinstance(payload, dict) else {"result": payload}

    def _http_error(self, code: int, detail: str) -> DelegateError:
        if code in (401, 403):
            return AuthRejected(self._clean(
                f"The Hermes gateway rejected the A2A credentials (HTTP {code}). Check the token in "
                "HERMES_DELEGATE_TOKEN (or the env var named by --token-env)."
                + (f" Detail: {detail}" if detail else "")
            ))
        if code == 429:
            return DelegateError("The Hermes gateway rate-limited the delegate (HTTP 429). Retry shortly.")
        return DelegateError(self._clean(
            f"HTTP {code} from the Hermes gateway at {self._endpoint()}"
            + (f": {detail}" if detail else "")
        ))

    def _clean(self, text: str) -> str:
        return redact(text, self._secrets)

    def _redact_error(self, err: Exception) -> Exception:
        if isinstance(err, DelegateError):
            return err
        return DelegateError(self._clean(str(err)))

    def _endpoint(self) -> str:
        return self.base_url

    def rpc(self, path: str, method: str, params: Optional[dict] = None, *,
            missing: str = "task") -> Any:
        """One JSON-RPC call against ``path`` -> ``result``; raises on JSON-RPC errors.

        ``missing`` names what a ``-32001`` refers to (``"task"`` or ``"session"``) so the model
        gets an actionable message instead of a bare code.
        """
        url = self._url(path)
        req_id = uuid.uuid4().hex[:16]
        payload = self._request(url, body={"jsonrpc": "2.0", "id": req_id, "method": method,
                                          "params": params or {}})
        if error := payload.get("error"):
            raise self._rpc_error(error, missing, method)
        return payload.get("result")

    def _rpc_error(self, error: Any, missing: str, method: str = "") -> DelegateError:
        if not isinstance(error, dict):
            return DelegateError(self._clean(f"A2A error from the gateway: {error}"))
        code = error.get("code")
        message = str(error.get("message") or "").strip()
        try:
            code_int = int(code)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            code_int = 0
        if code_int == ERR_TASK_OR_CONTEXT_NOT_FOUND:
            if missing == "session":
                return SessionGone(self._clean(
                    "That session expired or does not exist (A2A -32001: "
                    + (message or "context not found") + "). "
                    "Start a new one with hermes_session_open, or call hermes_delegate without "
                    "`session` to begin a fresh session."
                ))
            return TaskGone(self._clean(
                f"That task is unknown to the gateway ({(message or 'A2A error -32001')}). It may have "
                "expired or the gateway restarted; start a new task with hermes_delegate."
            ))
        if code_int == ERR_RATE_LIMITED:
            return SessionLimitReached(self._clean(
                "Session limit reached for this gateway peer (A2A -32051: "
                + (message or "session limit reached")
                + ", close idle sessions or retry later). hermes_session_list shows the open "
                "handles and hermes_session_close frees one."
            ))
        if code_int == ERR_METHOD_NOT_FOUND and method.startswith("hermes.session."):
            return ContractMismatch(self._clean(
                f"hermes-delegate needs the A2A delegation-session server (hermes.session.open / "
                f"hermes.session.list): this gateway answered {method} with JSON-RPC -32601, so it "
                "is a pre-contract build. Point --url at a gateway built from "
                "feat/a2a-delegation-sessions (or later) and restart this server."
            ))
        if code_int == ERR_METHOD_NOT_FOUND and method == MEMORY_SEARCH_METHOD:
            # The route answered -32601: either it is not granted to this credential, or the build
            # has no memory RPC at all. Both are the operator's to fix, and the message says so
            # instead of letting the model think the query was wrong.
            return DelegateError(self._clean(
                f"This gateway did not serve {MEMORY_SEARCH_METHOD} on that route (JSON-RPC -32601): "
                "either its build predates the A2A memory RPC (ADR-002), or this credential is not "
                "granted that route. Ask the gateway operator; hermes_agents still works for the "
                "routes you do have."
            ))
        return DelegateError(self._clean(f"A2A error {code_int or code}: {message or 'unknown error'}"))

    def _url(self, path: str) -> str:
        if path.startswith(("http://", "https://")):
            return path  # only reachable for an allow-listed agent host
        base = self.base_url.rstrip("/")
        return base + ("/" + path.lstrip("/") if path.strip("/") else "/")

    # ------------------------------------------------------------------ discovery

    def fetch_card(self) -> dict:
        """The Agent Card (v1.0 ``/.well-known/agent-card.json``, ``agent.json`` fallback).

        Informational only: the card carries the gateway's name and skills, *not* the served-agent
        list (there is no ``agents`` member and no extended card), so delegation routes come from
        :meth:`list_agents`.
        """
        first_error: Optional[DelegateError] = None
        for suffix in ("/.well-known/agent-card.json", "/.well-known/agent.json"):
            try:
                card = self._request(self._url(suffix))
            except RedirectRefused:
                raise  # a redirect is an answer, not a missing path: never retried
            except DelegateError as exc:
                first_error = first_error or exc
                continue
            if isinstance(card, dict) and (card.get("name") or card.get("url") or card.get("skills")):
                return card
        if isinstance(first_error, (AuthRejected, GatewayUnreachable)):
            raise first_error
        raise DelegateError(self._clean(
            f"No A2A Agent Card at {self._endpoint()}. Is the a2a platform enabled on the gateway?"
        ))

    def list_agents(self, *, refresh: bool = False) -> list[dict]:
        """Agents this credential may delegate to.

        The frozen contract serves them as ``served_agents`` on an authenticated ``GET /``:
        ``slug``/``name``/``url``/``tenant``/``profile``/``local`` plus the newer ``description``
        and ``capabilities``. Every ``url`` is validated against the configured origin before it
        is ever used for a request. Cached briefly so task polling does not re-discover on every
        ``GetTask``.
        """
        if not refresh and self._agents and (time.monotonic() - self._agents_at) < _AGENTS_TTL:
            return self._agents

        root = self._request(self._url("/"))
        agents = _agent_entries(root)
        if not agents:
            self._explain_missing_agents()
        agents = self._validate_agents(agents)
        self._assert_contract(agents)
        return self._remember(agents)

    def _validate_agents(self, agents: list[dict]) -> list[dict]:
        """Stamp every entry with the request ``path`` its ``url`` is allowed to become."""
        checked: list[dict] = []
        for entry in agents:
            url = entry.get("url") or ""
            path = (validate_agent_url(url, self.base_url, allow_hosts=self.allow_agent_hosts,
                                       allow_insecure=self.allow_insecure)
                    if url else "/")
            checked.append(dict(entry, path=path))
        return checked

    def _explain_missing_agents(self) -> None:
        """``GET /`` served no agent list: name the cause instead of guessing a single agent.

        An authenticated ``GET /`` that carries no ``served_agents`` is not a token problem — it
        means the credential has no grants (ADR-002 §4), which is the operator's to change; blaming
        the token sent people to re-copy a secret that was already correct.

        But ``GET /`` hides the list from *unauthenticated* callers too, so a genuinely wrong token
        lands here as well. One probe tells them apart: a rejected credential raises
        :class:`AuthRejected` (the real answer), anything else leaves the grant message standing.
        """
        try:
            self._assert_contract()
        except AuthRejected:
            raise  # the token really is wrong — never report that as "no grants"
        except DelegateError:
            pass   # ungranted route, pre-contract build or transient failure: grants is the answer
        raise DelegateError(self._clean(
            f"The gateway at {self._endpoint()} authenticated this credential but served no "
            "agents: this credential has no agent grants — ask the gateway operator to grant it at "
            "least one agent. (A gateway build that predates the A2A delegation-session contract "
            "answers the same way.)"
        ))

    def _assert_contract(self, agents: Optional[list[dict]] = None) -> None:
        """Probe one session method: a gateway without ``hermes.session.*`` is a pre-contract build.

        Failing here, on the first call, is much better than the alternative: a pre-contract send
        blocks server-side for A2A_REPLY_TIMEOUT (300s) while this client's timeout fires, so the
        model would see a bare timeout and could re-send the work as a duplicate run.

        The probe travels to a route this credential is **granted** — the first served agent — not
        to ``/``: on a gateway where the root is not granted, a ``-32601`` from ``/`` means "route
        not granted", not "method missing", and the client would report a perfectly current build as
        pre-contract (ADR-002 §4).
        """
        if self._contract_checked:
            return
        path = "/"
        for entry in agents or []:
            if candidate := str(entry.get("path") or "").strip():
                path = candidate
                break
        try:
            self.rpc(path, "hermes.session.list", {}, missing="session")
        except (ContractMismatch, SessionLimitReached, AuthRejected):
            raise
        except DelegateError:  # a transient failure must not fail discovery
            return
        self._contract_checked = True

    def _remember(self, agents: list[dict]) -> list[dict]:
        self._agents, self._agents_at = agents, time.monotonic()
        return agents

    def resolve_agent(self, agent: str) -> dict:
        """Agent slug (``default`` for the root route) -> its served-agent entry."""
        wanted = (agent or "").strip()
        agents = self.list_agents()
        for entry in agents:
            if wanted and wanted.lower() in {str(entry.get("slug") or "").lower(),
                                             str(entry.get("name") or "").lower()}:
                return entry
        if not wanted:  # no slug given: the root/default agent, else whatever is served first
            for entry in agents:
                if str(entry.get("slug") or "").lower() == "default":
                    return entry
            if agents:
                return agents[0]
        known = ", ".join(sorted({str(a.get("slug") or "") for a in agents if a.get("slug")})) or "(none)"
        raise DelegateError(
            f"Unknown agent {wanted!r}. This credential can delegate to: {known}. "
            "Call hermes_agents to see their descriptions."
        )

    def agent_path(self, agent: str) -> str:
        """The validated JSON-RPC path for ``agent`` (``/`` for the default agent)."""
        return str(self.resolve_agent(agent).get("path") or "/")

    # ------------------------------------------------------------------ tasks

    def send(self, agent: str, text: str, *, session: str = "", request_id: str = "",
             keep: bool = False) -> dict:
        """``SendMessage`` non-blocking. Returns the task (or bare Message) the gateway accepted.

        A reply into an existing ``session`` is addressed by ``contextId`` alone: the server mints
        a new task id for it, so there is no task id to send.
        """
        entry = self.resolve_agent(agent)
        mode = "continual" if (keep or session) else "ephemeral"
        meta: dict[str, Any] = {"mode": mode}
        if request_id:
            meta["requestId"] = request_id
        params: dict[str, Any] = {
            "message": build_message(text, context_id=session, hermes_meta=meta),
            # Both spellings: older gateways read returnImmediately, the frozen contract uses blocking.
            "configuration": {"blocking": False, "returnImmediately": True},
        }
        if tenant := str(entry.get("tenant") or "").strip():
            params["tenant"] = tenant
        result = self.rpc(str(entry.get("path") or "/"), "SendMessage", params,
                          missing="session" if session else "task")
        return unwrap_result(result)

    def get_task(self, agent: str, task_id: str) -> dict:
        return unwrap_result(self.rpc(self.agent_path(agent), "GetTask", {"taskId": task_id},
                                      missing="task"))

    def cancel(self, agent: str, task_id: str) -> dict:
        return unwrap_result(self.rpc(self.agent_path(agent), "CancelTask", {"taskId": task_id},
                                      missing="task"))

    def wait_for_terminal(self, agent: str, task: dict, wait_seconds: int) -> tuple[dict, str]:
        """Poll ``GetTask`` until the task settles or the deadline passes.

        Returns ``(task, poll_error)``. A failing poll never ends the call: the task id is the
        caller's only handle on work already running in the gateway, so the loop keeps backing off
        (up to 5s, which also stays inside the gateway's per-IP rate limit) and hands the last
        good task back with the error note. ``poll_error`` is empty when the task settled or the
        wait simply ran out cleanly.
        """
        task_id = str(task.get("id") or "")
        if not task_id or task_state(task) in SETTLED_STATES:
            return task, ""
        deadline = self._deadline_after(min(max(0, int(wait_seconds or 0)), MAX_WAIT_SECONDS))
        delay = _POLL_FIRST
        note = ""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return task, note
            time.sleep(min(delay, remaining))
            try:
                updated = self.get_task(agent, task_id)
            except AuthRejected as exc:
                # A revoked credential will not fix itself: keep the handle, stop polling early.
                return task, str(exc)
            except DelegateError as exc:
                note = str(exc)
                delay = min(delay * 1.6, _POLL_MAX)
                continue
            task, note = updated, ""
            if task_state(task) in SETTLED_STATES:
                return task, note
            delay = min(delay * 1.6, _POLL_MAX)

    # ------------------------------------------------------------------ sessions

    def session_open(self, agent: str, *, mode: str = "continual", ttl_seconds: Optional[int] = None) -> dict:
        params: dict[str, Any] = {"mode": mode}
        if ttl_seconds:
            params["ttlSeconds"] = int(ttl_seconds)
        return self.rpc(self.agent_path(agent), "hermes.session.open", params, missing="session") or {}

    def session_close(self, agent: str, session: str) -> dict:
        return self.rpc(self.agent_path(agent), "hermes.session.close", {"contextId": session},
                        missing="session") or {}

    def session_list(self, agent: str = "") -> list[dict]:
        result = self.rpc(self.agent_path(agent), "hermes.session.list", {}, missing="session") or {}
        sessions = result.get("sessions") if isinstance(result, dict) else None
        return [s for s in sessions or [] if isinstance(s, dict)]

    # ------------------------------------------------------------------ memory

    def memory_search(self, agent: str, query: str, *, agents: Optional[str] = None,
                      limit: int = 5) -> dict:
        """``hermes.memory.search`` (ADR-002): read-only memory lookup, no task, no session.

        ``agents`` is a comma-separated scope of slugs from :meth:`list_agents`; empty means every
        agent this credential is granted. ``limit`` is hits *per agent* (1-20). The gateway does the
        fan-out, the redaction, the caps and the ranking; this side only refuses to send a request
        the contract would reject anyway.
        """
        text = (query or "").strip()
        if not text:
            raise DelegateError("`query` must be a non-empty search string.")
        try:
            per_agent = int(limit)
        except (TypeError, ValueError):
            raise DelegateError("`limit` must be an integer between 1 and 20.") from None
        params: dict[str, Any] = {"query": text, "limit": per_agent}
        if scoped := split_agent_slugs(agents):
            params["agents"] = scoped
        return self.rpc(self.agent_path(agent), MEMORY_SEARCH_METHOD, params) or {}


def split_agent_slugs(raw: Optional[str]) -> list[str]:
    """``"apollo, athena"`` → ``["apollo", "athena"]``; blank/absent → ``[]`` (keep the order)."""
    slugs: list[str] = []
    for part in str(raw or "").split(","):
        slug = part.strip()
        if slug and slug not in slugs:
            slugs.append(slug)
    return slugs


def _error_body(exc: urllib.error.HTTPError) -> str:
    """The HTTP error body, truncated: a gateway echo is a diagnostic, not a transcript."""
    try:
        detail = exc.read().decode("utf-8", "replace").strip()
    except (OSError, ValueError, AttributeError):  # body consumed/closed by urllib
        return ""
    if len(detail) > _ERROR_BODY_CHARS:
        detail = detail[:_ERROR_BODY_CHARS] + "…"
    return detail
