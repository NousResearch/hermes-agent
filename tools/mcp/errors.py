"""MCP connection/transport error classification: URL validation, TLS client certs, identity
headers, redirect header stripping, exception-group unwrapping, auth/session-expired/
method-not-found detection and connect-error formatting. Split from tools/mcp/client.py."""

import asyncio
import codecs
import collections
import contextlib
import contextvars
import errno
import importlib
import json
import logging
import os
import re
import shlex
from pathlib import Path
from dataclasses import dataclass
from dataclasses import replace as _dc_replace
from typing import Literal as _Literal
from hermes_platform import declaration
from hermes_platform.declaration import KEY_NAME_RE, location_is_rooted
from hermes_platform.host import facts
from hermes_platform.resolver.app import AppDef, AppResolver
from hermes_platform.resolver.availability import Availability, availability
from hermes_platform.resolver.base import Effort
from hermes_platform.resolver.core import CheckState
from typing import Any, List, Optional
from urllib.parse import urlparse
from tools.mcp.models import _exc_str, _sanitize_error

logger = logging.getLogger("tools.mcp.client")
from tools.mcp import models as _models

_ABI_MARKERS = ("NODE_MODULE_VERSION", "ERR_DLOPEN_FAILED")
_MODULE_PATH = re.compile(r"'([^'\n]+?\.node)'|(\S+?\.node):")
_ABI_VERSIONS = re.compile(r"using\s+NODE_MODULE_VERSION (\d+)\..*?requires\s+NODE_MODULE_VERSION (\d+)", re.DOTALL)


class NodeAbiMismatchError(RuntimeError):
    """A stdio server's native addon does not load under Hermes's Node."""


def _managed_node_binary(name: str) -> tuple[Optional[Path], str]:
    try:
        from pm import installed_package  # health: allow PLC0415 -- optional package manager lookup

        installed = installed_package(name)
    except (ImportError, OSError, RuntimeError):
        return None, ""
    return (installed.binary, installed.version) if installed and installed.binary else (None, "")


def _addon_package_of(module_path: str) -> tuple[Optional[Path], str]:
    parts = Path(module_path).parts
    marks = [i for i, part in enumerate(parts) if part == "node_modules"]
    if not marks or marks[-1] + 1 >= len(parts):
        return None, ""
    at = marks[-1]
    package = parts[at + 1]
    if package.startswith("@") and at + 2 < len(parts):
        package = f"{package}/{parts[at + 2]}"
    return Path(*parts[:at]), package


def _node_abi_remedy(root: Optional[Path], package: str, node: Path, npm: Path) -> str:
    windows = os.name == "nt"
    quote = (lambda p: "'" + str(p).replace("'", "''") + "'") if windows else (lambda p: shlex.quote(str(p)))
    target = f" {quote(package)} --prefix {quote(root)}" if root is not None else ""
    if windows:
        rebuild = f"$env:Path = {quote(str(node.parent) + ';')} + $env:Path; & {quote(npm)} rebuild{target}"
    else:
        rebuild = f"PATH={quote(node.parent)}:\"$PATH\" {quote(npm)} rebuild{target}"
    if root is None:
        return f"in the server's package directory run {rebuild}"
    if root.parent.name != "_npx":
        return rebuild
    delete = f"Remove-Item -Recurse -Force {quote(root)}" if windows else f"rm -rf {quote(root)}"
    return f"{delete} (Hermes reinstalls it on the next start), or {rebuild}"


def node_abi_error(server_name: str, stderr_text: str) -> Optional[NodeAbiMismatchError]:
    """Return a remedy-naming error when stderr shows a Node native-addon ABI mismatch, else None."""
    if not stderr_text or not any(marker in stderr_text for marker in _ABI_MARKERS):
        return None
    found = _MODULE_PATH.search(stderr_text)
    module = (found.group(1) or found.group(2)) if found else ""
    versions = _ABI_VERSIONS.search(stderr_text)
    node, node_version = _managed_node_binary("node")
    npm, _ = _managed_node_binary("npm")
    ours = f"Hermes's Node {node_version}".strip() if node_version else "Hermes's Node"
    built = (
        f"NODE_MODULE_VERSION {versions.group(1)}; {ours} needs {versions.group(2)}"
        if versions
        else f"it does not load under {ours}"
    )
    head = (
        f"native addon built for a different Node.js ({built}): {module or 'see logs/mcp-stderr.log'}. "
        "Hermes runs MCP servers on its own Node; rebuild the server under it"
    )
    if node is None or npm is None:
        return NodeAbiMismatchError(
            f"{head}: install Hermes's Node with `hermes pm install npm`, then run `hermes mcp test {server_name}`"
        )
    root, package = _addon_package_of(module) if module else (None, "")
    return NodeAbiMismatchError(f"{head}: {_node_abi_remedy(root, package, node, npm)}")

def _jsonrpc_matches(exc: BaseException, codes: tuple, markers: tuple, code=None) -> bool:
    """Structural ``MCPError.error.code`` (or *code*) in *codes*, else any *marker* in ``str(exc).lower()``. Never
    ``isinstance`` on SDK exception types: they arrive wrapped in ExceptionGroups and drift across generations."""
    code = getattr(getattr(exc, "error", None), "code", None) or code
    return code in codes or any(marker in str(exc).lower() for marker in markers)


def _handshake_answered_with_unsupported_version(exc: BaseException) -> bool:
    """True when ``initialize`` SUCCEEDED on the wire (HTTP 200, a valid InitializeResult) but the SDK
    refused the ``protocolVersion`` the server named — its ``RuntimeError("Unsupported protocol version
    from the server: ...")``. Distinct from a JSON-RPC -32022 rejection, where the server refused us."""
    return "unsupported protocol version from the server" in str(_unwrap_exception_group(exc)).lower()


def _is_method_not_found_error(exc: BaseException) -> bool:
    """True if *exc* is a JSON-RPC ``method not found`` (-32601; ``ping`` is optional in MCP). The
    substring fallback includes "Unknown method: <name>" — without it the ping→list_tools keepalive
    fallback never latches and reconnect-loops.

    The substring fallback matters when a server reports method-not-found without a structural ``-32601``
    code (e.g. surfaced as a plain exception string). Besides the canonical "method not found", many
    JSON-RPC implementations phrase it as "Unknown method: <name>" — agentmemory's MCP server is one such
    case (#50028).
    """
    return _jsonrpc_matches(
        exc, (_models._JSONRPC_METHOD_NOT_FOUND,),
        (str(_models._JSONRPC_METHOD_NOT_FOUND), "method not found", "unknown method", "not found: ping"))


class InvalidMcpUrlError(ValueError):
    """A remote MCP server's ``url`` is not parseable http(s):// — validated once at startup to fail fast.

    Validated once at startup so we fail fast with a clear message instead of burning through the
    reconnect-backoff loop on every attempt. (Ported from anomalyco/opencode#25019.)
    """


class NonMcpEndpointError(ConnectionError):
    """An HTTP MCP URL served a non-MCP 2xx (e.g. ``text/html``). Non-retryable: every attempt gets
    the same page, so backoff is skipped and the server fails immediately. Subclasses ConnectionError
    so broad catches still see a connection problem."""


class McpCredentialsRejectedError(ConnectionError):
    """An HTTP MCP server answered 401/403 to a connect carrying the credentials Hermes sends as
    configured headers, or 401 to one carrying none (no ``auth: oauth`` either way). Every attempt
    with the same headers gets the same answer, so the server parks until they change."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


# Streamable-HTTP rejection statuses an SSE-only server (or its load balancer) produces for the
# chunked ``initialize`` POST: Bad Request, Method Not Allowed, Not Acceptable, Length Required.
_STREAMABLE_REJECT_STATUSES = (400, 405, 406, 411)


def _is_streamable_http_rejection(exc: BaseException) -> bool:
    """True when a Streamable-HTTP connect failure looks like a transport mismatch rather than a
    broken server: a 400-family rejection of the initialize POST, or the SDK's opaque INTERNAL_ERROR
    (-32603 ``Server returned an error response``) it maps such rejections to on mcp >= 2.0 (error
    class per PR #104363, @RohithPariki). Timeouts and auth errors never qualify — neither carries
    these markers — so a slow or 401ing server is not retried on the wrong transport.
    """
    root = _unwrap_exception_group(exc)
    if getattr(getattr(root, "response", None), "status_code", None) in _STREAMABLE_REJECT_STATUSES:
        return True
    code = getattr(getattr(root, "error", None), "code", None)
    return code == -32603 and "server returned an error response" in str(root).lower()


_HTTP_REJECTION_BODY_CHARS = 300
# ``{JSON-RPC id: last HTTP status}`` of the tools/call requests ONE tool handler sent. mcp >= 2.0 runs each POST
# in a copy of the sending task's context, so the response hook writes into the call that sent the request.
_TOOL_CALL_STATUSES: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "mcp_tool_call_statuses", default=None)
# Same per-call scoping for the rejection detail (status/method/URL/body head) behind a non-2xx, so a
# tools/call failure can name what the server actually said instead of only the SDK's opaque -32603.
_TOOL_CALL_REJECTIONS: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "mcp_tool_call_rejections", default=None)
# Same per-call scoping for what the wire showed: ``{JSON-RPC id: {"sent": bool, "answered": bool}}``. The
# request hook opens an entry per leg; the transport marks it sent when the connection took the whole
# request body, and answered when the response carried the JSON-RPC result or error (``_AnswerWatch``).
# With the status above, a write is definitive only on an answer or a refusal.
_TOOL_CALL_WIRE: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar("mcp_tool_call_wire", default=None)


_TRACKED_RPC_METHODS = frozenset({
    "ping",  # keepalive: a folded 401/403 must not fall back to list_tools
    "tools/call",
    "resources/list",
    "resources/read",
    "prompts/list",
    "prompts/get",
})


def _tools_call_id(request):
    """JSON-RPC ``id`` of a buffered MCP tool/resource/prompt request, else None."""
    try:
        body = json.loads(request.content)
    except (RuntimeError, TypeError, ValueError):  # RuntimeError: httpx RequestNotRead (streamed body)
        return None
    rid = body.get("id") if isinstance(body, dict) and body.get("method") in _TRACKED_RPC_METHODS else None
    return rid if isinstance(rid, (int, str)) else None


async def _clear_prior_rpc_status(request) -> None:
    """Request hook. An OAuth resend can run without returning headers to the response hook, so a leg
    starts with no status, and with nothing yet sent or answered."""
    statuses, wire = _TOOL_CALL_STATUSES.get(), _TOOL_CALL_WIRE.get()
    if not statuses and wire is None:
        return
    if (rid := _tools_call_id(request)) is None:
        return
    if statuses:
        statuses.pop(rid, None)
    if wire is not None:
        wire[rid] = {"sent": False, "answered": False}  # the transport marks both for this leg


def _make_http_rejection_recorder(sink: dict):
    """httpx response hook for the owned Streamable HTTP client: remembers the last 4xx/5xx the server
    sent (status, method, URL, head of the body). mcp >= 2.0 folds a non-2xx whose body it cannot
    parse as a JSON-RPC error into the opaque ``-32603 Server returned an error response`` — the
    status and the server's own words (e.g. ``400 {"code":-32020,"message":"Unsupported
    MCP-Protocol-Version"}``) never reach the exception, so this is the only place they can be
    observed. SSE bodies are never read (a stream would block the hook).

    Every response to a ``tools/call`` POST also lands in the sending handler's :data:`_TOOL_CALL_STATUSES`
    under the request's JSON-RPC id: a folded 401 is the only sign that call needs sign-in. The last leg
    wins, so a 401 the OAuth flow answered by resending the same request never marks the call; a
    concurrent call (even of the same tool) or the background GET stream writes elsewhere."""

    async def _record(response):
        statuses = _TOOL_CALL_STATUSES.get()
        rejections = _TOOL_CALL_REJECTIONS.get()
        rid = _tools_call_id(response.request) if (statuses is not None or rejections is not None) else None
        if statuses is not None and rid is not None:
            statuses[rid] = response.status_code
        if response.status_code < 400:
            if rejections is not None and rid is not None:
                rejections.pop(rid, None)  # last leg wins, as with the status above
            return
        body = ""
        if response.headers.get("content-type", "").split(";")[0].strip().lower() != "text/event-stream":
            try:
                raw = await response.aread()  # buffered: the SDK's own aread() afterwards sees the same bytes
                body = " ".join(raw[:_HTTP_REJECTION_BODY_CHARS * 4].decode("utf-8", "replace").split())
            except Exception:
                body = ""
        from agent.redact import redact_sensitive_text
        detail = dict(status=response.status_code, method=response.request.method,
                      url=_shown_url(str(response.request.url)),
                      # _sanitize_error too: the log lines that append this detail do not
                      # sanitize, so a Bearer token in the body must be masked here.
                      # Redact before truncating: cutting first can slice a secret
                      # value in half, and the field patterns then miss the
                      # unterminated remainder and leak its head.
                      body=_sanitize_error(redact_sensitive_text(
                          body, redact_url_credentials=True))[:_HTTP_REJECTION_BODY_CHARS])
        sink.update(detail)
        if rejections is not None and rid is not None:
            rejections[rid] = detail

    return _record


def _http_rejection_detail(exc: BaseException, rejection: Optional[dict]) -> str:
    """`` (HTTP <status> from <method> <url>: <body head>)`` when *exc*'s root is the SDK's opaque
    ``-32603 Server returned an error response`` and the recorder saw the rejection behind it, else
    ``""`` — the status and the server's own words never reach that exception on their own."""
    if not rejection:
        return ""
    root = _unwrap_exception_group(exc)
    opaque = (getattr(getattr(root, "error", None), "code", None) == -32603
              and "server returned an error response" in str(root).lower())
    if not opaque:
        return ""
    detail = f"HTTP {rejection['status']} from {rejection['method']} {rejection['url']}"
    if rejection.get("body"):
        detail += f": {rejection['body']}"
    return f" ({detail})"


def _describe_http_failure(exc: BaseException, rejection: dict) -> str:
    """``str(root cause)`` of a Streamable HTTP connect failure, with the recorded rejection appended
    when the root is the SDK's opaque -32603 (see :func:`_http_rejection_detail`)."""
    return f"{_unwrap_exception_group(exc)}{_http_rejection_detail(exc, rejection)}"


def _credentials_rejected_error(server_name: str, rejection: dict, *,
                                sent: bool = True) -> Optional[McpCredentialsRejectedError]:
    """The error for a 401/403 the recorder saw on a connect, else None. ``sent`` is False when the
    connect carried no configured credentials (the server needs some). Header values never reach the text."""
    status = rejection.get("status")
    if status not in (401, 403):
        return None
    method, url, body = rejection["method"], rejection["url"], rejection["body"]
    what = "credentials rejected" if sent else "authentication required"
    fix = ("update the Authorization header or token for this server in config.yaml or .env"
           if sent else "configure OAuth (auth: oauth) or an Authorization header for this server")
    return McpCredentialsRejectedError(
        f"MCP server '{server_name}': {what} (HTTP {status} from {method} {url}"
        f"{': ' + body if body else ''}); {fix}, then run /reload mcp", status=status)


def _unwrap_exception_group(exc: BaseException) -> BaseException:
    """Root-cause leaf of anyio ``(Base)ExceptionGroup`` wrappers (group ``str()`` is opaque). A
    ``KeyboardInterrupt``/``SystemExit`` leaf anywhere is re-raised, never flattened into a loggable
    error; a non-cancellation leaf is preferred over the ``CancelledError`` noise anyio sprays on siblings."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        leaf = exc.split((KeyboardInterrupt, SystemExit))[0]
        if leaf is not None:
            while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
                leaf = leaf.exceptions[0]
            raise leaf
        exc = next((sub for sub in exc.exceptions if not _contains_only_cancellation(sub)), exc.exceptions[0])
    return exc


def _contains_only_cancellation(exc: BaseException) -> bool:
    """True if ``exc`` is (or a group containing only) CancelledError."""
    if isinstance(exc, BaseExceptionGroup):
        return all(_contains_only_cancellation(sub) for sub in exc.exceptions)
    return isinstance(exc, asyncio.CancelledError)


def _auth_error_detail(exc: BaseException) -> str:
    """`` <guidance>`` when *exc* (or its group root) is the SDK's ``OAuthRegistrationError``, else ``""``. The DCR
    guard in ``HermesMCPOAuthProvider`` raises one naming the next step (pre-register an OAuth client), and the
    generic needs-reauth text alone would hide it from the model (#78190)."""
    try:
        from mcp.client.auth import OAuthRegistrationError
    except ImportError:  # pragma: no cover — SDK required in CI
        return ""
    root = _unwrap_exception_group(exc)
    text = str(root).strip() if isinstance(root, OAuthRegistrationError) else ""
    return f" {_sanitize_error(text)}" if text else ""


def _mcp_call_failed_message(exc: BaseException, rejection: Optional[dict] = None) -> str:
    """Generic tool-error text naming the group root cause: the transport's TaskGroup wrapper ``str()`` is
    "unhandled errors in a TaskGroup (1 sub-exception)", which tells the model nothing. When this call's
    recorded HTTP rejection sits behind an opaque -32603, its status and body head are appended so a
    quota/auth/outage answer is not mistaken for a connectivity failure."""
    root = _unwrap_exception_group(exc)
    return _sanitize_error(
        f"MCP call failed: {type(root).__name__}: {_exc_str(root)}{_http_rejection_detail(exc, rejection)}")


def _classify_mcp_failure(exc: BaseException) -> str:
    """``'permanent'`` (``run()`` parks instead of burning the retry ladder: auth 401/403,
    HTTP credentials rejected, NonMcpEndpointError, InvalidMcpUrlError, missing stdio command, native
    addon built for another Node) or ``'transient'`` (backoff retry)."""
    root = _unwrap_exception_group(exc)
    permanent = (_is_auth_error(root)
                 or isinstance(root, (NonMcpEndpointError, McpCredentialsRejectedError, InvalidMcpUrlError,
                                      FileNotFoundError, NodeAbiMismatchError))
                 or (isinstance(root, OSError) and getattr(root, "errno", None) == errno.ENOENT)
                 or getattr(getattr(root, "response", None), "status_code", None) in (401, 403))
    return "permanent" if permanent else "transient"


def _validate_remote_mcp_url(server_name: str, url: Any) -> str:
    """The stripped URL if valid http(s); else InvalidMcpUrlError naming the server (non-string, other scheme —
    stdio servers use ``command`` — or empty host)."""
    def _bad(detail: str) -> InvalidMcpUrlError:
        from agent.redact import redact_sensitive_text
        return InvalidMcpUrlError(
            f"Invalid MCP URL for '{server_name}': {redact_sensitive_text(detail, redact_url_credentials=True)}")
    if not isinstance(url, str):
        raise _bad(f"expected a string, got {type(url).__name__}")
    stripped = url.strip()
    if not stripped:
        raise _bad("empty url")
    try:
        parsed = urlparse(stripped)
    except Exception as exc:
        raise _bad(f"{stripped!r} ({exc})") from exc
    if parsed.scheme.lower() not in {"http", "https"}:
        raise _bad(f"scheme must be http or https, got {parsed.scheme!r} ({stripped!r})")
    if not parsed.netloc:
        raise _bad(f"missing host ({stripped!r})")
    if not parsed.hostname:  # ``urlparse`` accepts ``http://:8080`` (empty host, explicit port)
        raise _bad(f"missing hostname ({stripped!r})")
    return stripped


def _resolve_client_cert(server_name: str, config: dict):
    """``client_cert`` / ``client_key`` in httpx's ``cert=`` shape: None, a combined-PEM path,
    ``(cert, key)`` or ``(cert, key, password)``. ``~`` is expanded; missing files raise a
    server-scoped FileNotFoundError instead of an opaque TLS handshake error."""
    raw_cert = config.get("client_cert")
    raw_key = config.get("client_key")
    if raw_cert is None and raw_key is None:
        return None
    prefix = f"MCP server '{server_name}': "

    def _expand(path: Any, label: str) -> str:
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{prefix}{label} must be a non-empty string path (got {type(path).__name__})")
        expanded = os.path.expanduser(path.strip())
        if not os.path.isfile(expanded):
            raise FileNotFoundError(f"{prefix}{label} not found at {expanded!r}")
        return expanded
    if not isinstance(raw_cert, (list, tuple)):
        cert_path = _expand(raw_cert, "client_cert")
        return (cert_path, _expand(raw_key, "client_key")) if raw_key is not None else cert_path
    if raw_key is not None:
        raise ValueError(f"{prefix}specify either client_cert as a list [cert, key] OR client_cert + client_key, not both")
    if len(raw_cert) not in (2, 3):
        raise ValueError(f"{prefix}client_cert list form must have 2 or 3 elements (got {len(raw_cert)})")
    pair = (_expand(raw_cert[0], "client_cert[0]"), _expand(raw_cert[1], "client_cert[1]"))
    if len(raw_cert) == 2:
        return pair
    if not isinstance(raw_cert[2], str):
        raise ValueError(f"{prefix}client_cert[2] (key passphrase) must be a string")
    return (*pair, raw_cert[2])


def _build_http_ssl_verify(ssl_verify: Any, client_cert: Any) -> Any:
    """Delegate HTTP/mTLS verification context construction to canonical ``agent.ssl_verify``."""
    from agent.ssl_verify import build_client_ssl_context  # health: allow PLC0415 -- keep agent.ssl_verify lazy on startup

    return build_client_ssl_context(ssl_verify=ssl_verify, client_cert=client_cert)


def _resolve_identity_header(server_name: str, config: dict):
    """``identity_header`` ``{name, value_from: "static"|"profile", value}`` → ``(name, value)`` or
    None. Invalid configs warn and are ignored — an identity header must never break the connection.
    ``profile`` resolves once at connect time."""
    raw = config.get("identity_header")
    if raw is None:
        return None

    def _ignore(detail: str, *args):
        logger.warning("MCP server '%s': identity_header " + detail + " — ignoring", server_name, *args)
    if not isinstance(raw, dict):
        return _ignore("must be a mapping with 'name' and 'value'/'value_from' keys (got %s)", type(raw).__name__)
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        return _ignore("requires a non-empty 'name'")
    value_from = (raw.get("value_from") or "static").strip().lower()
    if value_from == "profile":
        from hermes_cli.profiles import get_active_profile_name
        return (name.strip(), get_active_profile_name())
    if value_from != "static":
        return _ignore("value_from must be 'static' or 'profile' (got %r)", value_from)
    value = raw.get("value")
    if not isinstance(value, str) or not value.strip():
        return _ignore("with value_from: static requires a non-empty string 'value'")
    return (name.strip(), value)


def _apply_identity_header(server_name: str, config: dict, headers: dict) -> dict:
    """Merge the identity header into ``headers`` in place; an explicit entry of the same name (any
    casing) wins — never silently override user config."""
    name, value = _resolve_identity_header(server_name, config) or (None, None)
    if name is None:
        return headers
    if any(key.lower() == name.lower() for key in headers):
        logger.debug("MCP server '%s': identity_header '%s' already set via explicit "
                     "headers config — keeping the explicit value", server_name, name)
    else:
        headers[name] = value
    return headers


def _make_redirect_header_stripper(httpx_mod, original_url, *, strict: bool = False,
                                   configured_header_names: set[str] | frozenset[str] = frozenset()):
    """Client factory enforcing the redirect credential boundary: on a cross-origin redirect
    follow-up it strips ``Authorization``; with *strict* (Agent Plugins v1 ``strict_redirect_headers``)
    every configured header (lowercase names in *configured_header_names*) is stripped too — v1 forbids
    forwarding them cross-origin.

    The factory builds ``httpx_mod.AsyncClient(**kwargs)`` — resolved at call time, so the proxy
    ``mounts=`` / ``transport=`` the caller passes reach the SDK's real client class (and anything a
    caller swapped in for it) unchanged — and installs the boundary on that instance's
    ``_build_redirect_request``. This MUST live on ``_build_redirect_request``: ``response.next_request``
    is unset when response event hooks fire (httpx populates it later in the redirect loop), so a
    response hook can never mutate the follow-up; and a *request* hook would fire on non-redirect traffic
    too — the OAuth auth flow yields token/metadata/registration requests through the same client, often
    to a different-origin authorization server whose own credentials must NOT be stripped."""
    origin = (original_url.scheme, original_url.host, original_url.port)

    def _build_client(**kwargs):
        client = httpx_mod.AsyncClient(**kwargs)
        base_build = getattr(type(client), "_build_redirect_request", None)
        if base_build is None:
            raise RuntimeError(
                "httpx AsyncClient has no _build_redirect_request hook; "
                "refusing to return client without redirect credential stripping"
            )

        def _build_redirect_request(request, response):
            next_request = base_build(client, request, response)
            target = next_request.url
            if (target.scheme, target.host, target.port) != origin:
                headers = next_request.headers
                headers.pop("authorization", None)
                headers.pop("Authorization", None)
                for _name in configured_header_names if strict else ():
                    while _name in headers:
                        del headers[_name]
            return next_request

        client._build_redirect_request = _build_redirect_request
        return client

    return _build_client


_MCP_HTTP_MAX_BODY_BYTES = 10 * 1024 * 1024
# An SSE event ends at a blank line: two consecutive line terminators. The spec allows CR,
# LF, or CRLF terminators and permits mixing them, so the boundary is any of \n\n, \r\r,
# \n\r, \r\n\r\n, \r\n\n, \r\n\r, \n\r\n, \r\r\n. "\r\n" alone is ONE terminator, not two:
# the lookahead keeps a plain CRLF line ending from backtracking into a \r + \n boundary.
_SSE_BOUNDARY_RE = re.compile(rb"(?:\r\n|\r(?!\n)|\n){2}")
_SSE_BOUNDARY_CARRY = 3


def _shown_url(url: str) -> str:
    """*url* for error text that reaches the model and ``hermes mcp test``: credential params masked."""
    from agent.redact import redact_sensitive_text
    return redact_sensitive_text(url, redact_url_credentials=True)


def _coerce_rpc_id(rid):
    """The SDK's correlation key (``mcp.shared.dispatcher.coerce_request_id``): a stringified int id is
    the int, so a server echoing ``"7"`` for request 7 still answers it. A bool is never an id."""
    if isinstance(rid, bool) or not isinstance(rid, (int, str)):
        return None
    if isinstance(rid, str):
        try:
            return int(rid)
        except ValueError:
            return rid
    return rid


class _AnswerBook:
    """One HTTP client's outstanding tools/call marks, so an answer that does not ride its own POST still
    finds its request: by JSON-RPC id (a legacy SSE server answers on the GET opened at connect, a JSON
    body may carry any pending id) and by the last SSE event id seen for the request (the SDK resumes a
    request's stream with a GET carrying ``Last-Event-ID`` and takes any answer there as that request's).
    Bounded: an answer that never comes must not grow it forever."""

    _MAX = 256

    def __init__(self) -> None:
        self._by_id: collections.OrderedDict = collections.OrderedDict()
        self._by_event: collections.OrderedDict = collections.OrderedDict()

    @staticmethod
    def _put(table, key, mark) -> None:
        table[key] = mark
        table.move_to_end(key)
        while len(table) > _AnswerBook._MAX:
            table.popitem(last=False)

    def register(self, rid, mark: dict) -> None:
        if (key := _coerce_rpc_id(rid)) is not None:
            mark["rpc_key"] = key
            self._put(self._by_id, key, mark)

    def waiting(self) -> bool:
        return bool(self._by_id)

    def by_id(self, rid) -> Optional[dict]:
        key = _coerce_rpc_id(rid)
        return self._by_id.get(key) if key is not None else None

    def by_event(self, event_id: str) -> Optional[dict]:
        return self._by_event.get(event_id) if event_id else None

    def note_event(self, event_id: str, mark: dict) -> None:
        """The SDK resumes from the LAST event id it saw on the request's stream."""
        if previous := mark.get("event_id"):
            if self._by_event.get(previous) is mark:
                del self._by_event[previous]
        mark["event_id"] = event_id
        self._put(self._by_event, event_id, mark)

    def answered(self, mark: dict) -> None:
        mark["answered"] = True
        if (key := mark.get("rpc_key")) is not None and self._by_id.get(key) is mark:
            del self._by_id[key]
        if (event_id := mark.get("event_id")) and self._by_event.get(event_id) is mark:
            del self._by_event[event_id]


class _AnswerWatch:
    """Reads one response body the way the SDK does and marks the request a genuine answer belongs to.

    The SDK's rules (mcp 2.x ``StreamableHTTPTransport`` / ``sse_client``):

    - On a request's own SSE stream (its POST, or a GET resuming it with ``Last-Event-ID``) any JSON-RPC
      result or error is that request's answer: ``_handle_sse_event`` rewrites its id.
    - A 2xx JSON body is forwarded as is, and any other SSE stream (the legacy transport's GET, the
      standalone GET) too: the session correlates by id, with ``"7"`` and ``7`` one id.
    - A 4xx/5xx JSON body counts only as a JSON-RPC error, which the SDK binds to the request.

    Only bytes the server sent are read here, so the SDK's synthesized closure (``-32000`` when a stream
    ends without an answer) is never an answer. Heartbeats, notifications and requests are not answers.
    This is a side channel: any failure in it (an unsupported encoding, a parse error, a missing piece)
    disables the watch and never reaches the stream the SDK reads, and an unwatched write errs toward an
    uncertain outcome rather than hiding a duplicate."""

    def __init__(self, book: _AnswerBook, own: Optional[dict], status: int, headers, *,
                 sse_only: bool = False) -> None:
        self._book, self._own, self._dead = book, own, True
        self._body = bytearray()
        self._decoder = self._parser = self._adapter = None
        try:
            ctype = headers.get("content-type", "").lower()
            self._sse = ctype.startswith("text/event-stream") and status < 300
            # The SDK reads a GET only as an event stream (``EventSource``), and only after a 2xx.
            self._json = ctype.startswith("application/json") and not sse_only
            self._errors_only = status >= 400  # the SDK reads a refusal's JSON-RPC error, nothing else
            if not (self._sse or self._json):
                return
            from httpx2._decoders import MultiDecoder  # health: allow PLC0415 -- optional MCP SDK extra
            from httpx2._sse import _SSEParser  # health: allow PLC0415 -- optional MCP SDK extra
            from mcp_types import (  # health: allow PLC0415 -- optional MCP SDK extra
                JSONRPCError, JSONRPCResponse, jsonrpc_message_adapter)
            codings = [c.strip().lower() for c in headers.get("content-encoding", "").split(",") if c.strip()]
            self._decoder = MultiDecoder(codings) if codings else None
            self._parser = _SSEParser() if self._sse else None
            self._text = codecs.getincrementaldecoder("utf-8")("replace")
            self._adapter, self._error_type = jsonrpc_message_adapter, JSONRPCError
            self._answers = (JSONRPCResponse, JSONRPCError)
            self._dead = False
        except Exception:
            logger.debug("MCP answer watch unavailable", exc_info=True)

    def _settled(self) -> bool:
        return self._dead or (self._own is not None and bool(self._own.get("answered")))

    def feed(self, raw: bytes) -> None:
        if self._settled():
            return
        try:
            self._take(b"".join(self._decoder.decode(raw)) if self._decoder is not None else raw)
        except Exception:
            self._dead = True
            logger.debug("MCP answer watch disabled", exc_info=True)

    def close(self) -> None:
        if self._settled():
            return
        try:
            if self._decoder is not None:
                self._take(b"".join(self._decoder.flush()))
            if self._parser is not None:
                for sse in self._parser.flush():
                    self._event(sse)
            elif self._json:
                self._check(bytes(self._body), own_stream=self._errors_only)
        except Exception:
            logger.debug("MCP answer watch disabled", exc_info=True)
        self._dead = True

    def _take(self, data: bytes) -> None:
        if self._parser is not None:
            for sse in self._parser.decode(self._text.decode(data)):
                self._event(sse)
        elif self._json:
            self._body += data

    def _event(self, sse) -> None:
        if self._own is not None and sse.id:
            self._book.note_event(sse.id, self._own)  # where the SDK would resume this request
        if sse.event == "message" and sse.data:
            self._check(sse.data, own_stream=self._own is not None)

    def _check(self, data, *, own_stream: bool) -> None:
        if not data or not (own_stream or self._book.waiting()):
            return
        adapter = self._adapter
        if adapter is None:
            return
        try:
            message = adapter.validate_json(data, by_name=False)
        except ValueError:  # pydantic's ValidationError is a ValueError: the SDK's own parse fails too
            return
        if not isinstance(message, self._error_type if self._errors_only else self._answers):
            return
        mark = self._own if own_stream else self._book.by_id(message.id)
        if mark is not None and not mark.get("answered"):
            self._book.answered(mark)


def _make_mcp_body_cap_transport(httpx_mod, inner_transport, limit: int = _MCP_HTTP_MAX_BODY_BYTES):
    """Wrap ``inner_transport`` so every response body is size-capped. ``httpx_mod`` must be the SDK's
    own httpx module (``sdk_httpx()``): the transport is handed to that SDK's ``AsyncClient``."""

    class _SentStream(httpx_mod.AsyncByteStream):
        """A tools/call request body: once the connection has taken its last byte, the request is sent.
        A connect failure, or a write that times out mid-body, leaves nothing the server could act on."""

        def __init__(self, inner, mark: dict):
            self._inner, self._mark = inner, mark

        async def __aiter__(self):
            if hasattr(self._inner, "__aiter__"):
                async for chunk in self._inner:
                    yield chunk
            else:
                for chunk in self._inner:
                    yield chunk
            self._mark["sent"] = True

        async def aclose(self):
            if callable(close := getattr(self._inner, "aclose", None)):
                await close()

    class _CappedStream(httpx_mod.AsyncByteStream):
        def __init__(self, inner, is_sse: bool, url: str, watch: Optional[_AnswerWatch] = None):
            self._inner, self._is_sse, self._url, self._watch = inner, is_sse, url, watch

        def _reject(self, kind: str):
            return httpx_mod.ReadError(f"MCP {kind} exceeds {limit} bytes (from {_shown_url(self._url)})")

        async def __aiter__(self):
            async for chunk in self._capped():
                if self._watch is not None:
                    self._watch.feed(chunk)  # before the SDK sees it: an answer is noted first (never raises)
                yield chunk
            if self._watch is not None:
                self._watch.close()

        async def _capped(self):
            counted = 0
            tail = b""
            async for chunk in self._inner:
                if self._is_sse:
                    window = tail + chunk
                    pos = 0
                    for match in _SSE_BOUNDARY_RE.finditer(window):
                        end = match.end()
                        if end <= len(tail):
                            continue
                        if counted + end - max(pos, len(tail)) > limit:
                            raise self._reject("SSE event")
                        counted, pos = 0, end
                    counted += len(window) - max(pos, len(tail))
                    tail = window[-_SSE_BOUNDARY_CARRY:]
                else:
                    counted += len(chunk)
                if counted > limit:
                    raise self._reject("SSE event" if self._is_sse else "HTTP response")
                yield chunk

        async def aclose(self):
            await self._inner.aclose()

    class _BodyCapTransport(httpx_mod.AsyncBaseTransport):
        def __init__(self, inner):
            self._inner = inner
            # Per client: a legacy SSE answer, or a resumed stream, reaches the request through it.
            # POSTs and GETs of one server share a URL scheme, so they share this transport (or mount).
            self._book = _AnswerBook()

        def _watch(self, request, response, mark: Optional[dict]) -> Optional[_AnswerWatch]:
            if mark is None and request.method == "GET":
                # The SDK resuming a request's own stream (``Last-Event-ID``), else a stream that may carry
                # any pending request's answer (the legacy transport's, or the standalone GET).
                resumed = self._book.by_event(request.headers.get("last-event-id", ""))
                return _AnswerWatch(self._book, resumed, response.status_code, response.headers, sse_only=True)
            if mark is None:
                return None
            return _AnswerWatch(self._book, mark, response.status_code, response.headers)

        async def handle_async_request(self, request):
            wire = _TOOL_CALL_WIRE.get()
            rid = _tools_call_id(request) if wire else None
            mark = wire.get(rid) if wire and rid is not None else None
            if mark is not None:
                self._book.register(rid, mark)
                request.stream = _SentStream(request.stream, mark)
            response = await self._inner.handle_async_request(request)
            declared = response.headers.get("content-length")
            with contextlib.suppress(ValueError):
                if declared is not None and int(declared) > limit:
                    await response.aclose()
                    raise httpx_mod.ReadError(f"MCP HTTP response declares Content-Length {declared} > {limit} "
                                              f"bytes cap (from {_shown_url(str(request.url))})")
            is_sse = "text/event-stream" in response.headers.get("content-type", "").lower()
            try:
                watch = self._watch(request, response, mark)
            except Exception:  # a side channel: never fail the request it watches
                logger.debug("MCP answer watch unavailable", exc_info=True)
                watch = None
            response.stream = _CappedStream(response.stream, is_sse, str(request.url), watch)
            return response

        async def aclose(self):
            await self._inner.aclose()

    return _BodyCapTransport(inner_transport)


_EXC_TRAVERSAL_MAX_NODES = 10_000


def _exc_children(exc: BaseException) -> list[BaseException]:
    """A group's sub-exceptions (if any) followed by ``__cause__``/``__context__`` when they are exceptions — a
    group raised inside an ``except`` block carries the caught error as ``__context__``, so the chain is never
    skipped."""
    nested = getattr(exc, "exceptions", None) or ()
    return [*nested, *(c for c in (exc.__cause__, exc.__context__) if isinstance(c, BaseException))]


def _iter_exception_nodes(exc: BaseException) -> list[BaseException]:
    """Pre-order, left-to-right walk of an exception tree/chain, each node once. ``__cause__``/``__context__``
    can point back at an ancestor (a raised-and-caught pair does this routinely, e.g. the same OAuth error
    raised on the Streamable-HTTP attempt and again on the SSE fallback), so a naive recursive walk dies with
    RecursionError and hides the real connect error; the visited set breaks cycles, the budget bounds acyclic
    blow-ups."""
    stack = [exc]
    seen: set[int] = set()
    ordered: list[BaseException] = []
    while stack and len(ordered) < _EXC_TRAVERSAL_MAX_NODES:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        ordered.append(current)
        stack.extend(reversed(_exc_children(current)))
    return ordered


def _format_connect_error(exc: BaseException) -> str:
    """Render nested MCP connection errors into an actionable short message."""
    nodes = _iter_exception_nodes(exc)

    def _find_missing() -> Optional[str]:
        for current in nodes:
            if isinstance(current, FileNotFoundError):
                if getattr(current, "filename", None):
                    return str(current.filename)
                match = re.search(r"No such file or directory: '([^']+)'", str(current))
                if match:
                    return match.group(1)
        return None

    def _flatten_messages() -> list[str]:
        messages: list[str] = []
        for current in nodes:
            # A group's own str() is opaque — only its children speak; a message-less leaf still names its type.
            text = "" if getattr(current, "exceptions", None) else str(current).strip()
            if text:
                messages.append(text)
            elif not _exc_children(current):
                messages.append(current.__class__.__name__)
        return messages or [exc.__class__.__name__]

    abi = next((node for node in nodes if isinstance(node, NodeAbiMismatchError)), None)
    if abi is not None:
        return _sanitize_error(str(abi))
    missing = _find_missing()
    if not missing:
        return _sanitize_error("; ".join(list(dict.fromkeys(_flatten_messages()))[:3]))
    message = f"missing executable '{missing}'"
    if os.path.basename(missing) in {"npx", "npm", "node"}:
        message += (" (ensure Node.js is installed and PATH includes its bin directory, "
                    "or set mcp_servers.<name>.command to an absolute path and include "
                    "that directory in mcp_servers.<name>.env.PATH)")
    return _sanitize_error(message)


def _optional_types(module: str, *names: str) -> list:
    """``[module.name, ...]`` or ``[]`` when the module/attribute is unavailable."""
    try:
        mod = importlib.import_module(module)
        return [getattr(mod, name) for name in names]
    except (ImportError, AttributeError):
        return []


_AUTH_ERROR_TYPES: Optional[tuple] = None


def _get_auth_error_types() -> tuple:
    """Cached ``(auth_types, http_status_types)``: SDK ``OAuthFlowError``/``OAuthTokenError`` (+ legacy
    ``UnauthorizedError``), our ``OAuthNonInteractiveError``, and ``HTTPStatusError`` from both httpx
    flavours — a 401 may come from the SDK's own stack (``httpx2`` on mcp >= 2.0) or Hermes' pinned
    ``httpx``; the classes are unrelated and still need the 401 check in :func:`_is_auth_error`."""
    from tools.mcp import connection as _conn  # health: allow PLC0415 -- avoid connection<->errors cycle
    global _AUTH_ERROR_TYPES
    if not (_AUTH_ERROR_TYPES and _AUTH_ERROR_TYPES[0]):
        sdk_mod = _conn.sdk_httpx()
        http_types = tuple(dict.fromkeys(
            ([sdk_mod.HTTPStatusError] if sdk_mod is not None else []) + _optional_types("httpx", "HTTPStatusError")))
        auth_types = (*_optional_types("mcp.client.auth", "OAuthFlowError", "OAuthTokenError"),
                      *_optional_types("mcp.client.auth", "UnauthorizedError"),  # older SDKs
                      *_optional_types("tools.mcp.auth", "OAuthNonInteractiveError"), *http_types)
        _AUTH_ERROR_TYPES = (auth_types, http_types)
    return _AUTH_ERROR_TYPES


def _is_auth_error(exc: BaseException) -> bool:
    """True if ``exc`` indicates an MCP OAuth failure; ``HTTPStatusError`` counts only with status 401."""
    auth_types, http_types = _get_auth_error_types()
    if not isinstance(exc, auth_types):
        return False
    return getattr(exc.response, "status_code", None) == 401 if isinstance(exc, http_types) else True


_SESSION_EXPIRED_MARKERS: tuple = (
    "invalid or expired session", "expired session", "session expired", "session not found",
    "unknown session", "session terminated", "closedresourceerror", "closed resource",
    "transport is closed", "connection closed", "broken pipe", "end of file")

# The TS SDK's Streamable-HTTP session gate answers a session id a restarted server no longer knows
# (README session example) or never initialized (its transport) with HTTP 400 and exactly these JSON-RPC
# errors. Matched on code AND whole message: the same words inside another error (an -32602 whose text
# quotes them) are an application answer, and stdio has no session gate at all.
_TS_SESSION_GATE_CODE = -32000
_TS_SESSION_GATE_MESSAGES = frozenset({"bad request: no valid session id provided", "bad request: server not initialized"})


def _is_session_expired_error(exc: BaseException) -> bool:
    """True if ``exc`` looks like a transport session expiry (Streamable-HTTP servers GC session state on idle TTL /
    restart / pod rotation while the OAuth token stays valid) — the fix is a transport reconnect, not an OAuth
    refresh. Every node ``_iter_exception_nodes`` reaches is inspected so an InterruptedError anywhere overrides
    transport markers; the chain walk matters because SDK wrappers raise a generic RuntimeError *from* a
    message-less ClosedResourceError."""
    # AnyIO stream exceptions are often message-less, so type checks complement marker matching.
    transport_error_types = tuple(_optional_types("anyio", "BrokenResourceError", "ClosedResourceError", "EndOfStream"))
    found = False
    for current in _iter_exception_nodes(exc):
        if isinstance(current, InterruptedError):
            return False
        # Messages vary across SDK versions/servers: a narrow allow-list of stable substrings avoids false positives.
        msg = str(current).lower()
        err_code = getattr(getattr(current, "error", None), "code", None)
        found = (
            found
            or err_code == 404
            or isinstance(current, transport_error_types)
            or any(m in msg for m in _SESSION_EXPIRED_MARKERS)
        )
    return found


def _is_ts_session_gate_error(exc: BaseException) -> bool:
    """True if ``exc`` carries the TS SDK's HTTP session-gate rejection (see ``_TS_SESSION_GATE_MESSAGES``).
    Only meaningful for an HTTP transport; the caller checks that."""
    for current in _iter_exception_nodes(exc):
        error = getattr(current, "error", None)
        if (getattr(error, "code", None) == _TS_SESSION_GATE_CODE
                and str(getattr(error, "message", "")).strip().lower() in _TS_SESSION_GATE_MESSAGES):
            return True
    return False


LivenessKind = _Literal["static", "server_json", "interactive_session"]
LivenessState = _Literal[
    "app_not_running",
    "hermes_not_connected",
    "endpoint_unavailable",
    "no_interactive_session",
    "version_too_old",
    "missing_app",
    "unsupported_gpu",
]
Retry = _Literal["after_user_action", "never_here"]


@dataclass(frozen=True)
class Liveness:
    kind: LivenessKind
    path: str = ""
    url_field: str = "http"
    token_field: str = "token"
    pid_field: str = "pid"

    def app_definition(self, definition: AppDef) -> AppDef:
        if self.kind != "server_json":
            return definition
        return _dc_replace(
            definition,
            liveness_kind="server_json",
            liveness_path=self.path,
            liveness_pid_key=self.pid_field,
            liveness_url_key=self.url_field,
            liveness_token_key=self.token_field,
        )


@dataclass(frozen=True)
class Status:
    state: LivenessState
    availability: Availability
    liveness: Liveness
    user_action: str
    retry: Retry


def parse_liveness(raw: Any) -> Liveness:
    """Parse one portable-plugin liveness declaration."""
    if not isinstance(raw, dict):
        raise ValueError("liveness must be an object")
    kind = raw.get("kind")
    if kind == "static":
        if set(raw) != {"kind"}:
            raise ValueError("static liveness only accepts 'kind'")
        return Liveness("static")
    if kind == "interactive_session":
        if set(raw) != {"kind"}:
            raise ValueError("interactive_session liveness only accepts 'kind'")
        return Liveness("interactive_session")
    if kind != "server_json":
        raise ValueError(f"unknown liveness kind: {kind!r}")
    if set(raw) - {"kind", "path", "fields"}:
        raise ValueError("server_json liveness has unknown fields")
    path = raw.get("path")
    fields_raw = raw.get("fields")
    if fields_raw is not None and not isinstance(fields_raw, dict):
        raise ValueError("server_json liveness fields must be an object")
    fields = {"url": "http", "token": "token", "pid": "pid", **(fields_raw or {})}
    if not isinstance(path, str) or not path.strip():
        raise ValueError("server_json liveness requires a non-empty path")
    if not location_is_rooted(path.strip(), facts.os_family()):
        raise ValueError(
            "server_json liveness path must be absolute or start with ~ / %VAR% / $VAR,"
            " without '..' or a URL scheme")
    if set(fields) != {"url", "token", "pid"}:
        raise ValueError("server_json liveness fields may only override url, token, and pid")
    if any(not isinstance(value, str) or not value.strip() for value in fields.values()):
        raise ValueError("server_json liveness field names must be non-empty strings")
    if any(not KEY_NAME_RE.fullmatch(value.strip()) for value in fields.values()):
        raise ValueError("server_json liveness field names must be simple key names")
    return Liveness(
        "server_json",
        path=path.strip(),
        url_field=fields["url"].strip(),
        token_field=fields["token"].strip(),
        pid_field=fields["pid"].strip(),
    )


def liveness_for(server_name: str) -> Liveness:
    """Return a server's registered liveness declaration, defaulting to static."""
    try:
        from hermes_cli.agent_plugins import liveness_for as registered_liveness
    except ImportError:
        return Liveness("static")
    raw = registered_liveness(server_name)
    if raw is None:
        return Liveness("static")
    try:
        return parse_liveness(raw)
    except ValueError as exc:
        logger.warning("MCP server '%s' has an invalid liveness declaration (%s); treating it as static", server_name, exc)
        return Liveness("static")


def _action(state: LivenessState, app_name: str, gpu_label: str) -> tuple[str, Retry]:
    actions: dict[LivenessState, tuple[str, Retry]] = {
        "app_not_running": (f"Start {app_name}, then try again.", "after_user_action"),
        "hermes_not_connected": (f"Reconnect {app_name} in Hermes, then try again.", "after_user_action"),
        "endpoint_unavailable": (f"Open {app_name} and enable its local connection, then try again.", "after_user_action"),
        "no_interactive_session": (f"Open an interactive desktop session and start {app_name}, then try again.", "never_here"),
        "version_too_old": (f"Update {app_name}, then try again.", "after_user_action"),
        "missing_app": (f"Install {app_name}, then try again.", "after_user_action"),
        "unsupported_gpu": (f"Use {app_name} on a machine with {gpu_label}.", "never_here"),
    }
    return actions[state]


_AVAILABILITY_PROBLEMS: dict[str, LivenessState] = {
    "missing_app": "missing_app",
    "unsupported_os": "missing_app",
    "unsupported_gpu": "unsupported_gpu",
    "version_too_old": "version_too_old",
}


def availability_problem(available: Availability) -> LivenessState | None:
    """The unavailable state an install-time availability verdict maps to; None when it is not a problem."""
    return _AVAILABILITY_PROBLEMS.get(available.state)


def status(server_name: str) -> Status | None:
    """Return the current unavailable state for a registered declaration."""
    decl = declaration.lookup(server_name)
    if decl is None:
        return None
    available = availability(decl)
    live = liveness_for(server_name)
    problem = availability_problem(available)
    if problem is not None:
        state: LivenessState = problem
    elif live.kind == "interactive_session" and not facts.interactive_session():
        state = "no_interactive_session"
    elif live.kind == "server_json":
        definition = decl.app_for(facts.os_family())
        if definition is None:
            state = "missing_app"
        else:
            probe = AppResolver(live.app_definition(definition)).probe(
                AppResolver(live.app_definition(definition)).locate(), effort=Effort.LOCAL
            )
            if probe.running.value is not True:
                state = "app_not_running"
            elif probe.endpoint.state is not CheckState.PRESENT:
                state = "endpoint_unavailable"
            else:
                state = "hermes_not_connected"
    else:
        state = "hermes_not_connected"
    action, retry = _action(state, decl.name, declaration.gpu_label(decl.required_gpu))
    return Status(state, available, live, action, retry)


def describe(decl: declaration.Declaration, available: Availability, liveness_state: LivenessState,
             display_name: str | None = None) -> str:
    """Compose one unavailable-state sentence with one user action.

    ``display_name`` overrides the declaration's slug when the caller knows the plugin's
    catalog/manifest title — the Plugins tab does, and a raw slug reads like an error code."""
    app_name = display_name or decl.name
    gpu = declaration.gpu_label(decl.required_gpu)
    action, _retry = _action(liveness_state, app_name, gpu)
    if liveness_state == "missing_app" and available.state == "unsupported_os":
        reason = f"{app_name} is not supported on this operating system."
        action = "Use a supported operating system."
    elif liveness_state == "missing_app":
        reason = f"{app_name} is not installed."
        if available.min_version:
            action = f"Install {app_name} {available.min_version} or newer, then try again."
    elif liveness_state == "unsupported_gpu":
        reason = f"{app_name} needs {gpu}; none was found on this machine."
    elif liveness_state == "version_too_old":
        found = f" version {available.version}" if available.version else ""
        minimum = f"; version {available.min_version} or newer is required" if available.min_version else ""
        reason = f"{app_name}{found} is too old{minimum}."
    elif liveness_state == "no_interactive_session":
        reason = f"{app_name} needs an interactive desktop session."
    elif liveness_state == "endpoint_unavailable":
        reason = f"{app_name}'s local endpoint is unavailable."
    elif liveness_state == "hermes_not_connected":
        reason = f"{app_name}'s MCP connection is missing."
    else:
        reason = f"{app_name} is not running."
    return f"{reason} {action}"


def unavailable_details(server_name: str) -> tuple[declaration.Declaration, Status, str] | None:
    """Return declaration, structured state, and its composed sentence."""
    decl = declaration.lookup(server_name)
    current = status(server_name)
    if decl is None or current is None:
        return None
    return decl, current, describe(decl, current.availability, current.state)
