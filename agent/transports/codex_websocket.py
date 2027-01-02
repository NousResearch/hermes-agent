"""Persistent WebSocket for the ChatGPT-login Codex ``/responses`` route, with HTTP as the fallback.

``open_responses_stream`` stands in for ``client.responses.create(stream=True)``: it returns an iterator of
the same SDK event objects. Each agent object owns one :class:`CodexSocket`, reused across steps and turns.
When a request is provably the previous request plus the previous response's output plus new items, only
the new items are sent with ``previous_response_id`` (the server keeps that response for the life of the
connection, so ``store: false`` holds); any difference resends the full input on the same socket.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import weakref
from types import SimpleNamespace
from typing import Any, NamedTuple, Optional

import httpx
from openai import APIError, OpenAI
from openai.types.responses import ResponseStreamEvent
from websockets.exceptions import WebSocketException
from websockets.protocol import State
from websockets.sync.client import connect

from agent.agent_runtime_helpers import _shutdown_socket
from agent.codex_headers import codex_agent_flag, is_official_codex_base_url
from agent.process_bootstrap import _get_proxy_for_base_url
from agent.ssl_verify import resolve_httpx_verify

logger = logging.getLogger(__name__)

_BETA = "responses_websockets=2026-02-06"
_MAX_FAILURES = 2  # then this agent stays on HTTP
_OPEN_TIMEOUT = 10.0
_FIRST_FRAME_TIMEOUT = 30.0  # the server answers a request within ~0.3 s, before any model work
_MAX_AGE = 55 * 60.0  # the server closes a connection after 60 minutes
_MAX_IDLE = 10 * 60.0
_PROBE_IDLE = 20.0  # HTTP drops a pooled connection after this long; here a ping proves it alive
_PROBE_TIMEOUT = 2.0
# ``responses.create`` arguments that are not body fields; ``extra_body`` is merged into the body.
_SDK_ONLY = frozenset({"stream", "timeout", "extra_headers", "extra_body", "extra_query"})
_NOT_OUTPUT = frozenset({"response.created", "response.queued", "response.in_progress", "keepalive"})
_TERMINAL = frozenset({"response.completed", "response.incomplete", "response.failed"})
# Connection-state errors HTTP cannot produce: they are transport failures, never shown to the caller.
_CONNECTION_ERRORS = frozenset({"previous_response_not_found", "websocket_connection_limit_reached"})


class _SocketDropped(Exception):
    """The server answered with an error that HTTP must answer instead."""


class _Sent(NamedTuple):
    """What the server holds for ``response_id``: the request it answered and the items it produced."""

    response_id: str
    fields: str  # digest of every non-input field
    items: list[str]  # digest per input item
    output: list[dict[str, Any]]


def _digest(value: Any) -> str:
    return hashlib.blake2b(json.dumps(value).encode(), digest_size=16).hexdigest()


def _replays(produced: Any, replayed: Any) -> bool:
    """Whether ``replayed`` is the input form of the item the server ``produced``: equal, except that the
    replay may leave out ``id``/``status`` and fields that carry nothing (empty ``annotations``...)."""
    if isinstance(produced, dict) and isinstance(replayed, dict):
        return all(
            _replays(produced[key], replayed[key]) if key in produced and key in replayed
            else key in ("id", "status") or not (produced.get(key) or replayed.get(key))
            for key in produced.keys() | replayed.keys())
    if isinstance(produced, list) and isinstance(replayed, list):
        return len(produced) == len(replayed) and all(map(_replays, produced, replayed))
    return type(produced) is type(replayed) and produced == replayed


class CodexSocket:
    """One agent's connection: at most one request at a time, never shared between agents."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conn: Any = None
        self._key: Any = None  # URL, connection-scoped headers (credential included), proxy, TLS
        self._opened_at = self._used_at = 0.0
        self._sent: Optional[_Sent] = None
        self._active: Optional[_SocketStream] = None
        self.failures = 0

    def claim(self, stream: _SocketStream) -> bool:
        with self._lock:
            if self._active is not None or self.failures >= _MAX_FAILURES:
                return False
            self._active = stream
            return True

    def connection(self, stream: _SocketStream) -> Any:
        """The live connection for ``stream``'s handshake key, reconnecting when it cannot be reused."""
        url, headers, proxy, ca_cert, ssl_verify = stream.key
        # Relay gives each request a new traceparent. Send it on the upgrade, but don't
        # discard the socket's previous_response_id just because the span changed.
        stable_headers = tuple((name, None if name == "traceparent" else value) for name, value in headers)
        reuse_key = (url, stable_headers, proxy, ca_cert, ssl_verify)
        previous = self._conn
        reason = self._stale_reason(previous, reuse_key)
        if reason is None:
            return previous
        self._drop(previous)
        started = time.monotonic()
        tls = httpx.create_ssl_context(resolve_httpx_verify(ca_bundle=ca_cert, ssl_verify=ssl_verify, base_url=url)) \
            if url.startswith("wss:") else None
        # No flow control: a paused reader thread would not notice a shutdown. No keepalive thread: see _PROBE_IDLE.
        conn = connect(url, ssl=tls, proxy=proxy, additional_headers=dict(headers), user_agent_header=None,
                       open_timeout=_OPEN_TIMEOUT, ping_interval=None, max_size=None, max_queue=None)
        with self._lock:
            if self._active is not stream:  # aborted during the handshake
                _shutdown_socket(conn.socket)
                raise ConnectionError("request aborted while connecting")
            self._conn, self._key, self._opened_at, self._sent = conn, reuse_key, time.monotonic(), None
        logger.info("Codex WebSocket connected in %.2fs (%s)", self._opened_at - started, reason)
        return conn

    def _stale_reason(self, conn: Any, key: Any) -> Optional[str]:
        now = time.monotonic()
        if conn is None:
            return "none open"
        if key != self._key:
            return "credential, headers or route changed"
        if conn.state is not State.OPEN:
            return "closed by the server"
        if now - self._opened_at > _MAX_AGE:
            return "connection age"
        idle = now - self._used_at
        if idle > _MAX_IDLE:
            return "idle"
        try:
            if idle > _PROBE_IDLE and not conn.ping().wait(_PROBE_TIMEOUT):
                return "no answer to a ping"
        except (WebSocketException, OSError):
            return "closed by the server"
        return None

    def payload(self, body: dict[str, Any], stream: _SocketStream) -> str:
        """The ``response.create`` frame: only the new items when the server already holds the rest."""
        items, sent = body["input"], self._sent
        stream.items = [_digest(item) for item in items]
        stream.fields = _digest({key: value for key, value in body.items() if key != "input"})
        frame = {"type": "response.create", **body}
        start = 0
        if sent is not None and sent.fields == stream.fields and "previous_response_id" not in body:
            prefix, end = len(sent.items), len(sent.items) + len(sent.output)
            if (end < len(items) and stream.items[:prefix] == sent.items
                    and all(map(_replays, sent.output, items[prefix:end]))):
                start = end
                frame.update(previous_response_id=sent.response_id, input=items[end:])
        text = json.dumps(frame, ensure_ascii=False)
        logger.info("Codex WebSocket request: %s, sent %d of %d input items (%d bytes)",
                    "incremental" if start else "full", len(items) - start, len(items), len(text))
        return text

    def finish(self, stream: _SocketStream, response_id: Any) -> None:
        """``stream`` reached its terminal event: keep the connection for the next request."""
        with self._lock:
            if self._active is stream:
                self._active, self._used_at = None, time.monotonic()
                self._sent = _Sent(response_id, stream.fields, stream.items, stream.output) if response_id else None

    def release(self, stream: _SocketStream) -> bool:
        """End ``stream`` before its terminal event. Leftover frames would reach the next request, so the
        connection goes too. False when ``stream`` was aborted or had already finished."""
        with self._lock:
            if self._active is not stream:
                return False
            self.close()
            return True

    def abort(self, client: Any, reason: str) -> int:
        """Stop the request running on ``client`` from any thread; returns the sockets shut down."""
        with self._lock:
            if self._active is None or self._active.client is not client:
                return 0
            if reason.endswith("_kill"):  # a watchdog gave up on the connection, not the user
                self.failures += 1
            return self.close()

    def close(self) -> int:
        """Drop the connection and whatever runs on it; the next request opens a fresh one."""
        with self._lock:
            self._active = None
            return self._drop(self._conn)

    def _drop(self, conn: Any) -> int:
        """Shut the TCP socket down; the connection's own reader thread then closes the descriptor."""
        with self._lock:
            if conn is None or conn is not self._conn:
                return 0
            self._conn = self._sent = None
            _shutdown_socket(conn.socket)
            return 1


class _SocketStream:
    """One request's events. A failure before the first model output replays the request once over HTTP."""

    def __init__(self, link: CodexSocket, client: OpenAI, kwargs: dict[str, Any], body: dict[str, Any], key: Any) -> None:
        self.client, self.key = client, key
        self.fields, self.items, self.output = "", [], []
        self._link, self._kwargs, self._body = link, kwargs, body
        timeout = kwargs.get("timeout") or client.timeout
        self._read_timeout = timeout.read if isinstance(timeout, httpx.Timeout) else timeout
        self._conn: Any = None
        self._http: Any = None  # the SDK stream that took over
        self._first: Optional[dict[str, Any]] = None
        self._output_started = self._done = False
        self._response = httpx.Response(200, request=httpx.Request("POST", key[0]))

    @property
    def response(self) -> Any:
        """The SDK stream's ``response``: callers reach the raw socket through it to unblock a read."""
        return self._response if self._http is None else self._http.response

    def open(self) -> bool:
        """Send the request and wait for its first event, as an HTTP open waits for the headers.
        False when the caller must send it over HTTP; an API error frame raises as its HTTP version."""
        try:
            self._conn = self._link.connection(self)
            self._response.extensions["network_stream"] = SimpleNamespace(_sock=self._conn.socket)
            self._conn.send(self._link.payload(self._body, self))
            timeout = min(self._read_timeout or _FIRST_FRAME_TIMEOUT, _FIRST_FRAME_TIMEOUT)
            self._first = self._receive(timeout)
        except APIError:
            raise
        except Exception as exc:  # health: allow BLE001 -- whatever the socket did, HTTP can still serve this
            self._failed(exc)
            return False
        return True

    def __iter__(self) -> _SocketStream:
        return self

    def __next__(self) -> Any:
        if self._http is not None:
            return next(self._http)
        event, self._first = self._first, None
        if event is None:
            if self._done:
                raise StopIteration
            try:
                event = self._receive(self._read_timeout)
            except APIError:
                raise
            except Exception as exc:  # health: allow BLE001 -- as in open(); _failed re-raises after output
                self._failed(exc)
                self._http = self.client.responses.create(**self._kwargs)
                return next(self._http)
        return self.client._process_response_data(data=event, cast_to=ResponseStreamEvent, response=self._response)

    def _receive(self, timeout: Optional[float]) -> dict[str, Any]:
        """Next Responses event; connection metadata (``codex.rate_limits``, timings) has no HTTP counterpart."""
        while True:
            event = json.loads(self._conn.recv(timeout))
            kind = str(event.get("type") or "")
            if kind.startswith(("codex.", "responsesapi.")):
                timeout = self._read_timeout
                continue
            if kind == "error":
                self._raise_error(event)
            self._output_started = self._output_started or kind not in _NOT_OUTPUT
            if kind == "response.output_item.done":
                self.output.append(event["item"])
            elif kind in _TERMINAL:
                self._done = True
                self._link.finish(self, event["response"].get("id") if kind == "response.completed" else None)
            return event

    def _raise_error(self, event: dict[str, Any]) -> None:
        """Raise what the SDK raises for the same error over HTTP: a status error, else its stream error."""
        error: dict[str, Any] = event.get("error") or {}
        code, status = error.get("code") or event.get("code"), event.get("status") or event.get("status_code")
        if code in _CONNECTION_ERRORS:
            raise _SocketDropped(code)
        if status == 400 and code is None and not self._output_started:
            # The socket words a rejected field differently and leaves out ``code`` and ``param``, which error
            # recovery reads; nothing ran, so HTTP repeats the refusal in its own form.
            raise _SocketDropped(f"request refused without an error code: {error.get('message')}")
        self._link.release(self)
        if isinstance(status, int) and status >= 400 and not self._output_started:
            headers = {str(k): str(v) for k, v in (event.get("headers") or {}).items()}
            body = {k: v for k, v in event.items() if k not in ("type", "status", "status_code", "headers")}
            raise self.client._make_status_error_from_response(
                httpx.Response(status, headers=headers, json=body, request=self._response.request))
        if error:
            raise APIError(error.get("message") or "An error occurred during streaming",
                           request=self._response.request, body=error)
        # A bare error event is raised by the stream consumer, as it is for HTTP.

    def _failed(self, exc: Exception) -> None:
        """Return only when the same request may go out over HTTP: nothing was generated and nobody stopped it."""
        if not self._link.release(self):
            raise httpx.ReadError("Codex WebSocket request aborted") from exc
        self._link.failures += 1
        logger.warning("Codex WebSocket failed %s the first output (failure %d of %d): %s: %s",
                       "after" if self._output_started else "before", self._link.failures, _MAX_FAILURES,
                       type(exc).__name__, exc)
        if self._output_started:
            dropped = httpx.ReadTimeout if isinstance(exc, TimeoutError) else httpx.RemoteProtocolError
            raise dropped(f"Codex WebSocket dropped mid-response: {exc}") from exc

    def close(self) -> None:
        if self._http is not None:
            self._http.close()
        else:
            self._link.release(self)


def _handshake_key(agent: Any, client: Any, extra_headers: dict[str, Any]) -> Optional[tuple]:
    """URL, headers and connection settings of the HTTP request, or None when the socket cannot honour them."""
    from hermes_cli.plugins import has_hook
    base_url = str(client.base_url).rstrip("/")
    settings = vars(agent).get("_client_kwargs") or {}
    proxy = _get_proxy_for_base_url(base_url)
    if (not is_official_codex_base_url(base_url) or "http_client" in settings
            or (proxy and not proxy.startswith("http://"))  # websockets needs an extra package or TLS-in-TLS setup
            or has_hook("llm_http_response")):  # those plugins read HTTP response headers
        return None
    # The SDK marks a removed header with an ``Omit`` object, so only strings are sent.
    headers = {name.lower(): value for name, value in {**client.auth_headers, **client.default_headers, **extra_headers}.items()
               if isinstance(value, str) and name.lower() not in ("accept", "content-type")}
    headers["openai-beta"] = _BETA
    return (base_url.replace("http", "ws", 1) + "/responses", tuple(sorted(headers.items())), proxy,
            settings.get("ssl_ca_cert"), settings.get("ssl_verify"))


def _socket_stream(agent: Any, client: Any, kwargs: dict[str, Any]) -> Optional[_SocketStream]:
    if (not isinstance(client, OpenAI) or agent.provider != "openai-codex" or kwargs.get("extra_query")
            or not codex_agent_flag("codex_websocket")):
        return None
    key = _handshake_key(agent, client, kwargs.get("extra_headers") or {})
    body = {**{k: v for k, v in kwargs.items() if k not in _SDK_ONLY}, **(kwargs.get("extra_body") or {})}
    if key is None or not isinstance(body.get("input"), list):
        return None
    try:
        json.dumps(body, ensure_ascii=False).encode()
    except (TypeError, ValueError):  # not wire data, or text the HTTP path rejects before sending
        return None
    link = vars(agent).get("_codex_socket")
    if link is None:
        link = agent._codex_socket = CodexSocket()
        weakref.finalize(agent, link.close).atexit = False  # an agent dropped without close()
    stream = _SocketStream(link, client, kwargs, body, key)
    return stream if link.claim(stream) else None


def open_responses_stream(agent: Any, client: Any, **kwargs: Any) -> Any:
    """``client.responses.create(**kwargs)``, over the agent's WebSocket when this request can use it."""
    stream = _socket_stream(agent, client, kwargs)
    if stream is not None and stream.open():
        agent.last_served_model = None  # what the HTTP response hook records for this route
        return stream
    return client.responses.create(**kwargs)
