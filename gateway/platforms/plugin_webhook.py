"""Receive webhooks for a plugin transport. Hermes owns the socket; the transport gets plain request data.

``PlatformTraits.webhook`` declares the endpoint. The default profile's opens its own port. Another profile's is
served at ``/p/<profile>/`` on the shared listener (``shared_ingress``). Nothing here authenticates a request.
"""

import asyncio
import contextlib
import logging
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gateway.platform_adapter import RouteResponse, WebhookRequest, WebhookTransport
from gateway.platforms.shared_ingress import bind_listener, claim_shared_path, release_shared_path
from hermes_cli.plugin_host import is_hosted_object
from hermes_cli.plugin_host_wire import restore
from hermes_sdk.platform import WebhookSpec, webhook_path

if TYPE_CHECKING:
    from aiohttp import web

    from gateway.platforms.base import BasePlatformAdapter

logger = logging.getLogger(__name__)

BODY_TIMEOUT_SECONDS = 30.0
HANDLER_TIMEOUT_SECONDS = 30.0
# A hosted handler that hangs keeps a worker thread. Redeliveries must not take the gateway's other workers too.
_MAX_RUNNING = 4


@dataclass(frozen=True, slots=True)
class WebhookEndpoint:
    host: str
    port: int
    path: str
    max_body_bytes: int


def webhook_endpoint(spec: WebhookSpec, listen_port: tuple[str, int], extra: Mapping[str, Any]) -> WebhookEndpoint:
    """The endpoint the user configured. Raises ``ValueError`` naming the setting that is wrong."""
    def setting(key: str, default: str) -> str:
        value = extra.get(key)
        return default if value is None or not str(value).strip() else str(value).strip()

    port_key, default_port = listen_port
    port_text = setting(port_key, str(default_port))
    if not (port_text.isascii() and port_text.isdigit() and int(port_text) <= 65535):
        raise ValueError(f"{port_key} must be a port number")
    try:
        path = webhook_path(setting(spec.path_key, spec.default_path))
    except ValueError as exc:
        raise ValueError(f"{spec.path_key}: {exc}") from None
    return WebhookEndpoint(setting(spec.host_key, spec.default_host), int(port_text), path, spec.max_body_bytes)


def http_response(reply: object) -> "web.Response":
    """A plugin's ``RouteResponse`` for aiohttp, also when it crossed the plugin host."""
    from aiohttp import web

    reply = restore(reply, RouteResponse)
    if not isinstance(reply, RouteResponse):
        raise TypeError("Expected a RouteResponse")
    body = reply.body.encode() if isinstance(reply.body, str) else reply.body
    # As a header: aiohttp's ``content_type`` argument refuses parameters such as ``; charset=utf-8``.
    headers = {"Content-Type": reply.content_type} if reply.content_type else None
    return web.Response(status=reply.status, body=body, headers=headers)


def _webhook_request(request: "web.Request", body: bytes) -> WebhookRequest:
    headers: dict[str, str] = {}
    for name, value in request.headers.items():
        key = name.lower()
        headers[key] = f"{headers[key]}, {value}" if key in headers else value
    return WebhookRequest(request.path, headers, body, request.remote)


def _is_encoded(request: "web.Request") -> bool:
    return any(part.strip().lower() != "identity"
               for value in request.headers.getall("Content-Encoding", []) for part in value.split(","))


def _settle(call: "asyncio.Future[Any]") -> None:
    """Read the outcome of a call that may have no reader left, so asyncio does not report it as lost."""
    if not call.cancelled():
        call.exception()


class PluginWebhook:
    """One connection's endpoint. ``scope`` binds the owning profile; ``is_open`` says whether the transport is
    connected. Requests get a 503 before that and after ``close``."""

    def __init__(self, name: str, transport: WebhookTransport, endpoint: WebhookEndpoint,
                 scope: Callable[[], contextlib.AbstractContextManager[object]], is_open: Callable[[], bool]) -> None:
        self._name, self._transport, self._endpoint = name, transport, endpoint
        self._scope, self._is_open = scope, is_open
        self._slots = asyncio.Semaphore(_MAX_RUNNING)
        self._closed: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._adapter: BasePlatformAdapter | None = None
        self._runner: web.AppRunner | None = None

    async def open(self, adapter: "BasePlatformAdapter") -> None:
        """Listen, or publish the path on the shared listener. Raises ``ValueError`` when another platform of
        the profile uses the path and ``OSError`` when the port cannot be bound."""
        from aiohttp import web

        self._adapter, end = adapter, self._endpoint
        if not claim_shared_path(adapter, end.path):
            raise ValueError(f"another platform of this profile already receives webhooks at {end.path}")
        # A signature covers the bytes sent, so aiohttp must not decompress them.
        app = web.Application(client_max_size=end.max_body_bytes, handler_args={"auto_decompress": False})
        app.router.add_post(end.path, self._serve)
        # On macOS two sockets that share an address can silently split its traffic.
        self._runner = await bind_listener(adapter, app, end.host, end.port, end.path,
                                           reuse_address=False if sys.platform == "darwin" else None)

    async def close(self) -> None:
        """Stop listening. Requests still running are answered 503 now instead of holding up the disconnect."""
        if not self._closed.done():
            self._closed.set_result(None)
        if self._adapter is not None:
            release_shared_path(self._adapter)
        runner, self._runner = self._runner, None
        if runner is not None:
            await runner.cleanup()

    async def _serve(self, request: "web.Request") -> "web.StreamResponse":
        if self._closed.done() or not self._is_open():
            return _refusal(503, "Not connected")
        if self._runner is None and _is_encoded(request):  # the shared listener may have decompressed the body
            return _refusal(415, "Send the request without Content-Encoding")
        with self._scope():
            work = asyncio.ensure_future(self._answer(request))  # its context keeps the owning profile
        work.add_done_callback(_settle)
        try:
            await asyncio.wait({work, self._closed}, return_when=asyncio.FIRST_COMPLETED)
            return work.result() if work.done() else _refusal(503, "Not connected")
        finally:
            work.cancel()

    async def _answer(self, request: "web.Request") -> "web.Response":
        try:
            async with asyncio.timeout(BODY_TIMEOUT_SECONDS):
                body = await request.read()  # aiohttp answers 413 past the application's limit
        except TimeoutError:
            return _refusal(408, "Request timeout")
        try:
            async with asyncio.timeout(HANDLER_TIMEOUT_SECONDS):
                return http_response(await self._call(_webhook_request(request, body)))
        except TimeoutError:
            logger.warning("[%s] The webhook handler did not answer within %gs", self._name, HANDLER_TIMEOUT_SECONDS)
            return _refusal(503, "Timed out")
        except Exception as exc:  # health: allow BLE001 -- plugin code; its error text may quote the message
            logger.warning("[%s] The webhook handler failed (%s)", self._name, type(exc).__name__)
            logger.debug("[%s] Webhook handler error", self._name, exc_info=True)
            return _refusal(500, "Internal error")

    async def _call(self, request: WebhookRequest) -> object:
        await self._slots.acquire()
        call = asyncio.ensure_future(self._transport.webhook(request))
        call.add_done_callback(lambda _call: self._slots.release())
        call.add_done_callback(_settle)
        try:
            # A handler that delays its cancellation must not delay the answer. Not ``shield``: on some Python
            # versions it logs the text of an error the handler raises later.
            await asyncio.wait({call})
        except asyncio.CancelledError:
            # Cancelling a hosted call frees nothing: it keeps its thread. Any call keeps its slot until it ends.
            if not is_hosted_object(self._transport):
                call.cancel()
            raise
        return call.result()


def _refusal(status: int, text: str) -> "web.Response":
    from aiohttp import web

    return web.Response(status=status, text=text)
