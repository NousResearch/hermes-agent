"""Connections to the Hermes session authority, with a fresh ticket per WebSocket."""

import asyncio
import json
import ssl
from collections import deque
from contextlib import asynccontextmanager
from urllib.parse import urlsplit, urlunsplit

import httpx
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus, WebSocketException


class Refusal(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


LOOPBACK = {"127.0.0.1", "::1", "localhost"}
PROTOCOL = "hermes-gateway-v1"
TICKET_PREFIX = "hermes-gateway-ticket."
MAX_FRAME_BYTES = 8 * 1024 * 1024


class GatewayClientError(ValueError):
    pass


class GatewayRPCError(GatewayClientError):
    pass


class GatewayConnection:
    """One HTTP request uses one socket, with RPCs and event reads in sequence."""

    def __init__(self, socket):
        self.socket = socket
        self.request_id = 0
        self.events = deque()
        self.event_bytes = 0

    async def _send(self, frame):
        try:
            await self.socket.send(json.dumps({"jsonrpc": "2.0", **frame}))
        except (OSError, WebSocketException) as exc:
            raise GatewayClientError("The Hermes WebSocket disconnected.") from exc

    async def _read(self):
        while True:
            try:
                raw = await self.socket.recv(decode=False)
                frame = json.loads(raw)
            except (OSError, WebSocketException, ValueError) as exc:
                raise GatewayClientError("The Hermes WebSocket closed or returned invalid data.") from exc
            if not isinstance(frame, dict):
                raise GatewayClientError("Hermes returned an invalid RPC frame.")
            if "id" not in frame or "method" not in frame:
                return frame, len(raw)
            await self._send({"id": frame["id"], "error": {
                "code": -32601, "message": "This ChatKit client does not support that request.",
            }})

    async def rpc(self, method, **params):
        self.request_id += 1
        async with asyncio.timeout(30):
            await self._send({"id": self.request_id, "method": method, "params": params})
            while True:
                frame, size = await self._read()
                if frame.get("id") == self.request_id:
                    if (error := frame.get("error")) is not None:
                        details = error.get("data") or {}
                        reason = details.get("reason") if isinstance(details, dict) else None
                        reason = reason or error.get("message") or "request_refused"
                        raise GatewayRPCError(str(reason)[:100])
                    return frame.get("result", {})
                if frame.get("method") == "event":
                    self.event_bytes += size
                    if self.event_bytes > MAX_FRAME_BYTES or len(self.events) >= 4096:
                        raise GatewayClientError("Hermes sent too many events before answering.")
                    self.events.append((frame["params"], size))

    async def next_event(self):
        if self.events:
            event, size = self.events.popleft()
            self.event_bytes -= size
            return event
        while True:
            frame, _ = await self._read()
            if frame.get("method") == "event":
                return frame["params"]


def upstream_url(value):
    url = urlsplit(value)
    if (not url.hostname or url.username is not None or url.query or url.fragment
            or (url.scheme != "https" and not (url.scheme == "http" and url.hostname in LOOPBACK))
            or url.port == 0):
        raise ValueError("Use the Hermes Webapp HTTPS base URL, or HTTP over loopback.")
    return url.geturl().rstrip("/")


class NativeGateway:
    def __init__(self, upstream):
        self.upstream = upstream_url(upstream)
        self.tls = ssl.create_default_context()

    async def _ticket(self, token):
        upstream = urlsplit(self.upstream)
        # Reuse the Webapp's credential check and the same one-use ticket it issues to a tab.
        async with httpx.AsyncClient(verify=self.tls, trust_env=False, timeout=10) as http:
            response = await http.post(
                self.upstream + "/api/webapp/socket-ticket", params={"socket": "gateway"},
                headers={"Authorization": f"Bearer {token}", "Origin": f"{upstream.scheme}://{upstream.netloc}"},
            )
        if response.status_code in {401, 403}:
            raise Refusal(401, "A valid Hermes Webapp credential is required.")
        response.raise_for_status()
        url = urlunsplit(("wss" if upstream.scheme == "https" else "ws",
                          upstream.netloc, upstream.path + "/api/ws", "", ""))
        return url, [PROTOCOL, TICKET_PREFIX + response.json()["ticket"]]

    async def verify(self, token):
        """Refuse a credential the Webapp doesn't accept, before the caller reads a request body. The
        one-use ticket this mints is never dialed; it expires on its own."""
        try:
            await self._ticket(token)
        except Refusal:
            raise
        except (httpx.HTTPError, KeyError, ValueError):
            raise Refusal(502, "Could not reach the Hermes Webapp.") from None

    async def stage_image(self, token, filename, data_url):
        """Store an image where Hermes admits attachments, through the Webapp's own image upload."""
        upstream = urlsplit(self.upstream)
        try:
            async with httpx.AsyncClient(verify=self.tls, trust_env=False, timeout=60) as http:
                response = await http.post(
                    self.upstream + "/api/chat/image-upload", json={"data_url": data_url, "filename": filename},
                    headers={"Authorization": f"Bearer {token}", "Origin": f"{upstream.scheme}://{upstream.netloc}"},
                )
        except httpx.HTTPError:
            raise Refusal(502, "Could not reach the Hermes Webapp.") from None
        if response.status_code in {401, 403}:
            raise Refusal(401, "A valid Hermes Webapp credential is required.")
        if response.status_code in {400, 413, 415}:
            raise Refusal(response.status_code, "Hermes refused the image.")
        try:
            response.raise_for_status()
            path = response.json()["path"]
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise Refusal(502, "The Hermes Webapp could not store the image.") from None
        if not isinstance(path, str) or not path:
            raise Refusal(502, "The Hermes Webapp could not store the image.")
        return path

    @asynccontextmanager
    async def connect(self, token=None):
        try:
            url, protocols = await self._ticket(token)
            tls = {"ssl": self.tls} if url.startswith("wss:") else {}
            async with connect(url, subprotocols=protocols, proxy=None, open_timeout=10,
                               close_timeout=2, max_size=MAX_FRAME_BYTES, **tls) as ws:
                if ws.subprotocol != PROTOCOL:
                    raise Refusal(502, "Hermes did not negotiate its native gateway protocol.")
                client = GatewayConnection(ws)
                await client.rpc("client.capabilities", server_requests=True)
                yield client
        except InvalidStatus as exc:
            status = 401 if exc.response.status_code in {401, 403} else 502
            raise Refusal(status, "The Hermes WebSocket upgrade was refused.") from None
        except (OSError, TimeoutError, httpx.HTTPError, WebSocketException, KeyError, json.JSONDecodeError):
            raise Refusal(502, "Could not connect to the Hermes gateway.") from None
