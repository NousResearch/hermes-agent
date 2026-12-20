"""An unattended, OAuth-authenticated HTTP session for one approved push stream."""

import asyncio
import hashlib
import json
import logging
from contextlib import asynccontextmanager

from tools.mcp import connection
from tools.mcp.auth import suppress_interactive_oauth
from tools.mcp.auth.storage import HermesTokenStorage
from tools.mcp.event_stream import EVENTS_EXTENSION, StreamSessionExpired, StreamStopped
from tools.mcp.runtime import _ensure_mcp_loop, _store
from tools.mcp.transport import _build_mcp_http_client, _connect_inputs

logger = logging.getLogger(__name__)


class PushCredential:
    """Fence cursor traffic to the exact OAuth bearer accepted during negotiation."""

    def __init__(self, endpoint, storage, headers, client_cert):
        self.endpoint = endpoint
        self.storage = storage
        self.routing = [sorted((name.lower(), value) for name, value in headers.items()), client_cert]
        self.bearer = None

    async def check(self):
        stored = await self.storage.get_tokens()
        if stored is None or self.bearer != f'Bearer {stored.access_token}':
            raise StreamStopped('MCP push OAuth credential changed; verify the account and restart the gateway')

    async def guard_request(self, request):
        # Auth discovery/token exchanges can target other URLs. Only the exact
        # MCP endpoint may receive subscription data; redirects are disabled.
        if request.url == self.endpoint and request.method == 'POST':
            if request.headers.get('Authorization') != self.bearer:
                raise StreamStopped('MCP push request used a different OAuth credential')
            await self.check()

    def scope(self):
        # Credential material and routing headers must not appear in the checkpoint or logs.
        material = json.dumps([self.bearer, self.routing], default=str).encode()
        return hashlib.sha256(material).hexdigest()


@asynccontextmanager
async def push_session(server, config):
    """Use the same profile OAuth provider, HTTP settings and SDK as ordinary MCP calls.

    Run on the MCP owner loop: the cached OAuth provider and its refresh locks are shared
    with ordinary tool discovery/calls, not used from the gateway asyncio loop.
    """
    if not connection._ensure_mcp_sdk():
        raise StreamStopped("MCP SDK unavailable")
    (url, headers), configured_headers = _connect_inputs(server, config)
    if url != config['url'] or any(name.lower() == 'authorization' for name in headers):
        raise StreamStopped("Push requires the configured OAuth endpoint without an Authorization override")
    http = connection.sdk_httpx()
    connector = connection.MCPServerTask(server)
    connector._config = config
    connector._auth_type = 'oauth'
    timeout = float(config.get('connect_timeout', 30))
    client_cert = connection._resolve_client_cert(server, config)
    credential = PushCredential(http.URL(url), HermesTokenStorage(server, server_url=url), headers, client_cert)
    with suppress_interactive_oauth():
        auth = connector._build_oauth_auth(url, config)
        if auth is None:
            raise StreamStopped("MCP OAuth provider unavailable")
        async with _build_mcp_http_client(
            http, url, headers=headers, timeout=http.Timeout(timeout),
            ssl_verify=config.get('ssl_verify', True), client_cert=client_cert,
            oauth_auth=auth, strict_redirect_headers=True, configured_header_names=configured_headers,
        ) as client:
            client.follow_redirects = False
            session_id = None

            async def capture_id(response):
                nonlocal session_id
                request = response.request
                if response.status_code == 200 and request.method == 'POST' and request.url == credential.endpoint:
                    credential.bearer = request.headers.get('Authorization')
                    session_id = response.headers.get('Mcp-Session-Id') or session_id

            # SDK patch generations differ in whether the transport exposes its session getter.
            # Capture the negotiated ID from the authenticated handshake response, never config.
            client.event_hooks['response'].append(capture_id)
            async with connection.streamable_http_client(url, http_client=client) as streams:
                async with connection.ClientSession(
                    streams[0], streams[1], extensions={EVENTS_EXTENSION: {}}, **connector._session_kwargs(),
                ) as session:
                    negotiated = await connector._negotiate_session(session, timeout)
                    client.event_hooks['response'].remove(capture_id)
                    version = getattr(session, 'protocol_version', None) or getattr(negotiated, 'protocol_version', None)
                    if not version:
                        raise StreamStopped('No negotiated protocol for MCP push')
                    extensions = getattr(negotiated.capabilities, 'extensions', None) or {}
                    if EVENTS_EXTENSION not in extensions:
                        raise StreamStopped('MCP server did not advertise the Events extension')
                    await credential.check()
                    client.event_hooks['request'].append(credential.guard_request)
                    yield client, session, version, session_id, credential


async def run_on_mcp_owner(factory):
    """Await MCP-side work, joining its transport cleanup before retiring the profile."""
    owner = asyncio.get_running_loop()
    stopped = asyncio.Event()

    async def run():
        work = asyncio.create_task(factory())
        stop = asyncio.create_task(stopped.wait())
        try:
            # `stopped` belongs to the MCP loop, and is only set there.
            await asyncio.wait({work, stop}, return_when=asyncio.FIRST_COMPLETED)
            if work.done():
                return work.result()
        finally:
            for task in (work, stop):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, stop, return_exceptions=True)

    _ensure_mcp_loop()
    with _store.lock:
        loop = _store.loop
        if loop is None:
            raise RuntimeError('MCP owner loop is unavailable')
        _store.push_users += 1
        future = asyncio.run_coroutine_threadsafe(run(), loop)
    joined = asyncio.wrap_future(future, loop=owner)
    try:
        return await asyncio.shield(joined)
    except asyncio.CancelledError:
        # Keep the completion future alive so profile teardown waits for the HTTP client/SSE close.
        if not joined.done():
            loop.call_soon_threadsafe(stopped.set)
            await asyncio.gather(asyncio.shield(joined), return_exceptions=True)
        raise
    finally:
        with _store.lock:
            _store.push_users -= 1


async def renew_sessions(run):
    """Retry session expiry and transient handshake failures; never retry a grant rejection."""
    from httpx2 import TransportError  # health: allow PLC0415 -- push HTTP client is an optional MCP extra

    def transient(error):
        if isinstance(error, BaseExceptionGroup):
            return all(transient(leaf) for leaf in error.exceptions)
        return isinstance(error, (StreamSessionExpired, TransportError, TimeoutError, ConnectionError))

    delay = 1
    while True:
        try:
            await run()
            return
        except Exception as exc:  # health: allow BLE001 -- SDK TaskGroups wrap protocol/transport errors
            if not transient(exc):
                raise
            logger.debug('Renewing MCP push session after a transient failure')
            await asyncio.sleep(delay)
            delay = min(60, delay * 2)
