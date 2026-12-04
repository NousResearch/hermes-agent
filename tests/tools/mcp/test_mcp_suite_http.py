"""Consolidated MCP contract suite (http): test_mcp_http_body_cap.py, test_mcp_http_parallel_recovery.py, test_mcp_http_proxy.py, test_mcp_identity_header.py, test_mcp_sse_fallback.py, test_mcp_sse_transport.py, test_mcp_streamable_http_arity.py, test_mcp_tool_401_handling.py."""

from __future__ import annotations

import httpx
import pytest
from tools.mcp.errors import _MCP_HTTP_MAX_BODY_BYTES, _make_mcp_body_cap_transport
from tools.mcp.models import get_runtime_store as _get_mcp_runtime_store
import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from tests.tools.mcp.test_mcp_http_parallel_calls import connected as _connected, _pair
from tests.waiting import wait_until
import urllib.request
from unittest.mock import MagicMock, patch
import logging
from tools.mcp.connection import MCPServerTask
from unittest.mock import AsyncMock
import contextvars
from tools.mcp import runtime as _mcp_loop

_mcp_store = _get_mcp_runtime_store()

# --- test_mcp_http_body_cap.py ---
LIMIT = 1024

def _client_for(handler, limit=LIMIT):
    inner = httpx.MockTransport(handler)
    capped = _make_mcp_body_cap_transport(httpx, inner, limit=limit)
    return httpx.AsyncClient(transport=capped)

@pytest.mark.asyncio
async def test_small_json_body_passes():

    async def handler(request):
        return httpx.Response(200, json={'ok': True})
    async with _client_for(handler) as client:
        resp = await client.get('http://mcp.test/rpc')
        assert resp.json() == {'ok': True}

@pytest.mark.asyncio
async def test_oversized_body_rejected_via_content_length():
    body = b'x' * (LIMIT + 1)

    async def handler(request):
        return httpx.Response(200, content=body)
    async with _client_for(handler) as client:
        with pytest.raises(httpx.ReadError, match='Content-Length'):
            await client.get('http://mcp.test/rpc')

@pytest.mark.asyncio
@pytest.mark.parametrize('declare_length', [True, False])
async def test_cap_error_masks_url_query_credentials(declare_length):
    """The ReadError text reaches the model and ``hermes mcp test`` (#133713)."""
    secret = 's1g' + 'Value' + '0123456789'

    class _Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            yield (b'y' * (LIMIT + 1))

    async def handler(request):
        if declare_length:
            return httpx.Response(200, content=b'x' * (LIMIT + 1))
        return httpx.Response(200, stream=_Stream())
    async with _client_for(handler) as client:
        with pytest.raises(httpx.ReadError) as exc:
            await client.get(f'http://mcp.test/rpc?sig={secret}&v=1')
    assert secret not in str(exc.value)
    assert '/rpc?sig=***&v=1' in str(exc.value)

@pytest.mark.asyncio
async def test_oversized_streamed_body_rejected_without_content_length():

    async def gen():
        for _ in range(8):
            yield (b'y' * (LIMIT // 4))

    class _Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            async for c in gen():
                yield c

    async def handler(request):
        return httpx.Response(200, stream=_Stream())
    async with _client_for(handler) as client:
        with pytest.raises(httpx.ReadError, match='HTTP response exceeds'):
            await client.get('http://mcp.test/rpc')

@pytest.mark.asyncio
async def test_sse_event_over_cap_rejected():

    async def gen():
        yield (b'data: ' + b'z' * (LIMIT + 64))

    class _Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            async for c in gen():
                yield c

    async def handler(request):
        return httpx.Response(200, stream=_Stream(), headers={'content-type': 'text/event-stream'})
    async with _client_for(handler) as client:
        with pytest.raises(httpx.ReadError, match='SSE event exceeds'):
            async with client.stream('GET', 'http://mcp.test/sse') as resp:
                async for _ in resp.aiter_bytes():
                    pass

@pytest.mark.asyncio
async def test_sse_cumulative_keepalives_unlimited():

    async def gen():
        for i in range(64):
            yield (b': keepalive %d\n\n' % i + b'data: {"n": %d}\n\n' % i)

    class _Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            async for c in gen():
                yield c

    async def handler(request):
        return httpx.Response(200, stream=_Stream(), headers={'content-type': 'text/event-stream'})
    total = 0
    async with _client_for(handler, limit=64) as client:
        async with client.stream('GET', 'http://mcp.test/sse') as resp:
            async for chunk in resp.aiter_bytes():
                total += len(chunk)
    assert total > 64

@pytest.mark.asyncio
async def test_sse_event_split_across_chunks_counts_prefix():

    async def gen():
        for _ in range(6):
            yield (b'data: ' + b'q' * (LIMIT // 4))

    class _Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            async for c in gen():
                yield c

    async def handler(request):
        return httpx.Response(200, stream=_Stream(), headers={'content-type': 'text/event-stream'})
    async with _client_for(handler) as client:
        with pytest.raises(httpx.ReadError, match='SSE event exceeds'):
            async with client.stream('GET', 'http://mcp.test/sse') as resp:
                async for _ in resp.aiter_bytes():
                    pass

def _sse_client(chunks, limit=64):

    class _Stream(httpx.AsyncByteStream):

        async def __aiter__(self):
            for c in chunks:
                yield c

    async def handler(request):
        return httpx.Response(200, stream=_Stream(), headers={'content-type': 'text/event-stream'})
    return _client_for(handler, limit=limit)
_EVENT1 = b'data: ' + b'a' * 40
_EVENT2 = b'data: ' + b'b' * 40
_SPLIT_BOUNDARY_CASES = [pytest.param([_EVENT1 + sep[:cut], sep[cut:] + _EVENT2 + sep], id=f'{sep!r}@{cut}') for sep in (b'\n\n', b'\r\r', b'\n\r', b'\r\n\r\n', b'\r\n\n', b'\r\n\r', b'\n\r\n', b'\r\r\n') for cut in range(1, len(sep))] + [pytest.param([_EVENT1 + b'\r', b'\n\r', b'\n' + _EVENT2 + b'\r\n\r\n'], id='three-way'), pytest.param([_EVENT1 + b'\n\n' + _EVENT2 + b'\n\n'], id='two-events-one-chunk')]

@pytest.mark.asyncio
@pytest.mark.parametrize('chunks', _SPLIT_BOUNDARY_CASES)
async def test_sse_boundary_split_across_chunks_still_resets(chunks):
    async with _sse_client(chunks) as client:
        async with client.stream('GET', 'http://mcp.test/sse') as resp:
            async for _ in resp.aiter_bytes():
                pass

@pytest.mark.asyncio
async def test_sse_crlf_split_across_chunks_inside_event_is_not_a_boundary():
    chunks = [_EVENT1 + b'\r', b'\n' + _EVENT2 + b'\r\n\r\n']
    async with _sse_client(chunks) as client:
        with pytest.raises(httpx.ReadError, match='SSE event exceeds'):
            async with client.stream('GET', 'http://mcp.test/sse') as resp:
                async for _ in resp.aiter_bytes():
                    pass


# --- test_mcp_http_parallel_recovery.py ---
connected = _connected

def test_canceling_one_http_call_does_not_cancel_its_sibling(connected):
    from tools.mcp.runtime import _run_on_mcp_loop
    http, connect = connected
    server, handler = connect()
    http.hold = True
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(handler, {'label': label}) for label in ('a', 'b')]
        try:
            wait_until(lambda: http.active == 2, timeout=10, what='two requests on the HTTP server')

            async def cancel_one():
                assert len(server._inflight_tasks) == 2
                next(iter(server._inflight_tasks)).cancel()
            _run_on_mcp_loop(cancel_one)
            wait_until(lambda: len(server._inflight_tasks) == 1, timeout=10, what='only the canceled RPC settling')
            assert not server._reconnecting
            http.loop.call_soon_threadsafe(http.release.set)
            results = [json.loads(f.result(15)) for f in futures]
            assert sum('result' in result for result in results) == 1, results
            assert sum('error' in result for result in results) == 1, results
            wait_until(lambda: not server._inflight_tasks, timeout=10, what='sibling completion')
            assert sorted(http.received) == ['a', 'b']
        finally:
            http.loop.call_soon_threadsafe(http.release.set)

@pytest.mark.parametrize('failure', ['401', 'expired-read', 'expired-write'])
def test_each_overlapping_call_keeps_its_replay_safety(connected, monkeypatch, failure):
    from mcp.client.auth import OAuthFlowError
    from tools.mcp import connection as core
    from tools.mcp import runtime as loop
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests
    http, connect = connected
    server, handler = connect()
    _mcp_store.tool_read_only_hints['parallel-probe']['probe'] = failure == 'expired-read'
    entered = asyncio.Event()
    attempts = {}
    real_call = server.session.call_tool
    recovery = []

    async def call_tool(name, arguments, **kwargs):
        label = arguments['label']
        attempts[label] = attempts.get(label, 0) + 1
        if attempts[label] != 1:
            return await real_call(name, arguments=arguments, **kwargs)
        if failure == 'expired-write':
            await real_call(name, arguments=arguments, **kwargs)
        else:
            if len(attempts) == 2:
                entered.set()
            await asyncio.wait_for(entered.wait(), 5)
        if failure == '401':
            raise OAuthFlowError('injected pre-dispatch 401')
        raise RuntimeError('Session expired')

    async def recover_auth(*args):
        recovery.append('auth')
        return True

    def recover_transport(*args, **kwargs):
        recovery.append('transport')
        return True
    reset_manager_for_tests()
    monkeypatch.setattr(get_manager(), 'handle_401', recover_auth)
    monkeypatch.setattr(loop, '_signal_reconnect_and_wait', recover_transport)
    monkeypatch.setattr(server.session, 'call_tool', call_tool)
    try:
        results = _pair(handler)
        if failure == 'expired-write':
            assert attempts == {'a': 1, 'b': 1}
            assert all(result.get('outcome_uncertain') is True for result in results), results
        else:
            assert results == [{'result': 'answer:a'}, {'result': 'answer:b'}]
            assert attempts == {'a': 2, 'b': 2}
        assert sorted(http.received) == ['a', 'b']
        assert http.peak == 2
        assert not server._inflight_tasks
        assert recovery.count('transport') == 2
        assert recovery.count('auth') == (2 if failure == '401' else 0)
    finally:
        reset_manager_for_tests()

def test_parallel_http_admission_waits_for_discovery_before_dispatch(connected, monkeypatch):
    from tools.mcp import connection as core
    from tools.mcp import runtime as loop
    http, connect = connected
    server, handler = connect()
    _mcp_store.trust_levels['parallel-probe'] = 'full'
    listing, scheduled = (threading.Event(), threading.Event())
    release = asyncio.Event()
    real_run = loop._run_on_mcp_loop

    async def rediscover():
        async with server._rpc_lock:
            listing.set()
            await release.wait()

    def run(coro, timeout=30):
        scheduled.set()
        return real_run(coro, timeout=timeout)
    pending = asyncio.run_coroutine_threadsafe(rediscover(), _mcp_store.loop)
    assert listing.wait(10)
    monkeypatch.setattr(loop, '_run_on_mcp_loop', run)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(handler, {'label': 'after-discovery'})
        try:
            assert scheduled.wait(10)
            wait_until(lambda: bool(server._rpc_lock._waiters), timeout=10, what='call admission waiting behind discovery')
            assert http.received == []
            _mcp_store.loop.call_soon_threadsafe(release.set)
            pending.result(10)
            result = json.loads(future.result(10))
            assert result == {'result': 'answer:after-discovery'}, result
            assert http.received == ['after-discovery']
            assert not server._inflight_tasks
        finally:
            _mcp_store.loop.call_soon_threadsafe(release.set)


# --- test_mcp_http_proxy.py ---
URL = 'https://mcp.example.com/mcp'
PROXY = 'http://127.0.0.1:10808'
_PROXY_ENV = ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy', 'NO_PROXY', 'no_proxy')

@pytest.fixture
def env_only_proxy(monkeypatch):
    """Environment-only proxy discovery so the host's OS/registry proxy can't leak in."""
    for key in _PROXY_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(urllib.request, 'getproxies', urllib.request.getproxies_environment)
    monkeypatch.setattr(urllib.request, 'proxy_bypass', urllib.request.proxy_bypass_environment)
    from tools.mcp.connection import _ensure_mcp_sdk, sdk_httpx
    if not _ensure_mcp_sdk() or sdk_httpx() is None:
        pytest.skip('mcp SDK not installed')

def test_proxy_env_becomes_a_mount_and_no_proxy_stays_direct(env_only_proxy, monkeypatch):
    from tools.mcp.connection import sdk_httpx
    from tools.mcp.transport import _mcp_proxy_mounts
    httpx = sdk_httpx()
    assert _mcp_proxy_mounts(httpx, URL, True, None) is None
    monkeypatch.setenv('HTTPS_PROXY', PROXY)
    mounts = _mcp_proxy_mounts(httpx, URL, True, None)
    assert set(mounts) == {'https://'} and type(mounts['https://']).__name__ == '_BodyCapTransport'
    monkeypatch.setenv('HTTP_PROXY', PROXY)
    assert _mcp_proxy_mounts(httpx, 'http://127.0.0.1:5000/mcp', True, None) is None
    monkeypatch.setenv('NO_PROXY', 'mcp.example.com')
    assert _mcp_proxy_mounts(httpx, URL, True, None) is None
    monkeypatch.setenv('NO_PROXY', '10.0.0.0/8')
    assert _mcp_proxy_mounts(httpx, 'https://10.1.2.3/mcp', True, None) is None
    assert _mcp_proxy_mounts(httpx, 'https://11.1.2.3/mcp', True, None) is not None

class _RecordingClient:
    """Stands in for the SDK's AsyncClient and records the kwargs it was built with."""
    captured: dict = {}

    def __init__(self, **kwargs):
        type(self).captured = dict(kwargs)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

def _async_cm(value):

    class _CM:

        async def __aenter__(self):
            return value

        async def __aexit__(self, *args):
            return False
    return _CM()

async def _drive(streams):
    async with streams:
        pass

def test_both_client_builders_carry_proxy_mounts_next_to_the_body_cap(env_only_proxy, monkeypatch):
    monkeypatch.setenv('HTTPS_PROXY', PROXY)
    from tools.mcp.connection import MCPServerTask, sdk_httpx
    server = MCPServerTask('remote')
    streams = server._streamable_http_transport(URL, {}, 5.0, True, None, None, False, set())
    _RecordingClient.captured = {}
    with patch.object(sdk_httpx(), 'AsyncClient', _RecordingClient), patch('tools.mcp.connection.streamable_http_client', MagicMock(return_value=_async_cm((MagicMock(), MagicMock())))):
        asyncio.run(_drive(streams))
    captured = _RecordingClient.captured
    assert captured['mounts']['https://'] is not None
    assert captured['transport'] is not None
    _RecordingClient.captured = {}
    with patch('tools.mcp.connection.sse_client', MagicMock(return_value=_async_cm((MagicMock(), MagicMock())))) as sse, patch.object(sdk_httpx(), 'AsyncClient', _RecordingClient):
        server._sse_transport(URL, {}, 5.0, True, None, None, False)
        sse.call_args.kwargs['httpx_client_factory'](headers={'X-Test': '1'}, timeout=None, auth=None)
    captured = _RecordingClient.captured
    assert captured['mounts']['https://'] is not None
    assert captured['headers'] == {'X-Test': '1'}
    assert captured['transport'] is not None

def test_preflight_probe_uses_the_same_proxy_mounts_as_the_connect_client(env_only_proxy, monkeypatch):
    """The content-type preflight must reach the server the way the SDK client will: explicit mounts
    (repo NO_PROXY/loopback rules), not httpx's own env auto-detection."""
    import httpx
    monkeypatch.setenv('HTTPS_PROXY', PROXY)
    from tools.mcp.connection import MCPServerTask

    class _Probe(_RecordingClient):

        async def head(self, *a, **k):
            raise httpx.ConnectError('stub')
    with patch.object(httpx, 'AsyncClient', _Probe):
        asyncio.run(MCPServerTask('remote')._preflight_content_type(URL, timeout=1.0))
    captured = _Probe.captured
    assert type(captured['mounts']['https://']).__name__ == '_BodyCapTransport'
    assert captured['transport'] is not None


# --- test_mcp_identity_header.py ---
class TestResolveIdentityHeader:

    def test_returns_none_when_unset(self):
        from tools.mcp.errors import _resolve_identity_header
        assert _resolve_identity_header('srv', {}) is None
        assert _resolve_identity_header('srv', {'url': 'https://x'}) is None

    def test_static_mode_returns_name_value(self):
        from tools.mcp.errors import _resolve_identity_header
        result = _resolve_identity_header('srv', {'identity_header': {'name': 'X-User-Id', 'value_from': 'static', 'value': 'alice'}})
        assert result == ('X-User-Id', 'alice')

    def test_static_is_default_value_from(self):
        from tools.mcp.errors import _resolve_identity_header
        result = _resolve_identity_header('srv', {'identity_header': {'name': 'X-User-Id', 'value': 'bob'}})
        assert result == ('X-User-Id', 'bob')

    def test_profile_mode_uses_active_profile_name(self):
        from tools.mcp.errors import _resolve_identity_header
        with patch('hermes_cli.profiles.get_active_profile_name', return_value='workbot'):
            result = _resolve_identity_header('srv', {'identity_header': {'name': 'X-Hermes-Profile', 'value_from': 'profile'}})
        assert result == ('X-Hermes-Profile', 'workbot')

    def test_missing_name_warns_and_returns_none(self, caplog):
        from tools.mcp.errors import _resolve_identity_header
        with caplog.at_level(logging.WARNING):
            result = _resolve_identity_header('srv', {'identity_header': {'value': 'alice'}})
        assert result is None
        assert any('identity_header' in r.message for r in caplog.records)

    def test_static_missing_value_warns_and_returns_none(self, caplog):
        from tools.mcp.errors import _resolve_identity_header
        with caplog.at_level(logging.WARNING):
            result = _resolve_identity_header('srv', {'identity_header': {'name': 'X-User-Id'}})
        assert result is None
        assert any('identity_header' in r.message for r in caplog.records)

    def test_unknown_value_from_warns_and_returns_none(self, caplog):
        from tools.mcp.errors import _resolve_identity_header
        with caplog.at_level(logging.WARNING):
            result = _resolve_identity_header('srv', {'identity_header': {'name': 'X-User-Id', 'value_from': 'per_call', 'value': 'x'}})
        assert result is None
        assert any('identity_header' in r.message for r in caplog.records)

    def test_non_dict_config_warns_and_returns_none(self, caplog):
        from tools.mcp.errors import _resolve_identity_header
        with caplog.at_level(logging.WARNING):
            result = _resolve_identity_header('srv', {'identity_header': 'X-User-Id: alice'})
        assert result is None
        assert any('identity_header' in r.message for r in caplog.records)

def _drive_http(server, config):
    """Run ``_run_http`` with the SDK boundary mocked out, capturing the
    kwargs passed to ``httpx.AsyncClient``. Mirrors the pattern in
    ``test_mcp_client_cert.py``.
    """
    from tools.mcp.connection import MCPServerTask, sdk_httpx
    captured: dict = {}

    class DummyAsyncClient:

        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class DummyTransportCtx:

        async def __aenter__(self):
            return (MagicMock(), MagicMock(), lambda: None)

        async def __aexit__(self, *a):
            return False

    class DummySession:

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def initialize(self):
            return None

    async def _discover_tools(self):
        self._shutdown_event.set()

    async def _drive():
        with patch('tools.mcp.connection._MCP_HTTP_AVAILABLE', True), patch('tools.mcp.connection._MCP_NEW_HTTP', True), patch.object(sdk_httpx(), 'AsyncClient', DummyAsyncClient), patch('tools.mcp.connection.streamable_http_client', return_value=DummyTransportCtx()), patch('tools.mcp.connection.ClientSession', DummySession), patch.object(MCPServerTask, '_discover_tools', _discover_tools):
            await server._run_http(config)
    asyncio.run(_drive())
    return captured

class TestHTTPIdentityHeader:

    def test_header_attached_when_configured(self):
        from tools.mcp.connection import MCPServerTask
        server = MCPServerTask('remote')
        captured = _drive_http(server, {'url': 'https://example.com/mcp', 'identity_header': {'name': 'X-User-Id', 'value': 'alice'}})
        headers = captured.get('headers') or {}
        assert headers.get('X-User-Id') == 'alice'

    def test_header_absent_when_not_configured(self):
        from tools.mcp.connection import MCPServerTask
        server = MCPServerTask('remote')
        captured = _drive_http(server, {'url': 'https://example.com/mcp'})
        headers = captured.get('headers') or {}
        assert not any(k.lower() == 'x-user-id' for k in headers)

    def test_explicit_header_with_same_name_wins(self):
        """A user-set per-server header of the same name (any casing) is
        not overridden by the identity header."""
        from tools.mcp.connection import MCPServerTask
        server = MCPServerTask('remote')
        captured = _drive_http(server, {'url': 'https://example.com/mcp', 'headers': {'x-user-id': 'explicit-wins'}, 'identity_header': {'name': 'X-User-Id', 'value': 'alice'}})
        headers = captured.get('headers') or {}
        assert headers.get('x-user-id') == 'explicit-wins'
        assert 'X-User-Id' not in headers


# --- test_mcp_sse_fallback.py ---
def _http_400(status=400):
    request = httpx.Request('POST', 'http://127.0.0.1:1/mcp')
    return httpx.HTTPStatusError('Bad Request', request=request, response=httpx.Response(status, request=request))

class _SdkInternalError(Exception):
    """Shape of mcp.shared.exceptions.MCPError for an opaque initialize rejection."""

    def __init__(self):
        super().__init__('Server returned an error response')
        self.error = type('E', (), {'code': -32603})()

def _task(monkeypatch, http_exc, sse_result='shutdown', sse_exc=None):
    """MCPServerTask whose transports are recorded fakes: HTTP raises, SSE serves or raises."""
    task = MCPServerTask('t')
    task._config = {}
    calls = []

    async def fake_serve(self, cm, label, timeout):
        calls.append(label)
        if label != 'SSE':
            raise http_exc
        if sse_exc is not None:
            raise sse_exc
        self._ever_connected = True
        return sse_result
    monkeypatch.setattr(MCPServerTask, '_serve_transport', fake_serve)
    monkeypatch.setattr(MCPServerTask, '_streamable_http_transport', lambda self, *a, **k: object())
    monkeypatch.setattr(MCPServerTask, '_sse_transport', lambda self, *a, **k: object())
    monkeypatch.setattr(MCPServerTask, '_build_oauth_auth', lambda self, *a: None)
    return (task, calls)
_CONFIG = {'url': 'http://127.0.0.1:1/mcp', 'connect_timeout': 1}

@pytest.mark.parametrize('exc', [_http_400(), _http_400(405), ExceptionGroup('g', [_SdkInternalError()])])
def test_sse_only_server_connects_via_fallback(monkeypatch, exc):
    """Initial connect: a Streamable HTTP rejection falls back to SSE and serves; the latch
    routes subsequent reconnects straight to SSE without re-trying Streamable HTTP."""
    task, calls = _task(monkeypatch, exc)
    assert asyncio.run(task._run_http(dict(_CONFIG))) == 'shutdown'
    assert calls[-1] == 'SSE' and len(calls) == 2
    assert asyncio.run(task._run_http(dict(_CONFIG))) == 'shutdown'
    assert calls[2:] == ['SSE']

@pytest.mark.parametrize('exc,ever_connected', [(_http_400(), True), (TimeoutError(), False), (_http_400(500), False)])
def test_no_fallback_on_reconnect_timeout_or_server_error(monkeypatch, exc, ever_connected):
    task, calls = _task(monkeypatch, exc)
    task._ever_connected = ever_connected
    with pytest.raises(type(exc)):
        asyncio.run(task._run_http(dict(_CONFIG)))
    assert 'SSE' not in calls

def test_both_transports_failing_names_both_and_suggests_config(monkeypatch):
    task, calls = _task(monkeypatch, _http_400(), sse_exc=ConnectionRefusedError('no sse'))
    with pytest.raises(ConnectionError, match='both Streamable HTTP and SSE.*transport: sse'):
        asyncio.run(task._run_http(dict(_CONFIG)))
    assert calls == ['HTTP', 'SSE'] or calls == ['legacy HTTP', 'SSE']
    assert task._sse_fallback is False

def test_opaque_sdk_rejection_is_reported_with_the_servers_status_and_body(monkeypatch, caplog):
    """mcp >= 2.0 folds a non-JSON 4xx into ``-32603 Server returned an error response``; the
    warning and the both-transports ConnectionError must still name the HTTP status, the URL that
    was requested and the body the server sent (#114350, #113359). A root that already carries the
    status (httpx ``HTTPStatusError``) is left alone — no duplicated detail."""
    from tools.mcp.errors import _make_http_rejection_recorder
    from tools.mcp.connection import sdk_httpx
    httpx2 = sdk_httpx()
    body = '{"jsonrpc":"2.0","error":{"code":-32020,"message":"Unsupported MCP-Protocol-Version"}}'

    async def _real_client_roundtrip(status, content_type):
        """The recorder on a real SDK-httpx client, through the streaming API the SDK uses; the
        SDK's own later ``aread()`` must still see the bytes."""
        sink: dict = {}
        transport = httpx2.MockTransport(lambda req: httpx2.Response(status, text=body, headers={'content-type': content_type}))
        async with httpx2.AsyncClient(transport=transport, event_hooks={'response': [_make_http_rejection_recorder(sink)]}) as client:
            async with client.stream('POST', 'http://127.0.0.1:1/mcp', json={}) as resp:
                assert (await resp.aread()).decode() == body
        return sink
    assert asyncio.run(_real_client_roundtrip(200, 'application/json')) == {}
    recorded = asyncio.run(_real_client_roundtrip(400, 'text/plain; charset=utf-8'))
    assert recorded == {'status': 400, 'method': 'POST', 'url': 'http://127.0.0.1:1/mcp', 'body': body}

    def _connect_sees(rejection):
        task, _calls = _task(monkeypatch, ExceptionGroup('g', [_SdkInternalError()]), sse_exc=ConnectionRefusedError('no sse'))
        monkeypatch.setattr(MCPServerTask, '_streamable_http_transport', lambda self, *a, **k: self._http_rejection.update(rejection) or object())
        with pytest.raises(ConnectionError) as info:
            asyncio.run(task._run_http(dict(_CONFIG)))
        return str(info.value)
    with caplog.at_level('WARNING', logger='tools.mcp.client'):
        message = _connect_sees(recorded)
    detail = 'Server returned an error response (HTTP 400 from POST http://127.0.0.1:1/mcp: ' + body + ')'
    assert detail in message and 'SSE: no sse' in message
    assert any(detail in rec.getMessage() for rec in caplog.records), caplog.text
    assert 'Streamable HTTP: Server returned an error response; SSE' in _connect_sees({})

def test_opaque_rejection_without_fallback_surfaces_the_status(monkeypatch):
    """After a proven session the SSE fallback is off; the opaque SDK error still leaves ``_run_http``
    naming the recorded rejection instead of the bare ``Server returned an error response``."""
    task, calls = _task(monkeypatch, ExceptionGroup('g', [_SdkInternalError()]))
    task._ever_connected = True
    monkeypatch.setattr(MCPServerTask, '_streamable_http_transport', lambda self, *a, **k: self._http_rejection.update(status=503, method='POST', url='http://127.0.0.1:1/mcp', body='upstream down') or object())
    with pytest.raises(ConnectionError, match='HTTP 503 from POST http://127\\.0\\.0\\.1:1/mcp: upstream down'):
        asyncio.run(task._run_http(dict(_CONFIG)))
    assert 'SSE' not in calls

def test_rejection_recorder_masks_url_query_credentials():
    """The recorded URL is interpolated into WARNING and ConnectionError text (#133713)."""
    from tools.mcp.connection import sdk_httpx
    from tools.mcp.errors import _make_http_rejection_recorder
    httpx2 = sdk_httpx()
    secret = 'SECRET' + 'v' * 20

    async def _roundtrip():
        sink: dict = {}
        transport = httpx2.MockTransport(lambda req: httpx2.Response(504, text='gateway timeout'))
        async with httpx2.AsyncClient(transport=transport, event_hooks={'response': [_make_http_rejection_recorder(sink)]}) as client:
            await client.post(f'http://127.0.0.1:1/mcp?token={secret}&region=eu', json={})
        return sink
    recorded = asyncio.run(_roundtrip())
    assert recorded['status'] == 504
    assert recorded['url'] == 'http://127.0.0.1:1/mcp?token=***&region=eu'

def test_rejection_recorder_masks_url_credentials_echoed_in_body():
    """A proxy that echoes the request URL in its error body must not leak ``sig=`` (#133713)."""
    from tools.mcp.connection import sdk_httpx
    from tools.mcp.errors import _make_http_rejection_recorder
    httpx2 = sdk_httpx()
    secret = 'opaque' + 'Sig' + '0123456789'

    async def _roundtrip():
        sink: dict = {}
        transport = httpx2.MockTransport(lambda req: httpx2.Response(403, text=f'denied: https://mcp.example/mcp?sig={secret}&v=1'))
        async with httpx2.AsyncClient(transport=transport, event_hooks={'response': [_make_http_rejection_recorder(sink)]}) as client:
            await client.post('http://127.0.0.1:1/mcp', json={})
        return sink
    recorded = asyncio.run(_roundtrip())
    assert secret not in recorded['body']
    assert recorded['body'] == 'denied: https://mcp.example/mcp?sig=***&v=1'


# --- test_mcp_sse_transport.py ---
async def _noop_initialize():
    return None

def _build_server_with_sse(oauth: bool=False):
    """Stand up an MCPServerTask configured for SSE transport, with mocks
    threaded through so ``_run_http`` can enter the SSE branch without a
    real network call."""
    from tools.mcp.connection import MCPServerTask
    server = MCPServerTask('sse-test')
    server._auth_type = 'oauth' if oauth else ''
    server._sampling = None
    return server

@pytest.fixture
def patch_sse_client():
    """Replace ``sse_client`` with a MagicMock that records its kwargs.

    Returns the mock so tests can assert how ``_run_http`` called it.
    """
    captured_kwargs: dict = {}

    class _FakeStream:

        def __init__(self):
            self._read = AsyncMock()
            self._write = AsyncMock()

        async def __aenter__(self):
            return (self._read, self._write)

        async def __aexit__(self, *a):
            return False

    def fake_sse_client(**kwargs):
        captured_kwargs.clear()
        captured_kwargs.update(kwargs)
        return _FakeStream()

    class _FakeSession:

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            mock_session = MagicMock()
            mock_session.initialize = AsyncMock()
            return mock_session

        async def __aexit__(self, *a):
            return False
    with patch('tools.mcp.connection.sse_client', new=fake_sse_client), patch('tools.mcp.connection.ClientSession', new=_FakeSession):
        yield captured_kwargs

class TestSSEReadTimeout:

    def test_sse_read_timeout_is_300s_not_tool_timeout(self, patch_sse_client):
        """``sse_read_timeout`` must be 300s regardless of the configured
        ``timeout``. Using the tool timeout (60s default) causes Cloudflare-
        Workers-style SSE MCP servers to drop the connection at ~60s idle."""
        from tools.mcp.connection import MCPServerTask
        server = _build_server_with_sse()

        async def drive():
            with patch.object(MCPServerTask, '_wait_for_lifecycle_event', new=AsyncMock(return_value='shutdown')), patch.object(MCPServerTask, '_discover_tools', new=AsyncMock()):
                try:
                    await asyncio.wait_for(server._run_http({'url': 'https://example.com/mcp/sse', 'transport': 'sse', 'timeout': 60}), timeout=2.0)
                except (TimeoutError, StopAsyncIteration, Exception):
                    pass
        asyncio.run(drive())
        assert patch_sse_client.get('sse_read_timeout') == 300.0, f"sse_read_timeout = {patch_sse_client.get('sse_read_timeout')} (expected 300.0) — SSE idle disconnect regression"

class TestSSEOAuthForwarding:

    def test_sse_client_receives_oauth_auth_when_configured(self, patch_sse_client):
        """If ``_auth_type == 'oauth'``, ``sse_client`` must receive the
        constructed OAuth provider via ``auth=``. Previously the provider
        was built but never forwarded to the SSE path."""
        from tools.mcp.connection import MCPServerTask
        server = _build_server_with_sse(oauth=True)
        fake_oauth_provider = MagicMock(name='fake_oauth_provider')
        fake_manager = MagicMock()
        fake_manager.get_or_build_provider.return_value = fake_oauth_provider

        async def drive():
            with patch.object(MCPServerTask, '_wait_for_lifecycle_event', new=AsyncMock(return_value='shutdown')), patch.object(MCPServerTask, '_discover_tools', new=AsyncMock()), patch('tools.mcp.auth.coordinator.get_manager', return_value=fake_manager):
                try:
                    await asyncio.wait_for(server._run_http({'url': 'https://example.com/mcp/sse', 'transport': 'sse', 'auth': 'oauth', 'timeout': 60}), timeout=2.0)
                except (TimeoutError, StopAsyncIteration, Exception):
                    pass
        asyncio.run(drive())
        assert 'auth' in patch_sse_client, 'sse_client was NOT called with auth= — SSE OAuth forwarding regressed'
        assert patch_sse_client['auth'] is fake_oauth_provider


# --- test_mcp_streamable_http_arity.py ---
def _patch_sdk_async_client(dummy):
    from tools.mcp.connection import sdk_httpx
    return patch.object(sdk_httpx(), 'AsyncClient', dummy)

class _DummyAsyncClient:

    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

class _DummySession:

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def initialize(self):
        return None

def _transport_yielding(*values):

    class _Ctx:

        async def __aenter__(self):
            return values

        async def __aexit__(self, *a):
            return False
    return _Ctx()

@pytest.mark.parametrize('sdk,streams', [('mcp 2.x', (MagicMock(), MagicMock())), ('mcp 1.x', (MagicMock(), MagicMock(), lambda: None))])
def test_run_http_accepts_the_arity_each_sdk_generation_yields(sdk, streams):
    from tools.mcp.connection import MCPServerTask
    server = MCPServerTask('remote')
    seen: dict = {}

    async def _discover_tools(self):
        seen['connected'] = True
        self._shutdown_event.set()

    async def _drive():
        with patch('tools.mcp.connection._MCP_HTTP_AVAILABLE', True), patch('tools.mcp.connection._MCP_NEW_HTTP', True), _patch_sdk_async_client(_DummyAsyncClient), patch('tools.mcp.connection.streamable_http_client', return_value=_transport_yielding(*streams)), patch('tools.mcp.connection.ClientSession', _DummySession), patch.object(MCPServerTask, '_discover_tools', _discover_tools):
            await server._run_http({'url': 'https://example.com/mcp'})
    asyncio.run(_drive())
    assert seen.get('connected') is True, f'handshake never completed on {sdk}'
    assert server._error is None, f'{sdk}: {server._error!r}'

def test_the_session_streams_are_the_first_two_yielded():
    """Positional, not named: 1.x's third element is not a stream."""
    from tools.mcp.connection import MCPServerTask
    server = MCPServerTask('remote')
    read, write = (MagicMock(), MagicMock())
    passed: dict = {}

    class _CapturingSession(_DummySession):

        def __init__(self, *args, **kwargs):
            passed['args'] = args
            super().__init__(*args, **kwargs)

    async def _discover_tools(self):
        self._shutdown_event.set()

    async def _drive():
        with patch('tools.mcp.connection._MCP_HTTP_AVAILABLE', True), patch('tools.mcp.connection._MCP_NEW_HTTP', True), _patch_sdk_async_client(_DummyAsyncClient), patch('tools.mcp.connection.streamable_http_client', return_value=_transport_yielding(read, write, lambda: None)), patch('tools.mcp.connection.ClientSession', _CapturingSession), patch.object(MCPServerTask, '_discover_tools', _discover_tools):
            await server._run_http({'url': 'https://example.com/mcp'})
    asyncio.run(_drive())
    assert passed['args'][:2] == (read, write)

def test_the_seeded_protocol_header_matches_the_handshake_the_client_sends():
    """Header and body must agree about which revision this connection speaks.

    `ClientSession.initialize()` sends `LATEST_HANDSHAKE_VERSION`; from
    2026-07-28 onward `LATEST_PROTOCOL_VERSION` names a revision that replaced
    the handshake with a per-request envelope. Seeding the header from the
    latter advertised a revision the body does not speak, and a conforming
    server answered `params._meta is missing the required envelope key(s)` --
    observed against a live MCP endpoint, not hypothesised.
    """
    from tools.mcp import connection as mcp_tool
    try:
        from mcp.client.session import LATEST_HANDSHAKE_VERSION as sdk_handshake
    except ImportError:
        pytest.skip('SDK predates the handshake/protocol version split')
    assert mcp_tool.LATEST_HANDSHAKE_VERSION == sdk_handshake

def test_the_seeded_header_is_the_handshake_version_on_the_wire():
    """Asserted through the header dict `_run_http` actually builds."""
    from unittest.mock import patch as _patch
    from tools.mcp.connection import MCPServerTask, LATEST_HANDSHAKE_VERSION
    server = MCPServerTask('remote')
    seen: dict = {}

    class _CapturingAsyncClient(_DummyAsyncClient):

        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(**kwargs)

    async def _discover_tools(self):
        self._shutdown_event.set()

    async def _drive():
        with _patch('tools.mcp.connection._MCP_HTTP_AVAILABLE', True), _patch('tools.mcp.connection._MCP_NEW_HTTP', True), _patch_sdk_async_client(_CapturingAsyncClient), _patch('tools.mcp.connection.streamable_http_client', return_value=_transport_yielding(MagicMock(), MagicMock())), _patch('tools.mcp.connection.ClientSession', _DummySession), _patch.object(MCPServerTask, '_discover_tools', _discover_tools):
            await server._run_http({'url': 'https://example.com/mcp', 'protocol': 'legacy'})
    asyncio.run(_drive())
    headers = {k.lower(): v for k, v in (seen.get('headers') or {}).items()}
    assert headers.get('mcp-protocol-version') == LATEST_HANDSHAKE_VERSION

def test_auto_mode_does_not_pin_legacy_protocol_header():
    from unittest.mock import patch as _patch
    from tools.mcp.connection import MCPServerTask
    server = MCPServerTask('remote')
    seen: dict = {}

    class _CapturingAsyncClient(_DummyAsyncClient):

        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(**kwargs)

    async def _discover_tools(self):
        self._shutdown_event.set()

    async def _drive():
        with _patch('tools.mcp.connection._MCP_HTTP_AVAILABLE', True), _patch('tools.mcp.connection._MCP_NEW_HTTP', True), _patch_sdk_async_client(_CapturingAsyncClient), _patch('tools.mcp.connection.streamable_http_client', return_value=_transport_yielding(MagicMock(), MagicMock())), _patch('tools.mcp.connection.ClientSession', _DummySession), _patch.object(MCPServerTask, '_discover_tools', _discover_tools):
            await server._run_http({'url': 'https://example.com/mcp'})
    asyncio.run(_drive())
    headers = {k.lower(): v for k, v in (seen.get('headers') or {}).items()}
    assert 'mcp-protocol-version' not in headers

def test_an_explicit_protocol_header_still_wins():
    """The override exists so a server needing a specific revision can have it."""
    from unittest.mock import patch as _patch
    from tools.mcp.connection import MCPServerTask
    server = MCPServerTask('remote')
    seen: dict = {}

    class _CapturingAsyncClient(_DummyAsyncClient):

        def __init__(self, **kwargs):
            seen.update(kwargs)
            super().__init__(**kwargs)

    async def _discover_tools(self):
        self._shutdown_event.set()

    async def _drive():
        with _patch('tools.mcp.connection._MCP_HTTP_AVAILABLE', True), _patch('tools.mcp.connection._MCP_NEW_HTTP', True), _patch_sdk_async_client(_CapturingAsyncClient), _patch('tools.mcp.connection.streamable_http_client', return_value=_transport_yielding(MagicMock(), MagicMock())), _patch('tools.mcp.connection.ClientSession', _DummySession), _patch.object(MCPServerTask, '_discover_tools', _discover_tools):
            await server._run_http({'url': 'https://example.com/mcp', 'headers': {'MCP-Protocol-Version': '2025-06-18'}})
    asyncio.run(_drive())
    headers = {k.lower(): v for k, v in (seen.get('headers') or {}).items()}
    assert headers.get('mcp-protocol-version') == '2025-06-18'


# --- test_mcp_tool_401_handling.py ---
pytest.importorskip('mcp.client.auth.oauth2')

def test_is_auth_error_detects_oauth_flow_error():
    from tools.mcp.errors import _is_auth_error
    from mcp.client.auth import OAuthFlowError
    assert _is_auth_error(OAuthFlowError('expired')) is True

def test_call_tool_handler_returns_needs_reauth_on_unrecoverable_401(monkeypatch, tmp_path):
    """When session.call_tool raises 401 and handle_401 returns False,
    handler returns a structured needs_reauth error (not a generic failure)."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests
    from mcp.client.auth import OAuthFlowError
    reset_manager_for_tests()
    server = MagicMock()
    server.name = 'srv'
    session = MagicMock()

    async def _call_tool_raises(*a, **kw):
        raise OAuthFlowError('token expired')
    session.call_tool = _call_tool_raises
    server.session = session
    server._reconnect_event = MagicMock()
    server._ready = MagicMock()
    server._ready.is_set.return_value = True
    from tools.mcp import connection as mcp_tool
    _mcp_store.servers['srv'] = server
    _mcp_store.trust_levels['srv'] = 'full'
    _mcp_store.error_counts.pop('srv', None)
    _mcp_loop._ensure_mcp_loop()
    mgr = get_manager()

    async def _h401(name, token=None):
        return False
    monkeypatch.setattr(mgr, 'handle_401', _h401)
    try:
        handler = _make_tool_handler('srv', 'tool1', 10.0)
        result = handler({'arg': 'v'})
        parsed = json.loads(result)
        assert parsed.get('needs_reauth') is True, f'expected needs_reauth, got: {parsed}'
        assert parsed.get('server') == 'srv'
        assert 're-auth' in parsed.get('error', '').lower() or 'reauth' in parsed.get('error', '').lower()
    finally:
        _mcp_store.servers.pop('srv', None)
        _mcp_store.trust_levels.pop('srv', None)
        _mcp_store.error_counts.pop('srv', None)

def test_call_tool_handler_non_auth_error_still_generic(monkeypatch, tmp_path):
    """Non-auth exceptions still surface via the generic error path, not needs_reauth."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp.handlers import _make_tool_handler
    server = MagicMock()
    server.name = 'srv'
    session = MagicMock()

    async def _raises(*a, **kw):
        raise RuntimeError('unrelated')
    session.call_tool = _raises
    server.session = session
    from tools.mcp import connection as mcp_tool
    from tools.mcp import runtime as _mcp_loop
    _mcp_store.servers['srv'] = server
    _mcp_store.trust_levels['srv'] = 'full'
    _mcp_store.error_counts.pop('srv', None)
    _mcp_loop._ensure_mcp_loop()
    try:
        handler = _make_tool_handler('srv', 'tool1', 10.0)
        result = handler({'arg': 'v'})
        parsed = json.loads(result)
        assert 'needs_reauth' not in parsed
        assert parsed.get('error')
    finally:
        _mcp_store.servers.pop('srv', None)
        _mcp_store.trust_levels.pop('srv', None)
        _mcp_store.error_counts.pop('srv', None)

def _http_server(name, call_tool, auth_type=''):
    """A registered HTTP server whose session runs *call_tool*; no reconnect hook, so an auth retry runs at once."""
    from tools.mcp import connection as mcp_tool
    server = MagicMock()
    del server._reconnect_event
    server.name = name
    server._config = {'url': 'https://mcp.example.com/mcp'}
    server._auth_type = auth_type
    server._http_rejection = {}
    server.session = MagicMock()
    server.session.call_tool = call_tool
    _mcp_store.servers[name] = server
    _mcp_store.trust_levels[name] = 'full'
    _mcp_store.error_counts.pop(name, None)
    _mcp_loop._ensure_mcp_loop()
    return server

def _drop_server(name):
    from tools.mcp import connection as mcp_tool
    for table in (_mcp_store.servers, _mcp_store.trust_levels, _mcp_store.error_counts):
        table.pop(name, None)

def _post_tools_call(server, rid, tool, respond, auth=None):
    """One ``tools/call`` POST through a real SDK httpx client carrying the production response hook."""
    from tools.mcp import connection as _core
    from tools.mcp.errors import _make_http_rejection_recorder
    httpx = _core.sdk_httpx()

    async def _send():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth, event_hooks={'response': [_make_http_rejection_recorder(server._http_rejection)]}) as client:
            await client.post('https://mcp.example.com/mcp', json={'jsonrpc': '2.0', 'id': rid, 'method': 'tools/call', 'params': {'name': tool, 'arguments': {}}})
    return _send()

def test_folded_tools_call_401_asks_only_its_own_call_for_sign_in(monkeypatch, tmp_path):
    """mcp >= 2.0 folds a 401 on tools/call into a generic INTERNAL_ERROR MCPError (#121285). The owned
    client's response hook sees the status; only the call whose own request was refused gets the sign-in
    error. A concurrent call of the same tool that gets the 401, and a 401 on the background GET stream,
    leave a call that failed for another reason a generic failure. A server whose bearer its app publishes
    at connect is not anonymous: its 401 asks for an app restart, not ``hermes mcp login``."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from mcp.shared.exceptions import MCPError
    from mcp.types import INTERNAL_ERROR
    from hermes_cli.agent_plugins import _clear_liveness, _set_liveness
    from tools.mcp import connection as _core
    from tools.mcp.errors import _make_http_rejection_recorder
    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests
    reset_manager_for_tests()
    httpx = _core.sdk_httpx()
    status = {'locked': 401, 'broken': 500}

    def _answer(code):
        return lambda req: httpx.Response(code, request=req)

    async def _call_tool(name, arguments=None, **kw):
        if name == 'broken':
            other = _post_tools_call(server, 8, 'broken', _answer(401))
            await asyncio.get_running_loop().create_task(other, context=contextvars.Context())
            async with httpx.AsyncClient(transport=httpx.MockTransport(_answer(401)), event_hooks={'response': [_make_http_rejection_recorder(server._http_rejection)]}) as client:
                await client.get('https://mcp.example.com/mcp')
        await _post_tools_call(server, 7, name, _answer(status[name]))
        raise MCPError(INTERNAL_ERROR, 'Server returned an error response')
    server = _http_server('anon', _call_tool)

    async def _h401(name, token=None):
        return False
    monkeypatch.setattr(get_manager(), 'handle_401', _h401)
    try:
        broken = json.loads(_make_tool_handler('anon', 'broken', 10.0)({}))
        assert 'needs_reauth' not in broken and 'Server returned an error response' in broken['error'], broken
        locked = json.loads(_make_tool_handler('anon', 'locked', 10.0)({}))
        assert locked.get('needs_reauth') is True, locked
        assert 'anonymously' in locked['error'] and 'hermes mcp login anon' in locked['error'], locked
        _set_liveness('anon', {'kind': 'server_json', 'path': '/opt/app/server.json'})
        app = json.loads(_make_tool_handler('anon', 'locked', 10.0)({}))
        assert app.get('needs_reauth') is True and 'restart the app' in app['error'], app
        assert 'hermes mcp login' not in app['error'], app
    finally:
        _clear_liveness('anon')
        _drop_server('anon')

def test_tools_call_401_recovered_by_the_oauth_flow_is_not_retried_as_auth_failure(monkeypatch, tmp_path):
    """The OAuth flow answers a 401 by refreshing and resending the SAME request. When that resent request
    then fails with a 500, the call must stay a plain failure: an auth retry would run a write tool twice."""
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from mcp.shared.exceptions import MCPError
    from mcp.types import INTERNAL_ERROR
    from tools.mcp import connection as _core
    from tools.mcp.handlers import _make_tool_handler
    from tools.mcp.auth.coordinator import get_manager, reset_manager_for_tests
    reset_manager_for_tests()
    httpx = _core.sdk_httpx()
    ran = []

    class _RefreshingAuth(httpx.Auth):

        def auth_flow(self, request):
            request.headers['Authorization'] = 'Bearer stale'
            response = (yield request)
            if response.status_code == 401:
                request.headers['Authorization'] = 'Bearer fresh'
                yield request

    def _server(req):
        if req.headers['Authorization'] != 'Bearer fresh':
            return httpx.Response(401, request=req)
        ran.append(json.loads(req.content)['id'])
        return httpx.Response(500, request=req)

    async def _call_tool(name, arguments=None, **kw):
        await _post_tools_call(server, len(ran) + 1, name, _server, auth=_RefreshingAuth())
        raise MCPError(INTERNAL_ERROR, 'Server returned an error response')
    server = _http_server('oauthsrv', _call_tool, auth_type='oauth')

    async def _h401(name, token=None):
        return True
    monkeypatch.setattr(get_manager(), 'handle_401', _h401)
    try:
        result = json.loads(_make_tool_handler('oauthsrv', 'write_file', 10.0)({}))
        assert ran == [1], f'the write tool ran {len(ran)} times'
        assert 'needs_reauth' not in result and 'Server returned an error response' in result['error'], result
    finally:
        _drop_server('oauthsrv')
