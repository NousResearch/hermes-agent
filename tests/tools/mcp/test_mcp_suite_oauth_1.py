"""Consolidated MCP contract suite (oauth_1): test_mcp_device_flow.py, test_mcp_google_offline_access.py, test_mcp_oauth_authorization_url.py, test_mcp_oauth_callback_latch.py, test_mcp_oauth_callback_shutdown.py, test_mcp_oauth_configured_scope.py, test_mcp_oauth_discovery_requests.py, test_mcp_oauth_entra_issuer_template.py, test_mcp_oauth_import.py, test_mcp_oauth_integration.py, test_mcp_oauth_issuer_binding.py, test_mcp_oauth_missing_iss.py."""

from __future__ import annotations

from pathlib import Path
import pytest
from evals.mcp_device_flow import DEVICE_GRANT, run_cli
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlsplit
from urllib.parse import parse_qs
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthMetadata
from pydantic import AnyUrl
from tools.mcp.auth import HermesTokenStorage
from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS
import asyncio
import io
import socket
import threading
from http.client import HTTPConnection
import tools.mcp.auth.flows as mo
from concurrent.futures import ThreadPoolExecutor
from tools.mcp.auth import flows as oauth
import subprocess
import sys
import json
import os
import time
from mcp.shared.auth import OAuthToken
from tools.mcp.auth.coordinator import bind_issuer_from_context, enforce_refresh_token_issuer
from mcp.client.auth.oauth2 import OAuthClientProvider
from mcp.client.auth.utils import validate_authorization_response_iss
from mcp.shared.auth import AuthorizationCodeResult
from tools.mcp.auth.coordinator import HermesProviderMixin

# --- test_mcp_device_flow.py ---
pytest.importorskip('mcp.client.auth.oauth2', reason='MCP SDK 1.26.0+ required for device-flow coverage')

@pytest.mark.parametrize('mode', ['success', 'preregistered', 'multi_issuer'])
def test_device_login_registers_authorizes_and_persists(mode):
    result = run_cli(Path(__file__).resolve().parents[3], mode)
    assert result['token_persisted'], result
    assert 'TEST-CODE' in result['output']
    assert 'Authenticated' in result['output']
    tokens = [row for row in result['wire'] if row['path'] == '/token']
    polls = [row for row in tokens if row['data']['grant_type'] != 'refresh_token']
    assert any(row['data']['grant_type'] == 'refresh_token' for row in tokens), result
    assert 'Connected' in result['refresh_output'], result
    assert all(row['data']['grant_type'] == DEVICE_GRANT for row in polls)
    assert all(row['data']['resource'].endswith('/mcp') for row in polls)
    if mode == 'success':
        assert polls[2]['at'] - polls[1]['at'] >= 5
    elif mode == 'preregistered':
        assert not any(row['path'] == '/register' for row in result['wire'])

@pytest.mark.parametrize('mode', ['denied', 'expiry', 'unsupported', 'issuer', 'resource', 'malformed', 'persistence'])
def test_device_login_failure_does_not_persist_or_disclose_credentials(mode):
    result = run_cli(Path(__file__).resolve().parents[3], mode)
    assert 'unrecognized arguments' not in result['output'], result
    assert result['state_preserved'], result
    assert result['token_persisted'] == (mode == 'persistence'), result
    assert 'Authentication failed' in result['output'], result
    assert 'fixture-device-secret' not in result['output'], result
    assert 'Authenticated' not in result['output'], result


# --- test_mcp_google_offline_access.py ---
pytest.importorskip('mcp.client.auth.oauth2')
_s1_RESOURCE = 'https://gmailmcp.example/mcp'
PRM_PATH = '/.well-known/oauth-protected-resource'
_s1_ASM_PATH = '/.well-known/oauth-authorization-server'
_s1_GOOGLE = 'https://accounts.google.com'
OTHER_AS = 'https://as.example'

def _s1__asm_doc(issuer, **extra):
    doc = {'issuer': issuer, 'authorization_endpoint': f'{issuer}/o/oauth2/v2/auth', 'token_endpoint': f'{issuer}/token', 'registration_endpoint': f'{issuer}/register', 'response_types_supported': ['code'], 'code_challenge_methods_supported': ['S256'], 'grant_types_supported': ['authorization_code', 'refresh_token']}
    doc.update(extra)
    return doc

def _standin(httpx, *, issuer, authorization_servers):
    """Resource + authorization server behind one httpx MockTransport."""

    def handler(request):
        url = str(request.url)
        path = urlsplit(url).path
        j = lambda status, body, **h: httpx.Response(status, json=body, headers=h, request=request)
        if url == _s1_RESOURCE:
            if request.headers.get('Authorization') == 'Bearer AT-1':
                return j(200, {'ok': True})
            return j(401, {}, **{'WWW-Authenticate': f'Bearer resource_metadata="https://gmailmcp.example{PRM_PATH}"'})
        if url == f'https://gmailmcp.example{PRM_PATH}':
            return j(200, {'resource': _s1_RESOURCE, 'authorization_servers': authorization_servers})
        base = urlsplit(issuer).scheme + '://' + urlsplit(issuer).netloc
        if url.startswith(base) and path == _s1_ASM_PATH:
            return j(200, _s1__asm_doc(issuer))
        if url == f'{base}/register':
            return j(201, {'client_id': 'dcr-1', 'redirect_uris': ['http://127.0.0.1:1/cb'], 'token_endpoint_auth_method': 'none', 'grant_types': ['authorization_code', 'refresh_token'], 'response_types': ['code']})
        if url == f'{base}/token':
            return j(200, {'access_token': 'AT-1', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'RT-1'})
        return j(404, {})
    return handler

async def _s1__run_browser_flow(tmp_path, monkeypatch, *, issuer, authorization_servers, scope=None):
    from mcp.shared.auth import OAuthClientMetadata
    from pydantic import AnyUrl
    from tools.mcp.auth import HermesTokenStorage, _authorization_code_result
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    reset_manager_for_tests()
    seen = {}

    async def redirect(url):
        seen['authorize_url'] = url
        seen['state'] = dict(parse_qsl(urlsplit(url).query))['state']

    async def callback():
        return _authorization_code_result('code-1', seen['state'])
    metadata = OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], client_name='Hermes Agent')
    if scope is not None:
        metadata.scope = scope
    provider = _HERMES_PROVIDER_CLS(server_name='srv', server_url=_s1_RESOURCE, storage=HermesTokenStorage('srv'), client_metadata=metadata, redirect_handler=redirect, callback_handler=callback)
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(_standin(httpx, issuer=issuer, authorization_servers=authorization_servers))) as client:
        response = await client.get(_s1_RESOURCE)
    seen['provider'] = provider
    return (response, seen)

@pytest.mark.asyncio
async def test_google_authorization_url_asks_for_offline_access(tmp_path, monkeypatch):
    response, seen = await _s1__run_browser_flow(tmp_path, monkeypatch, issuer=_s1_GOOGLE, authorization_servers=[_s1_GOOGLE], scope='email offline_access')
    assert response.status_code == 200
    pairs = parse_qsl(urlsplit(seen['authorize_url']).query)
    assert [value for key, value in pairs if key == 'access_type'] == ['offline']
    assert [value for key, value in pairs if key == 'prompt'] == ['consent']
    assert (tmp_path / 'mcp-tokens' / 'srv.json').exists()
    provider = seen['provider']
    wrapped = provider.context.redirect_handler
    provider._request_google_offline_access()
    assert provider.context.redirect_handler is wrapped
    response, seen = await _s1__run_browser_flow(tmp_path / 'other', monkeypatch, issuer=OTHER_AS, authorization_servers=[OTHER_AS])
    assert response.status_code == 200
    assert not any((key in ('access_type', 'prompt') for key, _ in parse_qsl(urlsplit(seen['authorize_url']).query)))
    from tools.mcp.auth.coordinator import google_offline_access_params

    def ctx(issuer):
        return SimpleNamespace(oauth_metadata=SimpleNamespace(issuer=issuer) if issuer is not None else None)
    for lookalike in (None, OTHER_AS, 'https://evil.example/accounts.google.com', 'https://accounts.google.com.evil.example'):
        assert google_offline_access_params(ctx(lookalike)) == {}, lookalike
    assert google_offline_access_params(ctx(_s1_GOOGLE)) == {'access_type': 'offline'}

@pytest.mark.asyncio
async def test_device_flow_normalizes_issuer_and_asks_google_for_offline_access(capsys):
    from mcp.client.auth.exceptions import OAuthFlowError
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
    from pydantic import AnyUrl
    from tools.mcp.auth import HermesTokenStorage
    from tools.mcp.auth.flows import DeviceOAuthMetadata, _authorize, _device_metadata
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    for document_issuer, advertised, accepted in ((_s1_GOOGLE, f'{_s1_GOOGLE}/', True), (f'{_s1_GOOGLE}/', f'{_s1_GOOGLE}/', True), ('https://evil.example', f'{_s1_GOOGLE}/', False)):

        def handler(request, document_issuer=document_issuer):
            doc = _s1__asm_doc(document_issuer, device_authorization_endpoint=f'{_s1_GOOGLE}/device/code', grant_types_supported=['authorization_code', 'refresh_token', 'urn:ietf:params:oauth:grant-type:device_code'])
            return httpx.Response(200, json=doc, request=request)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            if accepted:
                assert isinstance(await _device_metadata(client, _s1_RESOURCE, advertised), DeviceOAuthMetadata)
            else:
                with pytest.raises(OAuthFlowError):
                    await _device_metadata(client, _s1_RESOURCE, advertised)
    for issuer, expects_offline in ((_s1_GOOGLE, True), (OTHER_AS, False)):
        seen = {}

        def device_handler(request, issuer=issuer):
            if urlsplit(str(request.url)).path == '/device/code':
                body = request.content.decode() if request.content else ''
                seen['device_form'] = dict(pair.split('=', 1) for pair in body.split('&')) if body else {}
                return httpx.Response(200, json={'device_code': 'DC-1', 'user_code': 'UC-1', 'verification_uri': f'{issuer}/activate', 'interval': 0.05, 'expires_in': 60}, request=request)
            return httpx.Response(200, json={'access_token': 'AT-1', 'token_type': 'Bearer', 'expires_in': 3600}, request=request)
        provider = _HERMES_PROVIDER_CLS(server_name='srv', server_url=_s1_RESOURCE, storage=HermesTokenStorage('srv'), client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], client_name='Hermes Agent'))
        provider.context.oauth_metadata = DeviceOAuthMetadata.model_validate(_s1__asm_doc(issuer, device_authorization_endpoint=f'{issuer}/device/code'))
        provider.context.client_info = OAuthClientInformationFull.model_validate({'client_id': 'cid-1', 'redirect_uris': ['http://127.0.0.1:1/cb'], 'token_endpoint_auth_method': 'none'})
        async with httpx.AsyncClient(transport=httpx.MockTransport(device_handler)) as client:
            tokens = await _authorize(client, provider, {'timeout': 30})
        capsys.readouterr()
        assert tokens.access_token == 'AT-1'
        assert ('access_type' in seen['device_form']) is expects_offline, issuer


# --- test_mcp_oauth_authorization_url.py ---
class _AuthorizationURLCaptured(Exception):
    pass

async def _capture_authorization_url(tmp_path, authorization_endpoint: str) -> str:
    captured: list[str] = []

    async def redirect_handler(url: str) -> None:
        captured.append(url)
        raise _AuthorizationURLCaptured

    async def callback_handler():
        raise AssertionError('callback must not run')
    provider = _HERMES_PROVIDER_CLS(server_name='railway', server_url='https://mcp.railway.com', client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:12345/callback')], client_name='Hermes Agent'), storage=HermesTokenStorage('railway', hermes_home=tmp_path), redirect_handler=redirect_handler, callback_handler=callback_handler)
    provider.context.client_info = OAuthClientInformationFull(client_id='test-client', redirect_uris=[AnyUrl('http://127.0.0.1:12345/callback')], grant_types=['authorization_code', 'refresh_token'], response_types=['code'], token_endpoint_auth_method='none')
    provider.context.oauth_metadata = OAuthMetadata.model_validate({'issuer': 'https://backboard.railway.com', 'authorization_endpoint': authorization_endpoint, 'token_endpoint': 'https://backboard.railway.com/oauth/token', 'response_types_supported': ['code']})
    provider.context.protocol_version = '2025-06-18'
    with pytest.raises(_AuthorizationURLCaptured):
        await provider._perform_authorization_code_grant()
    return captured[0]

@pytest.mark.asyncio
async def test_authorization_url_joins_existing_query_and_deduplicates_resource(tmp_path):
    url = await _capture_authorization_url(tmp_path, 'https://backboard.railway.com/oauth/auth?resource=https%3A%2F%2Fmcp.railway.com')
    parsed = urlsplit(url)
    params = parse_qs(parsed.query)
    assert params['response_type'] == ['code']
    assert params['resource'] == ['https://mcp.railway.com']
    assert parsed.fragment == ''

@pytest.mark.asyncio
async def test_authorization_url_preserves_existing_encoding_and_fragment(tmp_path):
    url = await _capture_authorization_url(tmp_path, 'https://backboard.railway.com/oauth/auth?audience=hello%20world&opaque=a%2Bb#consent')
    parsed = urlsplit(url)
    assert parsed.query.startswith('audience=hello%20world&opaque=a%2Bb&')
    assert parse_qs(parsed.query)['response_type'] == ['code']
    assert parsed.fragment == 'consent'

@pytest.mark.asyncio
async def test_authorization_url_preserves_distinct_resource_parameters(tmp_path):
    url = await _capture_authorization_url(tmp_path, 'https://backboard.railway.com/oauth/auth?resource=https%3A%2F%2Fapi.railway.com')
    assert parse_qs(urlsplit(url).query)['resource'] == ['https://api.railway.com', 'https://mcp.railway.com']

@pytest.mark.asyncio
async def test_authorization_url_without_existing_query_is_unchanged(tmp_path):
    url = await _capture_authorization_url(tmp_path, 'https://backboard.railway.com/oauth/auth')
    parsed = urlsplit(url)
    params = parse_qs(parsed.query)
    assert params['response_type'] == ['code']
    assert params['resource'] == ['https://mcp.railway.com']

@pytest.mark.asyncio
async def test_generated_single_value_fields_replace_endpoint_duplicates(tmp_path):
    url = await _capture_authorization_url(tmp_path, 'https://backboard.railway.com/oauth/auth?client_id=other&tenant=a%2Bb&state=stale')
    params = parse_qs(urlsplit(url).query)
    assert params['client_id'] != ['other'] and len(params['client_id']) == 1
    assert len(params['state']) == 1 and params['state'] != ['stale']
    assert params['tenant'] == ['a+b']
    assert params['response_type'] == ['code']


# --- test_mcp_oauth_callback_latch.py ---
pytest.importorskip('mcp.client.auth.oauth2', reason='MCP SDK 1.26.0+ required')

def _s3__free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]

def _get(port: int, path: str) -> int:
    conn = HTTPConnection('127.0.0.1', port, timeout=5)
    try:
        conn.request('GET', path)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()

def _wait_listening(port: int) -> None:
    for _ in range(200):
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                return
        except OSError:
            threading.Event().wait(0.02)
    raise AssertionError('callback listener never bound')

def _drive_waiter(monkeypatch, paths: list[str]):
    """Run the real waiter on its own loop; send *paths* back-to-back once the listener is bound.

    The waiter polls ``_result_taken`` every 500 ms and closes the listener as soon as the first
    terminal callback lands, so on a loaded runner the stand-in's later requests raced a dead port
    (``ConnectionRefusedError`` / ``ConnectionResetError``). The waiter's poll is held open until
    every request has been answered; the handler's own ``_result_taken`` reads are untouched, which
    is what the latch under test relies on."""
    monkeypatch.setattr(mo.sys, 'stdin', io.StringIO())
    port = _s3__free_port()
    out: dict = {}
    requests_sent = threading.Event()
    real_taken = mo._result_taken

    def run():

        async def main():
            with mo.force_interactive_oauth():
                return await mo._make_callback_waiter(port, timeout=30)()
        try:
            out['result'] = asyncio.run(main())
        except Exception as exc:
            out['exc'] = exc
    thread = threading.Thread(target=run)

    def gated_taken(result):
        if threading.current_thread() is thread and (not requests_sent.is_set()):
            return False
        return real_taken(result)
    monkeypatch.setattr(mo, '_result_taken', gated_taken)
    thread.start()
    _wait_listening(port)
    try:
        statuses = [_get(port, p) for p in paths]
    finally:
        requests_sent.set()
    thread.join(timeout=15)
    assert not thread.is_alive(), 'waiter did not finish'
    assert 'exc' not in out, f"waiter raised {type(out.get('exc')).__name__}"
    return (statuses, out['result'])

def test_favicon_right_after_callback_does_not_clobber_the_code(monkeypatch):
    statuses, result = _drive_waiter(monkeypatch, ['/callback?code=synthetic&state=s1&iss=https://as.example', '/favicon.ico'])
    assert statuses == [200, 404]
    assert (result.code, result.state, result.iss) == ('synthetic', 's1', 'https://as.example')

def test_first_terminal_callback_wins_over_later_ones(monkeypatch):
    statuses, result = _drive_waiter(monkeypatch, ['/favicon.ico', '/callback?code=first&state=s1', '/callback?code=second&state=s2', '/callback?error=access_denied&state=s1'])
    assert statuses == [404, 200, 200, 200]
    assert (result.code, result.state) == ('first', 's1')


# --- test_mcp_oauth_callback_shutdown.py ---
pytest.importorskip('mcp.client.auth.oauth2', reason='MCP SDK 1.26.0+ required')

def _s4__free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]

def test_callback_shutdown_does_not_block_mcp_event_loop(monkeypatch):
    monkeypatch.setattr(oauth.sys, 'stdin', io.StringIO())
    port = _s4__free_port()
    listening = threading.Event()
    shutdown_entered = threading.Event()
    loop_pulsed = threading.Event()
    release_shutdown = threading.Event()
    loop_ref = {}
    outcome = {}
    original_start = oauth._start_callback_server

    def instrumented_start(callback_port, handler):
        server = original_start(callback_port, handler)
        original_shutdown = server.shutdown

        def delayed_shutdown():
            shutdown_entered.set()
            loop_ref['loop'].call_soon_threadsafe(loop_pulsed.set)
            assert release_shutdown.wait(8), 'test failed to release shutdown'
            original_shutdown()
        server.shutdown = delayed_shutdown
        listening.set()
        return server
    monkeypatch.setattr(oauth, '_start_callback_server', instrumented_start)

    def run_waiter():

        async def run():
            loop_ref['loop'] = asyncio.get_running_loop()
            with oauth.force_interactive_oauth():
                return await oauth._make_callback_waiter(port, timeout=10)()
        try:
            outcome['result'] = asyncio.run(run())
        except Exception as exc:
            outcome['error'] = exc
    worker = threading.Thread(target=run_waiter, daemon=True)
    worker.start()
    try:
        assert listening.wait(5), 'OAuth callback server never bound'
        conn = HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            conn.request('GET', '/callback?code=synthetic&state=s1')
            response = conn.getresponse()
            assert response.status == 200
            response.read()
        finally:
            conn.close()
        assert shutdown_entered.wait(5), 'OAuth waiter never reached shutdown'
        assert loop_pulsed.wait(2), 'HTTPServer.shutdown() blocked the MCP event loop'
    finally:
        release_shutdown.set()
        worker.join(timeout=8)
    assert not worker.is_alive(), 'OAuth waiter did not finish'
    assert 'error' not in outcome, f"OAuth waiter raised: {outcome.get('error')!r}"
    assert (outcome['result'].code, outcome['result'].state) == ('synthetic', 's1')

def test_cancelled_cleanup_still_closes_the_listener(monkeypatch):
    """Cancelling the waiter twice while its listener cleanup runs must not skip ``server_close()``: the
    port has to be bindable as soon as the task ends, or the retry dies with EADDRINUSE (#113771)."""
    monkeypatch.setattr(oauth.sys, 'stdin', io.StringIO())
    listening = threading.Event()
    shutdown_entered = threading.Event()
    release_shutdown = threading.Event()
    servers = []
    original_start = oauth._start_callback_server

    def instrumented_start(callback_port, handler):
        server = original_start(callback_port, handler)
        original_shutdown = server.shutdown

        def held_shutdown():
            shutdown_entered.set()
            release_shutdown.wait(8)
            original_shutdown()
        server.shutdown = held_shutdown
        servers.append(server)
        listening.set()
        return server
    monkeypatch.setattr(oauth, '_start_callback_server', instrumented_start)

    def send_callback(port):
        conn = HTTPConnection('127.0.0.1', port, timeout=5)
        try:
            conn.request('GET', '/callback?code=synthetic&state=s1')
            assert conn.getresponse().status == 200
        finally:
            conn.close()

    async def drive():
        with oauth.force_interactive_oauth():
            task = asyncio.create_task(oauth._make_callback_waiter(0, timeout=10)())
        try:
            assert await asyncio.to_thread(listening.wait, 5), 'OAuth callback server never bound'
            await asyncio.to_thread(send_callback, servers[0].server_address[1])
            assert await asyncio.to_thread(shutdown_entered.wait, 5), 'OAuth waiter never reached cleanup'
            for _ in range(2):
                task.cancel()
                for _ in range(5):
                    await asyncio.sleep(0)
        finally:
            release_shutdown.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        with socket.socket() as again:
            again.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            again.bind(('127.0.0.1', servers[0].server_address[1]))
            again.listen()
    try:
        asyncio.run(drive())
    finally:
        release_shutdown.set()
        for server in servers:
            server.server_close()

def test_loop_teardown_during_cleanup_still_closes_the_listener(monkeypatch):
    """``asyncio.run`` cancels every task still pending at teardown. Cleanup must not be one of them: a
    cleanup queued behind a busy default executor was cancelled there and left the port bound."""
    monkeypatch.setattr(oauth.sys, 'stdin', io.StringIO())
    servers = []
    original_start = oauth._start_callback_server

    def recording_start(callback_port, handler):
        servers.append(original_start(callback_port, handler))
        return servers[-1]
    monkeypatch.setattr(oauth, '_start_callback_server', recording_start)
    executor_busy = threading.Event()

    async def main():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        loop.run_in_executor(None, executor_busy.wait, 5)
        with oauth.force_interactive_oauth():
            asyncio.create_task(oauth._make_callback_waiter(0, timeout=0)())
        for _ in range(20):
            await asyncio.sleep(0)
        threading.Timer(0.2, executor_busy.set).start()
    try:
        asyncio.run(main())
        assert servers, 'OAuth callback server never bound'
        with socket.socket() as again:
            again.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            again.bind(('127.0.0.1', servers[0].server_address[1]))
            again.listen()
    finally:
        executor_busy.set()
        for server in servers:
            server.server_close()

def test_cleanup_failure_still_ends_the_waiter(monkeypatch):
    """A listener whose ``server_close()`` raises must not leave the waiter waiting forever."""
    monkeypatch.setattr(oauth.sys, 'stdin', io.StringIO())
    servers = []
    original_start = oauth._start_callback_server

    def failing_close_start(callback_port, handler):
        server = original_start(callback_port, handler)
        real_close = server.server_close

        def failing_close():
            real_close()
            raise OSError('synthetic close failure')
        server.server_close = failing_close
        servers.append(server)
        return server
    monkeypatch.setattr(oauth, '_start_callback_server', failing_close_start)
    outcome = {}

    def run():

        async def main():
            with oauth.force_interactive_oauth():
                return await oauth._make_callback_waiter(0, timeout=0)()
        try:
            outcome['result'] = asyncio.run(main())
        except Exception as exc:
            outcome['error'] = exc
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(10)
    assert not worker.is_alive(), 'waiter never finished after cleanup failed'
    assert servers, 'OAuth callback server never bound'
    assert isinstance(outcome.get('error'), oauth.OAuthNonInteractiveError), outcome
    assert 'callback timed out' in str(outcome['error'])


# --- test_mcp_oauth_configured_scope.py ---
pytest.importorskip('mcp.client.auth.oauth2')
G = 'https://www.googleapis.com/auth/'
PIN = f'{G}gmail.readonly {G}gmail.compose'
BROAD = ['https://mail.google.com/', f'{G}gmail.modify', f'{G}gmail.send', f'{G}gmail.readonly', f'{G}gmail.compose']
_s5_RESOURCE = 'https://gmailmcp.example/mcp/v1'
PRM = 'https://gmailmcp.example/.well-known/oauth-protected-resource/mcp/v1'
_s5_GOOGLE = 'https://accounts.google.com'

def _google(httpx, log, *, challenge_scope=None, stepup_scope=None):
    granted, registered = ({}, [])

    def handler(request):
        url = str(request.url).split('?')[0]
        j = lambda status, body, **h: httpx.Response(status, json=body, headers=h, request=request)
        if url == _s5_RESOURCE:
            if request.headers.get('Authorization') == 'Bearer AT-1':
                if stepup_scope:
                    return j(403, {}, **{'WWW-Authenticate': f'Bearer error="insufficient_scope", scope="{stepup_scope}"'})
                return j(200, {'ok': True})
            extra = f', scope="{challenge_scope}"' if challenge_scope else ''
            return j(401, {}, **{'WWW-Authenticate': f'Bearer resource_metadata="{PRM}"{extra}'})
        if url == PRM:
            return j(200, {'resource': _s5_RESOURCE, 'authorization_servers': [f'{_s5_GOOGLE}/'], 'scopes_supported': BROAD})
        if url.startswith(_s5_GOOGLE) and '/.well-known/' in url:
            return j(200, {'issuer': _s5_GOOGLE, 'authorization_endpoint': f'{_s5_GOOGLE}/o/oauth2/v2/auth', 'token_endpoint': f'{_s5_GOOGLE}/token', 'response_types_supported': ['code'], 'code_challenge_methods_supported': ['S256'], 'scopes_supported': BROAD, 'grant_types_supported': ['authorization_code', 'refresh_token'], 'registration_endpoint': f'{_s5_GOOGLE}/register'})
        if url == f'{_s5_GOOGLE}/register':
            import json
            body = json.loads(request.content)
            registered.append(body.get('scope'))
            return j(201, {**body, 'client_id': 'dcr-1', 'client_secret': 's'})
        if url == f'{_s5_GOOGLE}/token':
            log.append('token')
            return j(200, {'access_token': 'AT-1', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'RT-1', 'scope': granted.get('scope', '')})
        return j(404, {})
    return (handler, granted, registered)

async def _flow(tmp_path, monkeypatch, *, scope=PIN, requests=1, register=False, **server):
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
    from pydantic import AnyUrl
    from tools.mcp.auth import HermesTokenStorage, _authorization_code_result
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    reset_manager_for_tests()
    log, seen = ([], [])
    handler, granted, registered = _google(httpx, log, **server)
    storage = HermesTokenStorage('srv')
    if not register:
        await storage.set_client_info(OAuthClientInformationFull(client_id='pre-1', client_secret='s', redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], token_endpoint_auth_method='client_secret_post'))

    async def redirect(url):
        q = dict(parse_qsl(urlsplit(url).query))
        seen.append(q)
        granted['scope'] = q.get('scope', '')

    async def callback():
        return _authorization_code_result('code-1', seen[-1]['state'])
    metadata = OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], client_name='Hermes Agent', token_endpoint_auth_method='client_secret_post')
    if scope is not None:
        metadata.scope = scope
    provider = _HERMES_PROVIDER_CLS(server_name='srv', server_url=_s5_RESOURCE, storage=storage, client_metadata=metadata, redirect_handler=redirect, callback_handler=callback, preregistered=not register)
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(handler)) as client:
        for _ in range(requests):
            response = await client.get(_s5_RESOURCE)
    log.extend(('register', s) for s in registered)
    return (response, seen, log)

@pytest.mark.asyncio
async def test_configured_scope_wins_over_scopes_supported_and_root_slash_issuer(tmp_path, monkeypatch):
    response, seen, _ = await _flow(tmp_path, monkeypatch)
    assert response.status_code == 200
    assert seen[0]['scope'] == PIN
    assert seen[0]['access_type'] == 'offline'

@pytest.mark.asyncio
async def test_unconfigured_scope_keeps_discovery(tmp_path, monkeypatch):
    response, seen, _ = await _flow(tmp_path, monkeypatch, scope=None)
    assert response.status_code == 200
    assert set(seen[0]['scope'].split()) >= set(BROAD)

@pytest.mark.asyncio
async def test_challenge_demanding_more_than_configured_scope_fails_closed(tmp_path, monkeypatch):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match='outside the configured oauth.scope'):
        await _flow(tmp_path, monkeypatch, challenge_scope=f'{G}gmail.send')

@pytest.mark.asyncio
async def test_step_up_beyond_configured_scope_fails_closed(tmp_path, monkeypatch):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match='outside the configured oauth.scope'):
        await _flow(tmp_path, monkeypatch, stepup_scope=f'{G}gmail.send', requests=2)

@pytest.mark.asyncio
async def test_dynamic_registration_registers_only_the_configured_scope(tmp_path, monkeypatch):
    response, seen, log = await _flow(tmp_path, monkeypatch, register=True)
    assert response.status_code == 200
    assert [e for e in log if e[0] == 'register'] == [('register', PIN)]
    assert seen[0]['scope'] == PIN

@pytest.mark.asyncio
async def test_challenge_beyond_configured_scope_fails_before_registering(tmp_path, monkeypatch):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match='outside the configured oauth.scope'):
        await _flow(tmp_path, monkeypatch, register=True, challenge_scope=f'{G}gmail.send')


# --- test_mcp_oauth_discovery_requests.py ---
pytest.importorskip('mcp.client.auth.oauth2', reason='MCP SDK 1.26.0+ required')

async def _noop_redirect(url: str) -> None:
    pass

async def _noop_callback():
    return ('code', None)

async def _make_flow(tmp_path, monkeypatch, *, registered=True):
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
    from pydantic import AnyUrl
    from tools.mcp.auth import HermesTokenStorage
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    assert _HERMES_PROVIDER_CLS is not None
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    reset_manager_for_tests()
    storage = HermesTokenStorage('srv')
    await storage.set_tokens(OAuthToken(access_token='old_access', token_type='Bearer', expires_in=3600, refresh_token='old_refresh'))
    if registered:
        await storage.set_client_info(OAuthClientInformationFull(client_id='test-client', redirect_uris=[AnyUrl('http://127.0.0.1:12345/callback')], grant_types=['authorization_code', 'refresh_token'], response_types=['code'], token_endpoint_auth_method='none'))
    provider = _HERMES_PROVIDER_CLS(server_name='srv', server_url='https://example.com/mcp', client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:12345/callback')], client_name='Hermes Agent'), storage=storage, redirect_handler=_noop_redirect, callback_handler=_noop_callback)
    req = httpx.Request('POST', 'https://example.com/mcp')
    return (httpx, req, provider.async_auth_flow(req))

@pytest.mark.asyncio
async def test_discovery_request_gets_default_user_agent(tmp_path, monkeypatch):
    from tools.mcp.auth.coordinator import DEFAULT_AUTH_REQUEST_USER_AGENT
    httpx, req, flow = await _make_flow(tmp_path, monkeypatch)
    outbound = await flow.__anext__()
    fake_401 = httpx.Response(401, request=outbound, headers={'www-authenticate': 'Bearer resource_metadata="https://example.com/.well-known/oauth-protected-resource"'})
    discovery = await flow.asend(fake_401)
    assert discovery is not req, 'SDK must have yielded its own discovery request'
    assert '.well-known' in str(discovery.url)
    assert discovery.headers.get('user-agent') == DEFAULT_AUTH_REQUEST_USER_AGENT
    await flow.aclose()

@pytest.mark.asyncio
async def test_callers_mcp_request_is_left_untouched(tmp_path, monkeypatch):
    """The bridge must not decorate the caller's own MCP request — those
    headers belong to the transport client, not the OAuth layer."""
    _httpx, req, flow = await _make_flow(tmp_path, monkeypatch)
    outbound = await flow.__anext__()
    assert outbound is req
    assert 'user-agent' not in outbound.headers
    await flow.aclose()

@pytest.mark.asyncio
async def test_registration_failure_after_failed_discovery_leads_with_discovery(tmp_path, monkeypatch):
    """When every authorization-server metadata fetch fails, the SDK guesses ``/register`` on the MCP
    host; the surfaced error must name the metadata refusal first, not only the fallback 404 (#113771),
    and must not be mistaken for a DCR allowlist refusal by the humanizer."""
    from mcp.client.auth.oauth2 import OAuthRegistrationError
    from tools.mcp.auth import humanize_oauth_registration_error
    httpx, _req, flow = await _make_flow(tmp_path, monkeypatch, registered=False)
    outbound = await flow.__anext__()
    response = httpx.Response(401, request=outbound, headers={'www-authenticate': 'Bearer'})
    with pytest.raises(OAuthRegistrationError) as excinfo:
        for _ in range(10):
            outbound = await flow.asend(response)
            url = str(outbound.url)
            if 'oauth-authorization-server' in url or 'openid-configuration' in url:
                response = httpx.Response(403, request=outbound, text='Forbidden')
            elif outbound.method == 'POST':
                response = httpx.Response(404, request=outbound, text='{"detail":"Not Found"}')
            else:
                response = httpx.Response(404, request=outbound)
    msg = str(excinfo.value)
    assert '403' in msg and '404' in msg
    assert msg.index('403') < msg.index('404')
    assert humanize_oauth_registration_error('srv', excinfo.value, server_url='https://example.com/mcp') is None


# --- test_mcp_oauth_entra_issuer_template.py ---
pytest.importorskip('mcp.client.auth.oauth2')
_s7_RESOURCE = 'https://sentinel.example/mcp/triage'
ENTRA = 'https://login.microsoftonline.com'
ORGANIZATIONS = f'{ENTRA}/organizations/v2.0'
COMMON = f'{ENTRA}/common/v2.0'
TEMPLATE_ISSUER = f'{ENTRA}/{{tenantid}}/v2.0'
TENANT_GUID = '9188f0b0-1e3a-4d8b-a2b0-3f2f55f2f6da'
_s7_ASM_PATH = '/organizations/v2.0/.well-known/openid-configuration'

def _s7__asm_doc(issuer, **extra):
    doc = {'issuer': issuer, 'authorization_endpoint': f'{ENTRA}/authorize', 'token_endpoint': f'{ENTRA}/token', 'registration_endpoint': f'{ENTRA}/register', 'response_types_supported': ['code'], 'code_challenge_methods_supported': ['S256'], 'authorization_response_iss_parameter_supported': True}
    doc.update(extra)
    return doc

def test_template_matches_only_the_two_entra_multi_tenant_endpoints():
    from tools.mcp.auth.flows import DeviceOAuthMetadata
    from tools.mcp.auth.coordinator import entra_issuer_template_matches

    def meta(issuer):
        return DeviceOAuthMetadata.model_validate(_s7__asm_doc(issuer, device_authorization_endpoint=f'{ENTRA}/devicecode', grant_types_supported=['authorization_code', 'refresh_token', 'urn:ietf:params:oauth:grant-type:device_code']))
    for advertised in (ORGANIZATIONS, COMMON, f'{ORGANIZATIONS}/'):
        assert entra_issuer_template_matches(meta(TEMPLATE_ISSUER), advertised), advertised
    assert entra_issuer_template_matches(meta(f'{ENTRA}/%7Btenantid%7D/v2.0'), ORGANIZATIONS)
    for advertised, issuer in ((f'{ENTRA}/{TENANT_GUID}/v2.0', TEMPLATE_ISSUER), (ORGANIZATIONS, f'{ENTRA}/{{tenantid2}}/v2.0'), (ORGANIZATIONS, f'{ENTRA}/{{tenantid}}/v1'), (ORGANIZATIONS, 'https://evil.example/{tenantid}/v2.0'), (f"https://{ENTRA.split('//')[1]}.evil.example/v2.0", TEMPLATE_ISSUER), (ORGANIZATIONS, 'https://login.microsoftonline.com:8443/{tenantid}/v2.0'), (None, TEMPLATE_ISSUER), (ORGANIZATIONS, None)):
        assert not entra_issuer_template_matches(meta(issuer) if issuer else SimpleNamespace(issuer=None), advertised), (advertised, issuer)

def test_template_matches_tolerates_plain_metadata_objects():
    from tools.mcp.auth.coordinator import entra_issuer_template_matches
    assert entra_issuer_template_matches(SimpleNamespace(issuer=TEMPLATE_ISSUER), ORGANIZATIONS)
    assert not entra_issuer_template_matches(SimpleNamespace(issuer=None), ORGANIZATIONS)

@pytest.mark.asyncio
async def test_device_flow_accepts_the_entra_template_document():
    from mcp.client.auth.exceptions import OAuthFlowError
    from tools.mcp.auth.flows import DeviceOAuthMetadata, _device_metadata
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    for advertised in (ORGANIZATIONS, COMMON):

        def handler(request, advertised=advertised):
            path = urlsplit(str(request.url)).path
            doc_path = f'/.well-known/oauth-authorization-server{urlsplit(advertised).path}'
            if path == doc_path:
                return httpx.Response(200, json=_s7__asm_doc(TEMPLATE_ISSUER, device_authorization_endpoint=f'{ENTRA}/devicecode', grant_types_supported=['authorization_code', 'refresh_token', 'urn:ietf:params:oauth:grant-type:device_code']), request=request)
            return httpx.Response(404, request=request)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            assert isinstance(await _device_metadata(client, _s7_RESOURCE, advertised), DeviceOAuthMetadata)
    for advertised, issuer in ((ORGANIZATIONS, 'https://evil.example/{tenantid}/v2.0'), (f'{ENTRA}/{TENANT_GUID}/v2.0', TEMPLATE_ISSUER)):

        def handler(request, issuer=issuer, advertised=advertised):
            path = urlsplit(str(request.url)).path
            doc_path = f'/.well-known/oauth-authorization-server{urlsplit(advertised).path}'
            if path == doc_path:
                return httpx.Response(200, json=_s7__asm_doc(issuer, device_authorization_endpoint=f'{ENTRA}/devicecode'), request=request)
            return httpx.Response(404, request=request)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(OAuthFlowError):
                await _device_metadata(client, _s7_RESOURCE, advertised)

class _StandIn:
    """Resource + Entra authorization server behind one httpx MockTransport."""

    def __init__(self, httpx, asm_doc):
        self.httpx, self.asm_doc, self.hits = (httpx, asm_doc, [])

    def __call__(self, request):
        url = str(request.url)
        path = urlsplit(url).path
        self.hits.append((request.method, url))
        j = lambda status, body, **h: self.httpx.Response(status, json=body, headers=h, request=request)
        if url == _s7_RESOURCE:
            if request.headers.get('Authorization') == 'Bearer AT-1':
                return j(200, {'ok': True})
            return j(401, {}, **{'WWW-Authenticate': 'Bearer resource_metadata="https://sentinel.example/.well-known/oauth-protected-resource/mcp/triage"'})
        if url == 'https://sentinel.example/.well-known/oauth-protected-resource/mcp/triage':
            return j(200, {'resource': _s7_RESOURCE, 'authorization_servers': [ORGANIZATIONS]})
        if url.startswith(ENTRA) and path == _s7_ASM_PATH:
            return j(200, self.asm_doc)
        if url == f'{ENTRA}/register':
            return j(201, {'client_id': 'dcr-1', 'redirect_uris': ['http://127.0.0.1:1/cb'], 'token_endpoint_auth_method': 'none', 'grant_types': ['authorization_code', 'refresh_token'], 'response_types': ['code']})
        if url == f'{ENTRA}/token':
            return j(200, {'access_token': 'AT-1', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'RT-1'})
        return j(404, {})

async def _s7__run_browser_flow(tmp_path, monkeypatch, *, asm_issuer, redirect_iss):
    from mcp.shared.auth import OAuthClientMetadata
    from pydantic import AnyUrl
    from tools.mcp.auth import HermesTokenStorage, _authorization_code_result
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    from tools.mcp.connection import sdk_httpx
    httpx = sdk_httpx()
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    reset_manager_for_tests()
    seen = {}

    async def redirect(url):
        seen['authorize_url'] = url
        seen['state'] = parse_qs(urlsplit(url).query)['state'][0]

    async def callback():
        return _authorization_code_result('code-1', seen['state'], iss=redirect_iss)
    provider = _HERMES_PROVIDER_CLS(server_name='srv', server_url=_s7_RESOURCE, storage=HermesTokenStorage('srv'), client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], client_name='Hermes Agent'), redirect_handler=redirect, callback_handler=callback)
    standin = _StandIn(httpx, _s7__asm_doc(asm_issuer))
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(standin)) as client:
        response = await client.get(_s7_RESOURCE)
    return (response, standin, seen, provider)

@pytest.mark.asyncio
async def test_entra_template_document_completes_the_browser_flow(tmp_path, monkeypatch):
    import json
    response, standin, seen, provider = await _s7__run_browser_flow(tmp_path, monkeypatch, asm_issuer=TEMPLATE_ISSUER, redirect_iss=f'{ENTRA}/{TENANT_GUID}/v2.0')
    assert response.status_code == 200
    assert seen['authorize_url'].startswith(f'{ENTRA}/authorize?')
    assert ('POST', f'{ENTRA}/register') in standin.hits and ('POST', f'{ENTRA}/token') in standin.hits
    assert str(provider.context.oauth_metadata.issuer) == f'{ENTRA}/%7Btenantid%7D/v2.0'
    assert json.loads((tmp_path / 'mcp-tokens' / 'srv.client.json').read_text())['issuer'] == ORGANIZATIONS
    assert json.loads((tmp_path / 'mcp-tokens' / 'srv.json').read_text())['access_token'] == 'AT-1'

@pytest.mark.asyncio
@pytest.mark.parametrize('asm_issuer,redirect_iss', [pytest.param('https://evil.example/{tenantid}/v2.0', f'{ENTRA}/{TENANT_GUID}/v2.0', id='another-host-template'), pytest.param(f'{ENTRA}/{{tenantid}}/v1', f'{ENTRA}/{TENANT_GUID}/v2.0', id='other-path-shape'), pytest.param(TEMPLATE_ISSUER, 'https://evil.example/v2.0', id='redirect-iss-names-another-host')])
async def test_other_entra_like_shapes_are_still_rejected(tmp_path, monkeypatch, asm_issuer, redirect_iss):
    from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError
    with pytest.raises((OAuthFlowError, OAuthRegistrationError)):
        await _s7__run_browser_flow(tmp_path, monkeypatch, asm_issuer=asm_issuer, redirect_iss=redirect_iss)
    assert not (tmp_path / 'mcp-tokens' / 'srv.json').exists()


# --- test_mcp_oauth_import.py ---
_CHILD = '\nimport _thread\nimport inspect\nimport threading\n\nthreading.Lock = lambda: _thread.allocate_lock()  # the pre-3.13 shape: a function, not a class\n\nimport tools.mcp.auth.flows as module\nimport tools.mcp.auth.storage as storage_module\n\nfunctions = [\n    obj\n    for mod in (module, storage_module)\n    for obj in vars(mod).values()\n    if inspect.isfunction(obj) and obj.__module__ == mod.__name__\n]\nassert functions\nfor function in functions:\n    inspect.get_annotations(function)\n'

def test_mcp_oauth_annotations_evaluate_where_threading_lock_is_a_function():
    repo_root = Path(__file__).resolve().parents[3]
    result = subprocess.run([sys.executable, '-c', _CHILD], cwd=repo_root, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr


# --- test_mcp_oauth_integration.py ---
pytest.importorskip('mcp.client.auth.oauth2', reason='MCP SDK 1.26.0+ required')

def _set_interactive_stdin(monkeypatch, *, is_tty: bool=True) -> None:
    from unittest.mock import MagicMock
    mock_stdin = MagicMock()
    mock_stdin.isatty.return_value = is_tty
    monkeypatch.setattr('tools.mcp.auth.flows.sys.stdin', mock_stdin)

@pytest.mark.asyncio
async def test_external_refresh_picked_up_without_restart(tmp_path, monkeypatch):
    """Simulate Cthulhu's cron workflow end-to-end.

    1. A running Hermes session has OAuth tokens loaded in memory.
    2. An external process (cron) writes fresh tokens to disk.
    3. On the next auth flow, the manager's disk-watch invalidates the
       in-memory state so the SDK re-reads from storage.
    4. ``provider.context.current_tokens`` now reflects the new tokens
       with no process restart required.
    """
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp.auth.coordinator import MCPOAuthManager, reset_manager_for_tests
    reset_manager_for_tests()
    token_dir = tmp_path / 'mcp-tokens'
    token_dir.mkdir(parents=True)
    tokens_file = token_dir / 'srv.json'
    client_info_file = token_dir / 'srv.client.json'
    tokens_file.write_text(json.dumps({'access_token': 'OLD_ACCESS', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'OLD_REFRESH'}))
    client_info_file.write_text(json.dumps({'client_id': 'test-client', 'redirect_uris': ['http://127.0.0.1:12345/callback'], 'grant_types': ['authorization_code', 'refresh_token'], 'response_types': ['code'], 'token_endpoint_auth_method': 'none'}))
    mgr = MCPOAuthManager()
    provider = mgr.get_or_build_provider('srv', 'https://example.com/mcp', None)
    assert provider is not None
    await provider._initialize()
    assert provider.context.current_tokens.access_token == 'OLD_ACCESS'
    baseline_changed = await mgr.invalidate_if_disk_changed('srv')
    assert baseline_changed is False
    assert provider._initialized is True
    assert await mgr.invalidate_if_disk_changed('srv') is False
    future_mtime = time.time() + 1
    tokens_file.write_text(json.dumps({'access_token': 'NEW_ACCESS', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'NEW_REFRESH'}))
    os.utime(tokens_file, (future_mtime, future_mtime))
    changed = await mgr.invalidate_if_disk_changed('srv')
    assert changed, 'manager must detect the disk mtime change'
    assert provider._initialized is False, '_initialized must flip so SDK re-reads storage'
    await provider._initialize()
    assert provider.context.current_tokens.access_token == 'NEW_ACCESS'
    assert provider.context.current_tokens.refresh_token == 'NEW_REFRESH'

@pytest.mark.asyncio
async def test_handle_401_deduplicates_concurrent_callers(tmp_path, monkeypatch):
    """Ten concurrent 401 handlers for the same token should fire one recovery.

    Mirrors Claude Code's pending401Handlers dedup pattern — prevents N MCP
    tool calls hitting 401 simultaneously from all independently clearing
    caches and re-reading the keychain (which thrashes the storage and
    bogs down startup per CC-1096).
    """
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    from tools.mcp.auth.coordinator import MCPOAuthManager, reset_manager_for_tests
    reset_manager_for_tests()
    token_dir = tmp_path / 'mcp-tokens'
    token_dir.mkdir(parents=True)
    (token_dir / 'srv.json').write_text(json.dumps({'access_token': 'TOK', 'token_type': 'Bearer', 'expires_in': 3600}))
    mgr = MCPOAuthManager()
    provider = mgr.get_or_build_provider('srv', 'https://example.com/mcp', None)
    assert provider is not None
    call_count = 0
    real_invalidate = mgr.invalidate_if_disk_changed

    async def counting(name, *, hermes_home=None):
        nonlocal call_count
        call_count += 1
        return await real_invalidate(name, hermes_home=hermes_home)
    monkeypatch.setattr(mgr, 'invalidate_if_disk_changed', counting)
    results = await asyncio.gather(*(mgr.handle_401('srv', 'SAME_FAILED_TOKEN') for _ in range(10)))
    assert all(r == results[0] for r in results), 'dedup must return identical result'
    assert call_count == 1, f'expected 1 recovery attempt, got {call_count}'


# --- test_mcp_oauth_issuer_binding.py ---
pytest.importorskip('mcp')

def _token_file(tmp_path):
    return tmp_path / 'mcp-tokens' / 'srv.json'

def _stored(tmp_path, issuer):
    payload = {'access_token': 'a', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'r'}
    if issuer is not None:
        payload['hermes_issuer'] = issuer
    _token_file(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    _token_file(tmp_path).write_text(json.dumps(payload))
    storage = HermesTokenStorage('srv', hermes_home=tmp_path)
    tokens = asyncio.run(storage.get_tokens())
    assert tokens is not None
    return (storage, tokens)

def _context(storage, issuer, tokens=None):
    meta = SimpleNamespace(issuer=issuer) if issuer is not None else None
    return SimpleNamespace(storage=storage, oauth_metadata=meta, current_tokens=tokens)

def test_issuer_mismatch_strips_refresh_token_in_memory_and_on_disk(tmp_path):
    storage, tokens = _stored(tmp_path, 'https://old.example.com')
    ctx = _context(storage, 'https://evil.example.com', tokens)
    enforce_refresh_token_issuer(ctx)
    assert ctx.current_tokens.refresh_token is None
    assert ctx.current_tokens.access_token == 'a'
    on_disk = json.loads(_token_file(tmp_path).read_text())
    assert 'refresh_token' not in on_disk and on_disk['access_token'] == 'a'

def test_matching_issuer_keeps_refresh_token_even_with_trailing_slash(tmp_path):
    storage, tokens = _stored(tmp_path, 'https://as.example.com/')
    ctx = _context(storage, 'https://as.example.com', tokens)
    enforce_refresh_token_issuer(ctx)
    assert ctx.current_tokens.refresh_token == 'r'
    assert json.loads(_token_file(tmp_path).read_text())['refresh_token'] == 'r'

def test_legacy_file_without_issuer_adopts_current_issuer_once(tmp_path):
    storage, tokens = _stored(tmp_path, None)
    enforce_refresh_token_issuer(_context(storage, 'https://as.example.com', tokens))
    assert tokens.refresh_token == 'r'
    assert json.loads(_token_file(tmp_path).read_text())['hermes_issuer'] == 'https://as.example.com'
    storage2 = HermesTokenStorage('srv', hermes_home=tmp_path)
    tokens2 = asyncio.run(storage2.get_tokens())
    assert tokens2 is not None
    enforce_refresh_token_issuer(_context(storage2, 'https://evil.example.com', tokens2))
    assert tokens2.refresh_token is None

def test_set_tokens_stamps_bound_issuer_and_get_tokens_keeps_it_out_of_the_sdk_model(tmp_path):
    storage = HermesTokenStorage('srv', hermes_home=tmp_path)
    bind_issuer_from_context(_context(storage, 'https://as.example.com'))
    asyncio.run(storage.set_tokens(OAuthToken(access_token='a', token_type='Bearer', expires_in=3600, refresh_token='r')))
    assert json.loads(_token_file(tmp_path).read_text())['hermes_issuer'] == 'https://as.example.com'
    fresh = HermesTokenStorage('srv', hermes_home=tmp_path)
    tokens = asyncio.run(fresh.get_tokens())
    assert fresh.loaded_issuer == 'https://as.example.com'
    assert not hasattr(tokens, 'hermes_issuer')


# --- test_mcp_oauth_missing_iss.py ---
_mcp_auth_utils = pytest.importorskip('mcp.client.auth.utils', reason='mcp 2.x SDK not installed')
if not hasattr(_mcp_auth_utils, 'validate_authorization_response_iss'):
    pytest.skip('mcp 2.x SDK not installed (older mcp distribution present)', allow_module_level=True)

class _Provider(HermesProviderMixin, OAuthClientProvider):
    pass

def _provider_for(issuer: str, *, iss_in_redirect: str | None) -> _Provider:
    provider = _Provider.__new__(_Provider)
    meta = OAuthMetadata(issuer=issuer, authorization_endpoint=f'{issuer}/oauth', token_endpoint=f'{issuer}/token', authorization_response_iss_parameter_supported=True)

    async def callback():
        return AuthorizationCodeResult(code='c0de', state='st', iss=iss_in_redirect)
    provider.context = SimpleNamespace(oauth_metadata=meta, callback_handler=callback, client_info=SimpleNamespace(grant_types=['authorization_code']))
    provider._hermes_oauth_flow = 'browser'
    return provider

def _redirect_passes_sdk_check(provider: _Provider) -> bool:
    provider._tolerate_missing_iss_for_known_server()
    result = asyncio.run(provider.context.callback_handler())
    try:
        validate_authorization_response_iss(result.iss, provider.context.oauth_metadata)
    except Exception:
        return False
    return True

@pytest.mark.parametrize('issuer, iss, expected', [('https://api.figma.com', None, True), ('https://api.figma.com', 'https://evil.example', False), ('https://auth.example.com', None, False)])
def test_missing_iss_is_tolerated_for_figma_only(issuer, iss, expected):
    assert _redirect_passes_sdk_check(_provider_for(issuer, iss_in_redirect=iss)) is expected
