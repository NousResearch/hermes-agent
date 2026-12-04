"""Consolidated MCP contract suite (oauth_2): test_mcp_oauth_issuer_origin.py, test_mcp_oauth_login_compat.py, test_mcp_oauth_metadata.py."""

from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import pytest
from urllib.parse import parse_qsl
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from tools.mcp.auth import HermesTokenStorage
from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS

pytest.importorskip('mcp.client.auth.oauth2')
from mcp.shared.auth import OAuthMetadata

# --- test_mcp_oauth_issuer_origin.py ---
_s0_RESOURCE = 'https://res.example/mcp'
AS_ORIGIN = 'https://as.example'
ADVERTISED = f'{AS_ORIGIN}/mcp-issuer'
PATH_DOC = '/.well-known/oauth-authorization-server/mcp-issuer'

@pytest.mark.asyncio
@pytest.mark.parametrize('url', [pytest.param(_s0_RESOURCE, id='mcp-resource'), pytest.param(f'{AS_ORIGIN}/proxy/.well-known/oauth-authorization-server', id='unrelated-prefix'), pytest.param(f'{AS_ORIGIN}/.well-known/oauth-authorization-server-extra', id='suffix-lookalike'), pytest.param(f'{_s0_RESOURCE}?next=/.well-known/oauth-authorization-server', id='query'), pytest.param(f'{_s0_RESOURCE}#/.well-known/openid-configuration', id='fragment')])
async def test_origin_issued_metadata_shim_does_not_read_non_discovery_response(url):
    from tools.mcp.auth.coordinator import HermesProviderMixin

    class ResourceResponse:
        status_code = 200
        request = SimpleNamespace(url=url)

        async def aread(self):
            raise AssertionError('normal MCP resource response must not be consumed as OAuth metadata')
    provider = HermesProviderMixin.__new__(HermesProviderMixin)
    response = ResourceResponse()
    assert await provider._hermes_accept_origin_issued_metadata(response) is response

def _asm(issuer):
    return {'issuer': issuer, 'authorization_endpoint': f'{AS_ORIGIN}/authorize', 'token_endpoint': f'{AS_ORIGIN}/token', 'registration_endpoint': f'{AS_ORIGIN}/register', 'response_types_supported': ['code'], 'code_challenge_methods_supported': ['S256'], 'authorization_response_iss_parameter_supported': True}

class _StandIn:
    """Resource + authorization server behind one httpx MockTransport; ``issuer_doc`` maps ASM path -> document."""

    def __init__(self, httpx, issuer_doc, advertised=ADVERTISED):
        self.httpx, self.issuer_doc, self.advertised, self.hits = (httpx, issuer_doc, advertised, [])

    def __call__(self, request):
        url = str(request.url)
        path = urlsplit(url).path
        self.hits.append((request.method, url))
        j = lambda status, body, **h: self.httpx.Response(status, json=body, headers=h, request=request)
        if url == _s0_RESOURCE:
            if request.headers.get('Authorization') == 'Bearer AT-1':
                return j(200, {'ok': True})
            return j(401, {}, **{'WWW-Authenticate': 'Bearer resource_metadata="https://res.example/.well-known/oauth-protected-resource"'})
        if url == 'https://res.example/.well-known/oauth-protected-resource':
            return j(200, {'resource': _s0_RESOURCE, 'authorization_servers': [self.advertised]})
        if url.startswith(AS_ORIGIN) and path in self.issuer_doc:
            return j(200, self.issuer_doc[path])
        if url == f'{AS_ORIGIN}/register':
            return j(201, {'client_id': 'dcr-1', 'redirect_uris': ['http://127.0.0.1:1/cb'], 'token_endpoint_auth_method': 'none', 'grant_types': ['authorization_code', 'refresh_token'], 'response_types': ['code']})
        if url == f'{AS_ORIGIN}/token':
            return j(200, {'access_token': 'AT-1', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'RT-1'})
        return j(404, {})

async def _run_flow(tmp_path, monkeypatch, issuer_doc, advertised=ADVERTISED, iss=AS_ORIGIN):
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
        return _authorization_code_result('code-1', seen['state'], iss=iss)
    storage = HermesTokenStorage('srv')
    provider = _HERMES_PROVIDER_CLS(server_name='srv', server_url=_s0_RESOURCE, storage=storage, client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], client_name='Hermes Agent'), redirect_handler=redirect, callback_handler=callback)
    standin = _StandIn(httpx, issuer_doc, advertised)
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(standin)) as client:
        response = await client.get(_s0_RESOURCE)
    return (response, standin, seen, provider)

@pytest.mark.asyncio
async def test_origin_issued_document_of_path_scoped_server_completes_the_flow(tmp_path, monkeypatch):
    response, standin, seen, provider = await _run_flow(tmp_path, monkeypatch, {PATH_DOC: _asm(AS_ORIGIN)})
    assert response.status_code == 200
    assert seen['authorize_url'].startswith(f'{AS_ORIGIN}/authorize?')
    assert ('POST', f'{AS_ORIGIN}/register') in standin.hits and ('POST', f'{AS_ORIGIN}/token') in standin.hits
    assert str(provider.context.oauth_metadata.issuer).rstrip('/') == AS_ORIGIN
    assert json.loads((tmp_path / 'mcp-tokens' / 'srv.client.json').read_text())['issuer'] == ADVERTISED
    assert json.loads((tmp_path / 'mcp-tokens' / 'srv.json').read_text())['access_token'] == 'AT-1'

@pytest.mark.asyncio
@pytest.mark.parametrize('issuer_doc', [pytest.param({PATH_DOC: _asm('https://other.example')}, id='different-origin'), pytest.param({'/.well-known/oauth-authorization-server': _asm(AS_ORIGIN)}, id='root-document-only'), pytest.param({PATH_DOC: _asm(f'{AS_ORIGIN}/other-path')}, id='different-path')])
async def test_other_issuer_shapes_are_still_rejected(tmp_path, monkeypatch, issuer_doc):
    from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError
    with pytest.raises((OAuthFlowError, OAuthRegistrationError)):
        await _run_flow(tmp_path, monkeypatch, issuer_doc)
    assert not (tmp_path / 'mcp-tokens' / 'srv.json').exists()

@pytest.mark.asyncio
@pytest.mark.parametrize(('advertised', 'issuer'), [pytest.param(f'{AS_ORIGIN}/', AS_ORIGIN, id='advertised-with-slash'), pytest.param(AS_ORIGIN, f'{AS_ORIGIN}/', id='document-with-slash')])
async def test_root_issuer_differing_only_by_its_trailing_slash_completes_the_flow(tmp_path, monkeypatch, advertised, issuer):
    root_doc = {'/.well-known/oauth-authorization-server': _asm(issuer)}
    response, _, _, _ = await _run_flow(tmp_path, monkeypatch, root_doc, advertised=advertised, iss=issuer)
    assert response.status_code == 200
    assert json.loads((tmp_path / 'mcp-tokens' / 'srv.client.json').read_text())['issuer'] == advertised

@pytest.mark.asyncio
async def test_path_scoped_issuer_differing_only_by_a_trailing_slash_is_still_rejected(tmp_path, monkeypatch):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match='issuer mismatch'):
        await _run_flow(tmp_path, monkeypatch, {PATH_DOC: _asm(f'{ADVERTISED}/')}, iss=f'{ADVERTISED}/')
    assert not (tmp_path / 'mcp-tokens' / 'srv.json').exists()

@pytest.mark.asyncio
async def test_issuer_equal_to_the_advertised_identifier_is_left_to_the_sdk():
    from tools.mcp.auth.coordinator import HermesProviderMixin
    from tools.mcp.connection import sdk_httpx

    class _Provider(HermesProviderMixin):
        context: SimpleNamespace
    httpx = sdk_httpx()
    provider = _Provider.__new__(_Provider)
    provider.context = SimpleNamespace(auth_server_url=f'{AS_ORIGIN}/', oauth_metadata=None)
    request = httpx.Request('GET', f'{AS_ORIGIN}/.well-known/oauth-authorization-server')
    response = httpx.Response(200, json=_asm(f'{AS_ORIGIN}/'), request=request)
    assert await provider._hermes_accept_origin_issued_metadata(response) is response
    assert provider.context.oauth_metadata is None


# --- test_mcp_oauth_login_compat.py ---
pytest.importorskip('mcp.client.auth.oauth2')
_s1_RESOURCE = 'https://mcp.example/mcp'
AS = 'https://auth.example'
MONDAY = 'https://auth.monday.com'

def _open_event_stream(httpx):
    """An anonymous ``text/event-stream`` answer the server keeps open: one event, then silence."""
    import asyncio

    class OpenEventStream(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'event: message\ndata: {"jsonrpc": "2.0", "id": 1, "result": {}}\n\n'
            await asyncio.Event().wait()

        async def aclose(self):
            self.closed = True
    return OpenEventStream()

def _server(httpx, log, *, anonymous_ok: bool, issuer: str, sse=None):
    origin = issuer.split('/mcp')[0]

    def handler(request):
        url = str(request.url).split('?')[0]
        log.append(url)
        j = lambda status, body, **h: httpx.Response(status, json=body, headers=h, request=request)
        if url == _s1_RESOURCE:
            if request.headers.get('Authorization') == 'Bearer AT-1':
                return j(200, {'authed': True})
            if sse is not None:
                return httpx.Response(200, headers={'Content-Type': 'text/event-stream'}, stream=sse, request=request)
            if anonymous_ok:
                return j(200, {'authed': False})
            return j(401, {}, **{'WWW-Authenticate': 'Bearer'})
        if url == 'https://mcp.example/.well-known/oauth-protected-resource/mcp':
            return j(200, {'resource': _s1_RESOURCE, 'authorization_servers': [issuer]})
        if url.startswith(origin) and '/.well-known/oauth-authorization-server' in url:
            return j(200, {'issuer': issuer, 'authorization_endpoint': f'{origin}/authorize', 'token_endpoint': f'{origin}/token', 'response_types_supported': ['code'], 'code_challenge_methods_supported': ['S256'], 'authorization_response_iss_parameter_supported': True})
        if url == f'{origin}/token':
            return j(200, {'access_token': 'AT-1', 'token_type': 'Bearer', 'expires_in': 3600, 'refresh_token': 'RT-1'})
        return j(404, {})
    return handler

async def _get(tmp_path, monkeypatch, *, anonymous_ok=False, issuer=AS, redirect_iss=None, login=False, sse=None):
    import contextlib
    from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata
    from pydantic import AnyUrl
    from tools.mcp.connection import sdk_httpx
    from tools.mcp.auth import HermesTokenStorage, _authorization_code_result
    from tools.mcp.auth.coordinator import _HERMES_PROVIDER_CLS, reset_manager_for_tests
    from tools.mcp.auth.coordinator import request_authorization
    httpx = sdk_httpx()
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    reset_manager_for_tests()
    log, seen = ([], [])
    storage = HermesTokenStorage('srv')
    await storage.set_client_info(OAuthClientInformationFull(client_id='pre-1', client_secret='s', redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], token_endpoint_auth_method='client_secret_post'))

    async def redirect(url):
        seen.append(dict(parse_qsl(urlsplit(url).query)))

    async def callback():
        return _authorization_code_result('code-1', seen[-1]['state'], redirect_iss or issuer)
    provider = _HERMES_PROVIDER_CLS(server_name='srv', server_url=_s1_RESOURCE, storage=storage, preregistered=True, client_metadata=OAuthClientMetadata(redirect_uris=[AnyUrl('http://127.0.0.1:1/cb')], client_name='Hermes'), redirect_handler=redirect, callback_handler=callback)
    scope = request_authorization() if login else contextlib.nullcontext()
    async with httpx.AsyncClient(auth=provider, transport=httpx.MockTransport(_server(httpx, log, anonymous_ok=anonymous_ok, issuer=issuer, sse=sse))) as client:
        with scope:
            response = await client.get(_s1_RESOURCE)
    return (response.json(), seen, log)

@pytest.mark.asyncio
async def test_login_authorizes_a_server_that_lists_tools_anonymously(tmp_path, monkeypatch):
    body, seen, log = await _get(tmp_path, monkeypatch, anonymous_ok=True, login=True)
    assert body == {'authed': True}
    assert len(seen) == 1 and f'{AS}/token' in log

@pytest.mark.asyncio
async def test_background_connect_to_anonymous_server_never_authorizes(tmp_path, monkeypatch):
    body, seen, log = await _get(tmp_path, monkeypatch, anonymous_ok=True)
    assert body == {'authed': False}
    assert seen == [] and log == [_s1_RESOURCE]

@pytest.mark.asyncio
async def test_login_does_not_wait_for_an_open_anonymous_event_stream(tmp_path, monkeypatch):
    import asyncio
    from tools.mcp.connection import sdk_httpx
    stream = _open_event_stream(sdk_httpx())
    body, seen, _ = await asyncio.wait_for(_get(tmp_path, monkeypatch, login=True, sse=stream), timeout=10)
    assert body == {'authed': True} and len(seen) == 1
    assert stream.closed

@pytest.mark.asyncio
async def test_monday_origin_iss_of_its_path_issuer_is_accepted(tmp_path, monkeypatch):
    body, _, _ = await _get(tmp_path, monkeypatch, issuer=f'{MONDAY}/mcp', redirect_iss=MONDAY)
    assert body == {'authed': True}

@pytest.mark.parametrize('issuer,redirect_iss', [(f'{AS}/mcp', AS), (f'{MONDAY}/mcp', 'https://evil.example'), (f'{MONDAY}/mcp', f'{MONDAY}/other'), (AS, 'https://evil.example')])
@pytest.mark.asyncio
async def test_any_other_iss_mismatch_is_still_rejected(tmp_path, monkeypatch, issuer, redirect_iss):
    from mcp.client.auth.exceptions import OAuthFlowError
    with pytest.raises(OAuthFlowError, match='iss'):
        await _get(tmp_path, monkeypatch, issuer=issuer, redirect_iss=redirect_iss)

def test_redirect_iss_wrapper_is_installed_once_per_provider():
    from types import SimpleNamespace
    from tools.mcp.auth.coordinator import HermesProviderMixin

    async def callback():
        return None
    provider = HermesProviderMixin.__new__(HermesProviderMixin)
    provider.context = SimpleNamespace(callback_handler=callback)
    provider._normalize_redirect_iss()
    first = provider.context.callback_handler
    provider._normalize_redirect_iss()
    assert provider.context.callback_handler is first is not callback


# --- test_mcp_oauth_metadata.py ---
pytest.importorskip('mcp.shared.auth', reason='MCP SDK not installed')

def _make_metadata(token_endpoint: str='https://auth.example.com/oauth/token') -> OAuthMetadata:
    return OAuthMetadata.model_validate({'issuer': 'https://auth.example.com', 'authorization_endpoint': 'https://auth.example.com/oauth/authorize', 'token_endpoint': token_endpoint, 'response_types_supported': ['code']})

class TestMetadataStorage:

    def test_save_and_load_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        storage = HermesTokenStorage('example-server')
        meta = _make_metadata()
        storage.save_oauth_metadata(meta)
        meta_path = tmp_path / 'mcp-tokens' / 'example-server.meta.json'
        assert meta_path.exists()
        loaded = storage.load_oauth_metadata()
        assert loaded is not None
        assert str(loaded.token_endpoint) == 'https://auth.example.com/oauth/token'
        assert str(loaded.issuer).rstrip('/') == 'https://auth.example.com'

    def test_remove_deletes_meta_file(self, tmp_path, monkeypatch):
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        storage = HermesTokenStorage('cleanup-server')
        storage.save_oauth_metadata(_make_metadata())
        assert storage._meta_path().exists()
        storage.remove()
        assert not storage._meta_path().exists()

def _manager_provider_with_context(storage: HermesTokenStorage, **context_attrs):
    """Build an uninitialized manager provider with a mocked context.

    Bypasses the full OAuthClientProvider init so we can exercise the
    override logic in isolation.
    """
    if _HERMES_PROVIDER_CLS is None:
        pytest.skip('MCP SDK auth not available')
    provider = _HERMES_PROVIDER_CLS.__new__(_HERMES_PROVIDER_CLS)
    provider._hermes_server_name = context_attrs.get('server_name', 'srv')
    context = MagicMock()
    context.storage = storage
    context.oauth_metadata = context_attrs.get('oauth_metadata')
    context.current_tokens = context_attrs.get('current_tokens')
    context.server_url = context_attrs.get('server_url', 'https://example.com')
    context.update_token_expiry = MagicMock()
    provider.context = context
    return provider

class TestManagerOAuthProviderMetadata:

    def test_initialize_restores_metadata_from_disk(self, tmp_path, monkeypatch):
        """Cold-load: if we have no in-memory metadata but disk has some, restore it."""
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        storage = HermesTokenStorage('mgr-srv')
        storage.save_oauth_metadata(_make_metadata('https://mgr.example.com/token'))
        provider = _manager_provider_with_context(storage, oauth_metadata=None)
        with patch.object(_HERMES_PROVIDER_CLS.__bases__[-1], '_initialize', new=AsyncMock()):
            asyncio.run(provider._initialize())
        assert provider.context.oauth_metadata is not None
        assert str(provider.context.oauth_metadata.token_endpoint) == 'https://mgr.example.com/token'

    def test_async_auth_flow_persists_on_completion(self, tmp_path, monkeypatch):
        """End-to-end: running the wrapped auth_flow persists discovered metadata."""
        monkeypatch.setenv('HERMES_HOME', str(tmp_path))
        storage = HermesTokenStorage('flow-srv')
        provider = _manager_provider_with_context(storage, oauth_metadata=_make_metadata('https://flow.example.com/token'), server_name='flow-srv')

        async def fake_parent_flow(self, request):
            if False:
                yield
        manager = MagicMock()
        manager.invalidate_if_disk_changed = AsyncMock(return_value=False)
        with patch.object(_HERMES_PROVIDER_CLS.__bases__[-1], 'async_auth_flow', new=fake_parent_flow), patch('tools.mcp.auth.coordinator.get_manager', return_value=manager):

            async def drive():
                gen = provider.async_auth_flow(MagicMock())
                async for _ in gen:
                    pass
            asyncio.run(drive())
        loaded = storage.load_oauth_metadata()
        assert loaded is not None
        assert str(loaded.token_endpoint) == 'https://flow.example.com/token'
