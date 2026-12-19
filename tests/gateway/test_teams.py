"""Tests for the Microsoft Teams platform adapter plugin."""

import asyncio
import json
import sys
import threading
import types
from base64 import urlsafe_b64encode
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt import PyJWKClient, PyJWTError, decode
from jwt.algorithms import RSAAlgorithm

from gateway.config import PlatformConfig
from tests.gateway._plugin_adapter_loader import load_plugin_adapter


# ---------------------------------------------------------------------------
# SDK Mock — install in sys.modules before importing the adapter
# ---------------------------------------------------------------------------

def _ensure_teams_mock():
    """Install a teams SDK mock in sys.modules if the real package isn't present."""
    if "microsoft_teams" in sys.modules and hasattr(sys.modules["microsoft_teams"], "__file__"):
        return

    # Build the module hierarchy
    microsoft_teams = types.ModuleType("microsoft_teams")
    microsoft_teams_apps = types.ModuleType("microsoft_teams.apps")
    microsoft_teams_api = types.ModuleType("microsoft_teams.api")
    microsoft_teams_api_activities = types.ModuleType("microsoft_teams.api.activities")
    microsoft_teams_api_activities_typing = types.ModuleType("microsoft_teams.api.activities.typing")
    microsoft_teams_api_activities_invoke = types.ModuleType("microsoft_teams.api.activities.invoke")
    microsoft_teams_api_activities_invoke_adaptive_card = types.ModuleType(
        "microsoft_teams.api.activities.invoke.adaptive_card"
    )
    microsoft_teams_api_activities_invoke_file_consent = types.ModuleType(
        "microsoft_teams.api.activities.invoke.file_consent"
    )
    microsoft_teams_common = types.ModuleType("microsoft_teams.common")
    microsoft_teams_common_http = types.ModuleType("microsoft_teams.common.http")
    microsoft_teams_common_http_client = types.ModuleType("microsoft_teams.common.http.client")
    microsoft_teams_api_models = types.ModuleType("microsoft_teams.api.models")
    microsoft_teams_api_models_adaptive_card = types.ModuleType("microsoft_teams.api.models.adaptive_card")
    microsoft_teams_api_models_file = types.ModuleType("microsoft_teams.api.models.file")
    microsoft_teams_api_models_invoke_response = types.ModuleType("microsoft_teams.api.models.invoke_response")
    microsoft_teams_cards = types.ModuleType("microsoft_teams.cards")
    microsoft_teams_apps_http = types.ModuleType("microsoft_teams.apps.http")
    microsoft_teams_apps_http_adapter = types.ModuleType("microsoft_teams.apps.http.adapter")

    # App class mock
    class MockApp:
        def __init__(self, **kwargs):
            self._client_id = kwargs.get("client_id")
            self.server = MagicMock()
            self.server.handle_request = AsyncMock(return_value={"status": 200, "body": None})
            self.credentials = MagicMock()
            self.credentials.client_id = self._client_id

        @property
        def id(self):
            return self._client_id

        def on_message(self, func):
            self._message_handler = func
            return func

        def on_card_action(self, func):
            self._card_action_handler = func
            return func

        def on_file_consent(self, func):
            self._file_consent_handler = func
            return func

        async def initialize(self):
            pass

        async def send(self, conversation_id, activity):
            result = MagicMock()
            result.id = "sent-activity-id"
            return result

        async def start(self, port=3978):
            pass

        async def stop(self):
            pass

    microsoft_teams_apps.App = MockApp
    microsoft_teams_apps.ActivityContext = MagicMock
    microsoft_teams_common_http_client.ClientOptions = MagicMock

    # MessageActivity mock
    microsoft_teams_api.MessageActivity = MagicMock
    microsoft_teams_api.ConversationReference = MagicMock
    microsoft_teams_api.MessageActivityInput = MagicMock
    microsoft_teams_api.Attachment = MagicMock

    # TypingActivityInput mock
    class MockTypingActivityInput:
        pass

    microsoft_teams_api_activities_typing.TypingActivityInput = MockTypingActivityInput

    # Adaptive card invoke activity mock
    microsoft_teams_api_activities_invoke_adaptive_card.AdaptiveCardInvokeActivity = MagicMock

    # File-consent invoke activity mock (real symbol in microsoft-teams-apps 2.1.1)
    microsoft_teams_api_activities_invoke_file_consent.FileConsentInvokeActivity = MagicMock

    # Adaptive card response mocks
    microsoft_teams_api_models_adaptive_card.AdaptiveCardActionCardResponse = MagicMock
    microsoft_teams_api_models_adaptive_card.AdaptiveCardActionMessageResponse = MagicMock

    # File consent/info card mocks (real models in microsoft-teams-apps 2.1.1)
    microsoft_teams_api_models_file.FileConsentCard = MagicMock
    microsoft_teams_api_models_file.FileInfoCard = MagicMock

    # Invoke response mocks
    class MockInvokeResponse:
        def __init__(self, status=200, body=None):
            self.status = status
            self.body = body

    microsoft_teams_api_models_invoke_response.InvokeResponse = MockInvokeResponse
    microsoft_teams_api_models_invoke_response.AdaptiveCardInvokeResponse = MagicMock

    # Cards mocks
    class MockAdaptiveCard:
        def with_version(self, v):
            return self

        def with_body(self, body):
            return self

        def with_actions(self, actions):
            return self

    microsoft_teams_cards.AdaptiveCard = MockAdaptiveCard
    microsoft_teams_cards.ExecuteAction = MagicMock
    microsoft_teams_cards.TextBlock = MagicMock

    # HttpRequest TypedDict mock
    def HttpRequest(body=None, headers=None):
        return {"body": body, "headers": headers}

    # HttpResponse TypedDict mock
    HttpResponse = dict
    HttpMethod = str
    from typing import Callable
    HttpRouteHandler = Callable

    microsoft_teams_apps_http_adapter.HttpRequest = HttpRequest
    microsoft_teams_apps_http_adapter.HttpResponse = HttpResponse
    microsoft_teams_apps_http_adapter.HttpMethod = HttpMethod
    microsoft_teams_apps_http_adapter.HttpRouteHandler = HttpRouteHandler

    # Wire the hierarchy
    for name, mod in {
        "microsoft_teams": microsoft_teams,
        "microsoft_teams.apps": microsoft_teams_apps,
        "microsoft_teams.api": microsoft_teams_api,
        "microsoft_teams.api.activities": microsoft_teams_api_activities,
        "microsoft_teams.api.activities.typing": microsoft_teams_api_activities_typing,
        "microsoft_teams.api.activities.invoke": microsoft_teams_api_activities_invoke,
        "microsoft_teams.api.activities.invoke.adaptive_card": microsoft_teams_api_activities_invoke_adaptive_card,
        "microsoft_teams.api.activities.invoke.file_consent": microsoft_teams_api_activities_invoke_file_consent,
        "microsoft_teams.common": microsoft_teams_common,
        "microsoft_teams.common.http": microsoft_teams_common_http,
        "microsoft_teams.common.http.client": microsoft_teams_common_http_client,
        "microsoft_teams.api.models": microsoft_teams_api_models,
        "microsoft_teams.api.models.adaptive_card": microsoft_teams_api_models_adaptive_card,
        "microsoft_teams.api.models.file": microsoft_teams_api_models_file,
        "microsoft_teams.api.models.invoke_response": microsoft_teams_api_models_invoke_response,
        "microsoft_teams.cards": microsoft_teams_cards,
        "microsoft_teams.apps.http": microsoft_teams_apps_http,
        "microsoft_teams.apps.http.adapter": microsoft_teams_apps_http_adapter,
    }.items():
        sys.modules.setdefault(name, mod)


_ensure_teams_mock()

# Load plugins/platforms/teams/adapter.py under a unique module name
# (plugin_adapter_teams) so it cannot collide with sibling plugin adapters.
_teams_mod = load_plugin_adapter("teams")

_teams_mod.AIOHTTP_AVAILABLE = True
# SDK import is deferred (#62935); bind mocked symbols the same way connect()
# does, but skip the real lazy-installer so collection does not pip-install
# microsoft-teams-apps.


def _bind_mock_sdk(feature, importer, target_globals, **kwargs):
    target_globals.update(importer())
    return True


with patch("pm.extras.ensure_and_bind", _bind_mock_sdk):
    assert _teams_mod.check_teams_requirements() is True
_teams_mod.TEAMS_SDK_AVAILABLE = True

# Ensure SDK symbols that were None (import failed on Python <3.12) are
# replaced with the mocked versions so runtime calls don't silently no-op.
import sys as _sys
_mt = _sys.modules.get("microsoft_teams.api.activities.typing")
if _mt and _teams_mod.TypingActivityInput is None:
    _teams_mod.TypingActivityInput = _mt.TypingActivityInput

TeamsAdapter = _teams_mod.TeamsAdapter
from plugins.platforms.teams.summary_writer import TeamsSummaryWriter
check_requirements = _teams_mod.check_requirements
check_teams_requirements = _teams_mod.check_teams_requirements
validate_config = _teams_mod.validate_config
register = _teams_mod.register


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(**extra):
    return PlatformConfig(enabled=True, extra=extra)


# ---------------------------------------------------------------------------
# Tests: Webhook
# ---------------------------------------------------------------------------

_APP_ID = "00000000-0000-4000-8000-000000000001"
_TENANT = "00000000-0000-4000-8000-000000000002"
_OTHER_TENANT = "00000000-0000-4000-8000-000000000003"
_BOT_ISSUER = "https://api.botframework.com"


def _fixture_token(claims, alg="RS256", *, headers=None):
    header, claims = (
        urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")
        for data in ({"alg": alg, **({"kid": "fixture"} if headers is None else headers)}, claims)
    )
    return f"{header}.{claims}.Zml4dHVyZQ"


@pytest.fixture
def webhook(monkeypatch):
    """Use the real adapter and router with an SDK boundary that does no I/O."""
    from aiohttp.test_utils import make_mocked_request

    fetch = MagicMock()
    dispatch = AsyncMock()
    gateway_thread = threading.get_ident()

    async def validate(token, _service_url):
        if check_keys:
            claims = decode(token, options={"verify_signature": False})
            target = sdk_validator._get_entra_validator(claims["tid"]) if "tid" in claims else sdk_validator._service_validator
            target._jwks_client.get_signing_key_from_jwt(token)
        else:
            fetch(threading.get_ident() == gateway_thread)
        return {}

    def key_validator(tenant):
        return SimpleNamespace(_jwks_client=PyJWKClient(f"https://example.invalid/{tenant}/keys"))

    tenants = {}

    cache_size = 100

    def entra_validator(tenant):
        if tenant not in tenants:
            tenants[tenant] = key_validator(tenant)
            if len(tenants) > cache_size:
                tenants.pop(next(iter(tenants)))
        return tenants[tenant]

    sdk_validator = SimpleNamespace(
        validate_token=validate, _service_validator=key_validator("connector"), _get_entra_validator=entra_validator,
        _entra_validators_by_tenant=tenants,
    )
    check_keys = False

    class SdkApp:
        def __init__(self, *, client_id, http_server_adapter, **_):
            self.id = client_id
            self.cloud = SimpleNamespace(token_issuer=_BOT_ISSUER, login_endpoint="https://login.microsoftonline.com")
            self.bridge = http_server_adapter
            self.server = SimpleNamespace(_token_validator=sdk_validator)

        @staticmethod
        def on_message(handler):
            return handler

        on_card_action = on_message
        on_file_consent = on_message

        async def initialize(self):
            async def handle(request):
                auth = request["headers"].get("authorization") or request["headers"].get("Authorization") or ""
                if not auth.startswith("Bearer "):
                    return {"status": 401}
                try:
                    await self.server._token_validator.validate_token(auth.removeprefix("Bearer "), None)
                except PyJWTError:
                    return {"status": 401}
                await dispatch(request["body"])
                return {"status": 200}

            self.bridge.register_route("POST", "/api/messages", handle)

    monkeypatch.setattr(_teams_mod, "_jwks_misses", deque(), raising=False)
    listener = AsyncMock(return_value=None)
    monkeypatch.setattr(_teams_mod, "App", SdkApp)
    monkeypatch.setattr("gateway.platforms.shared_ingress.bind_listener", listener)

    async def open_webhook(*, check_jwks=False, tenant_capacity=100):
        nonlocal check_keys, cache_size
        check_keys, cache_size = check_jwks, tenant_capacity
        if check_keys:
            monkeypatch.setattr("jwt.PyJWKClient.fetch_data", lambda client: fetch(client.uri))
        adapter = TeamsAdapter(_make_config(client_id=_APP_ID, client_secret="fixture", tenant_id=_TENANT))
        assert await adapter.connect()
        call = listener.await_args
        assert call is not None
        web_app = call.args[1]

        async def post(token, *, on_body=None, body_gate=None, headers=None):
            async def body():
                if on_body:
                    on_body()
                if body_gate is not None:
                    await body_gate.wait()
                return {"type": "message"}

            if headers is None:
                headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
            request = make_mocked_request("POST", "/api/messages", headers, app=web_app)
            monkeypatch.setattr(request, "json", body)
            return await web_app._handle(request)

        return post, fetch, dispatch

    return open_webhook


@pytest.mark.asyncio
@pytest.mark.parametrize("claims,alg", [
    ({"aud": "other-app", "iss": _BOT_ISSUER}, "RS256"),
    ({"aud": _APP_ID, "iss": "https://example.invalid/"}, "RS256"),
    ({"aud": _APP_ID, "iss": f"https://sts.windows.net/{_TENANT}/", "tid": _OTHER_TENANT}, "RS256"),
    ({"aud": _APP_ID, "iss": "https://login.microsoftonline.com/unknown/v2.0", "tid": "unknown"}, "RS256"),
    ({"aud": _APP_ID, "iss": _BOT_ISSUER}, "HS256"),
])
async def test_webhook_rejects_unsuitable_tokens_before_sdk(webhook, claims, alg):
    post, fetch, dispatch = await webhook()

    assert (await post(_fixture_token(claims, alg))).status == 401
    fetch.assert_not_called()
    dispatch.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("claims", [
    {"aud": _APP_ID, "iss": _BOT_ISSUER},
    {"aud": f"api://{_APP_ID}", "iss": f"https://sts.windows.net/{_TENANT}/", "tid": _TENANT},
    {"aud": [f"api://botid-{_APP_ID}"], "iss": f"https://login.microsoftonline.com/{_OTHER_TENANT}/v2.0", "tid": _OTHER_TENANT},
], ids=["bot-connector", "entra-v1-home-tenant", "entra-v2-customer-tenant"])
async def test_webhook_validates_plausible_tokens_off_gateway_loop(webhook, claims):
    post, fetch, dispatch = await webhook()

    assert (await post(_fixture_token(claims))).status == 200
    fetch.assert_called_once_with(False)
    dispatch.assert_awaited_once_with({"type": "message"})


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [{}, {"kid": ""}, {"kid": 42}], ids=["missing", "empty", "non-string"])
async def test_webhook_rejects_invalid_key_selector(webhook, headers):
    post, fetch, dispatch = await webhook()
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER}, headers=headers)
    assert (await post(token)).status == 401
    fetch.assert_not_called()
    dispatch.assert_not_called()


@pytest.mark.asyncio
async def test_webhook_still_requires_sdk_validation(webhook):
    post, fetch, dispatch = await webhook()
    fetch.side_effect = PyJWTError("fixture signature did not verify")

    assert (await post(_fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER}))).status == 401
    fetch.assert_called_once_with(False)
    dispatch.assert_not_called()


@pytest.mark.asyncio
async def test_webhook_keeps_lookup_serial_after_request_cancellation(webhook, monkeypatch):
    post, fetch, dispatch = await webhook()
    started, next_body = asyncio.Event(), asyncio.Event()
    unblock = threading.Event()
    loop = asyncio.get_running_loop()
    submit = AsyncMock(wraps=asyncio.to_thread)
    monkeypatch.setattr(asyncio, "to_thread", submit)

    def block_lookup(on_gateway):
        if on_gateway:  # Fail on the old path without stalling the test loop.
            loop.call_soon(started.set)
            return
        loop.call_soon_threadsafe(started.set)
        assert unblock.wait(5)

    fetch.side_effect = block_lookup
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER})
    first = asyncio.create_task(post(token))
    second = None
    try:
        await asyncio.wait_for(started.wait(), 5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        second = asyncio.create_task(post(token, on_body=lambda: loop.call_soon(next_body.set)))
        await asyncio.wait_for(next_body.wait(), 5)
        submit.assert_awaited_once()
    finally:
        unblock.set()
        await asyncio.gather(first, return_exceptions=True)
        if second is not None:
            await asyncio.wait_for(second, 5)
    assert fetch.call_count == 2
    dispatch.assert_awaited_once()


@pytest.mark.asyncio
async def test_webhook_refuses_overflow_before_reading_body(webhook):
    post, fetch, _ = await webhook()
    started, full = asyncio.Event(), asyncio.Event()
    unblock = threading.Event()
    loop = asyncio.get_running_loop()

    def block_lookup(_):
        loop.call_soon_threadsafe(started.set)
        assert unblock.wait(5)

    parsed = MagicMock()
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER})
    # Completed and rejected requests must neither leak nor double-release a slot.
    assert (await post(token)).status == 200
    assert (await post(_fixture_token({"aud": "other-app", "iss": _BOT_ISSUER}))).status == 401
    fetch.side_effect = block_lookup
    requests = [asyncio.create_task(post(token))]
    try:
        await asyncio.wait_for(started.wait(), 2)
        requests.extend(asyncio.create_task(post(token)) for _ in range(2))
        requests.append(asyncio.create_task(post(token, on_body=full.set)))
        await asyncio.wait_for(full.wait(), 2)
        response = await asyncio.wait_for(post(token, on_body=parsed), 2)
        assert response.status == 503
        parsed.assert_not_called()
    finally:
        unblock.set()
        await asyncio.gather(*requests, return_exceptions=True)
    assert (await post(token)).status == 200


@pytest.mark.asyncio
async def test_webhook_activity_handling_does_not_hold_admission_slots(webhook):
    post, _, dispatch = await webhook()
    entered, finish = asyncio.Event(), asyncio.Event()
    count = 0

    async def handle_activity(_body):
        nonlocal count
        count += 1
        if count == 4:
            entered.set()
        if count <= 4:
            await finish.wait()

    dispatch.side_effect = handle_activity
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER})
    requests = [asyncio.create_task(post(token)) for _ in range(4)]
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert (await asyncio.wait_for(post(token), 2)).status == 200
    finally:
        finish.set()
        await asyncio.gather(*requests)


@pytest.mark.asyncio
async def test_webhook_slow_bodies_do_not_starve_valid_requests(webhook):
    post, _, _ = await webhook()
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER})
    reading = [asyncio.Event() for _ in range(4)]
    release_bodies = asyncio.Event()
    stalled = [asyncio.create_task(post(token, on_body=ev.set, body_gate=release_bodies)) for ev in reading]
    try:
        await asyncio.wait_for(asyncio.gather(*(ev.wait() for ev in reading)), 2)
        assert (await asyncio.wait_for(post(token), 2)).status == 200
    finally:
        release_bodies.set()
        responses = await asyncio.gather(*stalled)
    assert [response.status for response in responses] == [200] * 4
    parsed = MagicMock()
    assert (await post(None, on_body=parsed)).status == 401
    parsed.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("name,scheme,status", [
    ("Authorization", "Bearer ", 200), ("authorization", "Bearer ", 200),
    ("AUTHORIZATION", "Bearer ", 401), ("Authorization", "bearer ", 401),
    ("authorization", "Bearer  ", 401),
])
async def test_webhook_uses_one_header_precheck(webhook, monkeypatch, name, scheme, status):
    post, fetch, _ = await webhook()
    import jwt

    check = MagicMock(wraps=jwt.get_unverified_header)
    monkeypatch.setattr(jwt, "get_unverified_header", check)
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER})
    parsed = MagicMock()
    response = await post(None, headers={name: scheme + token}, on_body=parsed)
    assert response.status == status
    if status == 200:
        check.assert_called_once_with(token)
        fetch.assert_called_once_with(False)
    else:
        parsed.assert_not_called()
        fetch.assert_not_called()


@pytest.mark.asyncio
async def test_webhook_body_deadline_returns_408_without_validation(webhook, monkeypatch):
    post, fetch, _ = await webhook()
    monkeypatch.setattr(_teams_mod, "_WEBHOOK_BODY_TIMEOUT", 0.0)
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER})
    assert (await asyncio.wait_for(post(token, body_gate=asyncio.Event()), 2)).status == 408
    fetch.assert_not_called()
    assert (await post(token)).status == 200


@pytest.mark.asyncio
async def test_webhook_rechecks_capacity_after_body_arrives(webhook):
    post, fetch, _ = await webhook()
    reading, body_ready, lookup_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    unblock = threading.Event()
    loop = asyncio.get_running_loop()

    def block_lookup(_):
        loop.call_soon_threadsafe(lookup_started.set)
        assert unblock.wait(5)

    fetch.side_effect = block_lookup
    token = _fixture_token({"aud": _APP_ID, "iss": _BOT_ISSUER})
    slow = asyncio.create_task(post(token, on_body=reading.set, body_gate=body_ready))
    requests = [slow]
    try:
        await asyncio.wait_for(reading.wait(), 2)
        requests.extend(asyncio.create_task(post(token)) for _ in range(3))
        full = asyncio.Event()
        requests.append(asyncio.create_task(post(token, on_body=full.set)))
        await asyncio.wait_for(full.wait(), 2)
        await asyncio.wait_for(lookup_started.wait(), 2)
        body_ready.set()
        response = await asyncio.wait_for(slow, 2)
        assert response.status == 503
        assert response.headers["Retry-After"] == "1"
    finally:
        body_ready.set()
        unblock.set()
        await asyncio.gather(*requests, return_exceptions=True)


@pytest.mark.asyncio
async def test_webhook_limits_cold_key_lookups_without_blocking_a_cached_key(webhook, monkeypatch):
    now = 100.0
    monkeypatch.setattr(_teams_mod, "monotonic", lambda: now, raising=False)
    post, fetch, _ = await webhook(check_jwks=True)
    key = RSAAlgorithm.to_jwk(rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key(), as_dict=True)
    fetch.return_value = {"keys": [dict(key, kid="fixture", use="sig")]}
    connector = {"aud": _APP_ID, "iss": _BOT_ISSUER}
    entra = {"aud": _APP_ID, "iss": f"https://sts.windows.net/{_TENANT}/", "tid": _TENANT}
    customer = {"aud": _APP_ID, "iss": f"https://sts.windows.net/{_OTHER_TENANT}/", "tid": _OTHER_TENANT}

    assert (await post(_fixture_token(connector))).status == 200
    assert (await post(_fixture_token(entra))).status == 200
    assert (await post(_fixture_token(customer))).status == 200
    now += 0.1
    response = await post(_fixture_token(connector, headers={"kid": "rotation-fixture"}))
    assert response.status == 503
    assert response.headers["Retry-After"] == "10"
    assert (await post(_fixture_token(connector))).status == 200
    assert fetch.call_count == 3
    now += 9.9
    assert (await post(_fixture_token(connector, headers={"kid": "rotation-fixture"}))).status == 401
    assert fetch.call_count == 4


@pytest.mark.asyncio
async def test_webhook_refused_cold_tenant_does_not_displace_warm_tenant(webhook, monkeypatch):
    monkeypatch.setattr(_teams_mod, "monotonic", lambda: 100.0)
    post, fetch, _ = await webhook(check_jwks=True, tenant_capacity=1)
    key = RSAAlgorithm.to_jwk(rsa.generate_private_key(public_exponent=65537, key_size=2048).public_key(), as_dict=True)
    fetch.return_value = {"keys": [dict(key, kid="fixture", use="sig")]}

    def entra(tenant):
        return _fixture_token({"aud": _APP_ID, "iss": f"https://sts.windows.net/{tenant}/", "tid": tenant})

    connector = {"aud": _APP_ID, "iss": _BOT_ISSUER}
    assert (await post(_fixture_token(connector, headers={"kid": "rotation-fixture"}))).status == 401
    assert (await post(_fixture_token(connector))).status == 200
    assert (await post(entra(_TENANT))).status == 200
    assert fetch.call_count == 3

    assert (await post(entra(_OTHER_TENANT))).status == 503
    assert (await post(entra(_TENANT))).status == 200
    assert fetch.call_count == 3


# ---------------------------------------------------------------------------
# Tests: Requirements
# ---------------------------------------------------------------------------

class TestTeamsRequirements:





    def test_validate_config_with_env(self, monkeypatch):
        monkeypatch.setenv("TEAMS_CLIENT_ID", "test-id")
        monkeypatch.setenv("TEAMS_CLIENT_SECRET", "test-secret")
        monkeypatch.setenv("TEAMS_TENANT_ID", "test-tenant")
        assert validate_config(_make_config()) is True

    def test_validate_config_from_extra(self, monkeypatch):
        monkeypatch.delenv("TEAMS_CLIENT_ID", raising=False)
        monkeypatch.delenv("TEAMS_CLIENT_SECRET", raising=False)
        monkeypatch.delenv("TEAMS_TENANT_ID", raising=False)
        cfg = _make_config(client_id="id", client_secret="secret", tenant_id="tenant")
        assert validate_config(cfg) is True


# ---------------------------------------------------------------------------
# Tests: Adapter Init
# ---------------------------------------------------------------------------

class TestTeamsAdapterInit:
    def test_reads_config_from_extra(self):
        config = _make_config(
            client_id="cfg-id",
            client_secret="cfg-secret",
            tenant_id="cfg-tenant",
        )
        adapter = TeamsAdapter(config)
        assert adapter._client_id == "cfg-id"
        assert adapter._client_secret == "cfg-secret"
        assert adapter._tenant_id == "cfg-tenant"


    def test_custom_port_from_env(self, monkeypatch):
        monkeypatch.setenv("TEAMS_PORT", "5000")
        adapter = TeamsAdapter(_make_config(client_id="id", client_secret="secret", tenant_id="tenant"))
        assert adapter._port == 5000

    def test_invalid_port_from_extra_falls_back_to_default(self):
        adapter = TeamsAdapter(
            _make_config(client_id="id", client_secret="secret", tenant_id="tenant", port="abc")
        )
        assert adapter._port == 3978


# ---------------------------------------------------------------------------
# Tests: Plugin registration
# ---------------------------------------------------------------------------

class TestTeamsPluginRegistration:



    def test_register_splits_passive_probe_from_active_installer(self):
        # check_fn is the PASSIVE probe (status displays call it freely);
        # the ACTIVE lazy-installer rides on ensure_deps_fn, which
        # create_adapter() invokes when the passive probe fails (#79812).
        ctx = MagicMock()
        register(ctx)
        kwargs = ctx.register_platform.call_args[1]
        assert kwargs["check_fn"] is check_requirements
        assert kwargs["ensure_deps_fn"] is check_teams_requirements

    def test_register_auth_env_vars(self):
        ctx = MagicMock()
        register(ctx)
        kwargs = ctx.register_platform.call_args[1]
        assert kwargs["allowed_users_env"] == "TEAMS_ALLOWED_USERS"
        assert kwargs["allow_all_env"] == "TEAMS_ALLOW_ALL_USERS"


# ---------------------------------------------------------------------------
# Tests: Interactive setup (import fix regression — #18325 / #19173)
# ---------------------------------------------------------------------------

class TestTeamsInteractiveSetup:
    def test_interactive_setup_persists_credentials(self, tmp_path, monkeypatch):
        """Regression for #19173: interactive_setup must import prompt helpers
        from hermes_cli.cli_output (not hermes_cli.config) and persist
        credentials to .env without crashing.
        """
        hermes_home = tmp_path / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        import hermes_cli.cli_output as cli_output_mod

        answers = iter(["client-id", "client-secret", "tenant-id", "aad-1, aad-2"])
        monkeypatch.setattr(cli_output_mod, "prompt", lambda *_a, **_kw: next(answers))
        monkeypatch.setattr(cli_output_mod, "prompt_yes_no", lambda *_a, **_kw: True)
        monkeypatch.setattr(cli_output_mod, "print_info", lambda *_a, **_kw: None)
        monkeypatch.setattr(cli_output_mod, "print_success", lambda *_a, **_kw: None)
        monkeypatch.setattr(cli_output_mod, "print_warning", lambda *_a, **_kw: None)

        _teams_mod.interactive_setup()

        env_text = (hermes_home / ".env").read_text(encoding="utf-8")
        assert "TEAMS_CLIENT_ID=client-id" in env_text
        assert "TEAMS_TENANT_ID=tenant-id" in env_text

class TestTeamsConnect:
    @pytest.mark.anyio
    async def test_connect_fails_without_sdk(self, monkeypatch):
        monkeypatch.setattr(_teams_mod, "TEAMS_SDK_AVAILABLE", False)
        monkeypatch.setattr(_teams_mod, "App", None)
        monkeypatch.setattr(_teams_mod, "ClientOptions", None)
        # Simulate the SDK being unavailable AND not installable (offline /
        # locked-down env): the lazy-installer can't rebind the globals, so
        # App stays None and connect() must fail without calling it.
        monkeypatch.setattr(
            "pm.extras.ensure_and_bind",
            lambda *_a, **_k: False,
        )
        adapter = TeamsAdapter(_make_config(
            client_id="id", client_secret="secret", tenant_id="tenant",
        ))
        result = await adapter.connect()
        assert result is False

    @pytest.mark.anyio
    async def test_connect_fails_when_namespace_exists_but_app_unbound(self, monkeypatch):
        """find_spec('microsoft_teams') can be true from sibling packages
        without microsoft-teams-apps. connect() must not call App() while
        it is still None — that was ``'NoneType' object is not callable``.
        """
        monkeypatch.setattr(_teams_mod, "TEAMS_SDK_AVAILABLE", True)
        monkeypatch.setattr(_teams_mod, "App", None)
        monkeypatch.setattr(_teams_mod, "ClientOptions", None)
        monkeypatch.setattr(_teams_mod, "AIOHTTP_AVAILABLE", True)
        monkeypatch.setattr(
            "pm.extras.ensure_and_bind",
            lambda *_a, **_k: False,
        )
        adapter = TeamsAdapter(_make_config(
            client_id="id", client_secret="secret", tenant_id="tenant",
        ))
        result = await adapter.connect()
        assert result is False
        assert adapter._app is None


# ---------------------------------------------------------------------------
# Tests: Send
# ---------------------------------------------------------------------------



def _make_summary_payload():
    # The writer reads the payload by attribute; the teams-pipeline plugin owns the real model.
    return SimpleNamespace(
        meeting_ref=SimpleNamespace(meeting_id="meeting-123"),
        title="Weekly Sync",
        summary="Discussed launch readiness.",
        key_decisions=["Proceed with staged rollout."],
        action_items=["Send launch checklist."],
        risks=["QA sign-off still pending."],
    )


class TestTeamsSummaryWriter:

    @pytest.mark.anyio
    async def test_graph_delivery_without_a_graph_client_names_the_plugin(self):
        """With no teams-pipeline plugin (no client, no factory) Graph mode fails with the fix, not an ImportError."""
        writer = TeamsSummaryWriter()
        with pytest.raises(ValueError, match="teams-pipeline"):
            await writer.write_summary(_make_summary_payload(),
                                       {"delivery_mode": "graph", "team_id": "t", "channel_id": "c"})

    @pytest.mark.anyio
    async def test_graph_client_factory_gets_the_resolved_access_token(self):
        tokens = []
        client = SimpleNamespace(post_json=AsyncMock(return_value={"id": "m1"}))
        writer = TeamsSummaryWriter(graph_client_factory=lambda token: tokens.append(token) or client)
        result = await writer.write_summary(_make_summary_payload(),
                                            {"delivery_mode": "graph", "chat_id": "chat-1", "access_token": "tok"})
        assert tokens == ["tok"] and result["message_id"] == "m1"

    @pytest.mark.anyio
    async def test_graph_delivery_posts_to_channel(self):
        graph_client = SimpleNamespace(
            post_json=AsyncMock(return_value={"id": "msg-123", "webUrl": "https://teams.example/messages/123"})
        )
        writer = TeamsSummaryWriter(graph_client=graph_client)
        payload = _make_summary_payload()

        result = await writer.write_summary(
            payload,
            {
                "delivery_mode": "graph",
                "team_id": "team-1",
                "channel_id": "channel-1",
            },
        )

        assert result["target_type"] == "channel"
        assert result["message_id"] == "msg-123"
        graph_client.post_json.assert_awaited_once()
        path = graph_client.post_json.await_args.args[0]
        body = graph_client.post_json.await_args.kwargs["json_body"]
        assert path == "/teams/team-1/channels/channel-1/messages"
        assert body["body"]["contentType"] == "html"
        assert "Weekly Sync" in body["body"]["content"]


# ---------------------------------------------------------------------------
# Tests: Message Handling
# ---------------------------------------------------------------------------

class TestTeamsMessageHandling:
    def _make_activity(
        self,
        *,
        text="Hello",
        from_id="user-123",
        from_aad_id="aad-456",
        from_name="Test User",
        conversation_id="19:abc@thread.v2",
        conversation_type="personal",
        tenant_id="tenant-789",
        activity_id="activity-001",
        attachments=None,
    ):
        activity = MagicMock()
        activity.text = text
        activity.id = activity_id
        activity.from_ = MagicMock()
        activity.from_.id = from_id
        activity.from_.aad_object_id = from_aad_id
        activity.from_.name = from_name
        activity.conversation = MagicMock()
        activity.conversation.id = conversation_id
        activity.conversation.conversation_type = conversation_type
        activity.conversation.name = "Test Chat"
        activity.conversation.tenant_id = tenant_id
        activity.attachments = attachments or []
        return activity

    def _make_ctx(self, activity):
        ctx = MagicMock()
        ctx.activity = activity
        return ctx

    @pytest.mark.anyio
    async def test_personal_message_creates_dm_event(self):
        adapter = TeamsAdapter(_make_config(
            client_id="bot-id", client_secret="secret", tenant_id="tenant",
        ))
        adapter._app = MagicMock()
        adapter._app.id = "bot-id"
        adapter.handle_message = AsyncMock()

        activity = self._make_activity(conversation_type="personal")
        await adapter._on_message(self._make_ctx(activity))

        adapter.handle_message.assert_awaited_once()
        event = adapter.handle_message.call_args[0][0]
        assert event.source.chat_type == "dm"

    @pytest.mark.anyio
    async def test_group_message_creates_group_event(self):
        adapter = TeamsAdapter(_make_config(
            client_id="bot-id", client_secret="secret", tenant_id="tenant",
        ))
        adapter._app = MagicMock()
        adapter._app.id = "bot-id"
        adapter.handle_message = AsyncMock()

        activity = self._make_activity(conversation_type="groupChat")
        await adapter._on_message(self._make_ctx(activity))

        event = adapter.handle_message.call_args[0][0]
        assert event.source.chat_type == "group"

    @pytest.mark.anyio
    async def test_aad_user_route_survives_conversation_changes(self, monkeypatch):
        from gateway.profile_routing import parse_profile_routes
        from gateway.run import GatewayRunner

        routes = parse_profile_routes([
            {"name": "owner", "platform": "teams", "user_id": "aad-456", "profile": "owner"},
            {"name": "other", "platform": "teams", "user_id": "aad-789", "profile": "other"},
        ])
        runner = GatewayRunner.__new__(GatewayRunner)
        runner.config = SimpleNamespace(multiplex_profiles=True, profile_routes=routes)
        monkeypatch.setattr(
            "gateway.run._multiplex_profile_homes",
            lambda _config: [("owner", None), ("other", None)],
        )

        adapter = TeamsAdapter(_make_config(
            client_id="bot-id", client_secret="secret", tenant_id="tenant",
        ))
        adapter.gateway_runner = runner
        adapter._app = MagicMock()
        adapter._app.id = "bot-id"
        adapter.handle_message = AsyncMock()

        for activity_id, conversation_id, conversation_type, user_id in (
            ("activity-group", "19:shared@thread.v2", "groupChat", "aad-456"),
            ("activity-channel", "19:channel@thread.v2", "channel", "aad-456"),
            ("activity-dm", "19:dm@thread.v2", "personal", "aad-456"),
            ("activity-other", "19:shared@thread.v2", "groupChat", "aad-789"),
        ):
            await adapter._on_message(self._make_ctx(self._make_activity(
                activity_id=activity_id,
                conversation_id=conversation_id,
                conversation_type=conversation_type,
                from_aad_id=user_id,
            )))

        sources = [call.args[0].source for call in adapter.handle_message.await_args_list]
        assert [source.profile for source in sources] == ["owner", "owner", "owner", "other"]
        assert [source.chat_type for source in sources] == ["group", "channel", "dm", "group"]
        assert [runner._session_key_for_source(source).split(":", 2)[1] for source in sources] == [
            "owner", "owner", "owner", "other",
        ]


class TestTeamsAttachmentClassification:
    """Document attachments must set MessageType.DOCUMENT so run.py's
    document-context injection surfaces the cached file to the agent
    (same bug class as Signal/Email/SimpleX, PR #44695)."""

    def _make_adapter(self):
        adapter = TeamsAdapter(_make_config(
            client_id="bot-id", client_secret="secret", tenant_id="tenant",
        ))
        adapter._app = MagicMock()
        adapter._app.id = "bot-id"
        adapter.handle_message = AsyncMock()
        adapter.set_authorization_check(lambda *args, **kwargs: True)  # the runner wires one at startup
        return adapter

    def _make_activity(self, attachments, text="see attached"):
        activity = MagicMock()
        activity.text = text
        activity.id = "activity-att-001"
        activity.from_ = MagicMock()
        activity.from_.id = "user-123"
        activity.from_.aad_object_id = "aad-456"
        activity.from_.name = "Test User"
        activity.conversation = MagicMock()
        activity.conversation.id = "19:abc@thread.v2"
        activity.conversation.conversation_type = "personal"
        activity.conversation.name = "Test Chat"
        activity.conversation.tenant_id = "tenant-789"
        activity.attachments = attachments
        return activity

    def _make_ctx(self, activity):
        ctx = MagicMock()
        ctx.activity = activity
        return ctx

    @pytest.mark.anyio
    @pytest.mark.parametrize("verdict", [False, None])
    async def test_attachment_from_unauthorized_sender_is_not_downloaded(self, verdict):
        adapter = self._make_adapter()
        adapter.set_authorization_check(None if verdict is None else (lambda *args, **kwargs: verdict))
        adapter._fetch_attachment_bytes = AsyncMock(return_value=b"%PDF-1.4")

        await adapter._on_message(self._make_ctx(self._make_activity([self._file_download_attachment()])))

        adapter._fetch_attachment_bytes.assert_not_awaited()
        event = adapter.handle_message.await_args.args[0]  # still dispatched so the runner can deny/pair
        assert event.media_urls == []

    def _file_download_attachment(self, name="report.pdf", file_type="pdf"):
        att = MagicMock()
        att.content_type = "application/vnd.microsoft.teams.file.download.info"
        att.content_url = None
        att.name = name
        att.content = {
            "downloadUrl": "https://contoso.sharepoint.com/download/x",
            "fileType": file_type,
        }
        return att

    def _image_attachment(self):
        att = MagicMock()
        att.content_type = "image/png"
        att.content_url = "https://smba.example.com/img.png"
        att.name = "img.png"
        return att

    def _html_body_attachment(self):
        # Teams mirrors the message body as a text/html attachment
        att = MagicMock()
        att.content_type = "text/html"
        att.content_url = None
        att.name = ""
        return att

    @pytest.mark.anyio
    async def test_file_download_info_sets_document_type(self):
        from gateway.platforms.event import MessageType

        adapter = self._make_adapter()
        adapter._fetch_attachment_bytes = AsyncMock(return_value=b"%PDF-1.4 fake")

        activity = self._make_activity([self._file_download_attachment()])
        await adapter._on_message(self._make_ctx(activity))

        event = adapter.handle_message.call_args[0][0]
        assert event.message_type == MessageType.DOCUMENT, (
            f"Expected DOCUMENT, got {event.message_type}. "
            "Documents must be classified as DOCUMENT so run.py injects file context."
        )
        assert len(event.media_urls) == 1
        assert event.media_types == ["application/pdf"]

    @pytest.mark.anyio
    async def test_mixed_image_and_document_prefers_document(self):
        from gateway.platforms.event import MessageType

        adapter = self._make_adapter()
        adapter._fetch_attachment_bytes = AsyncMock(return_value=b"%PDF-1.4 fake")

        async def fake_cache_image(url, *a, **kw):
            return "/tmp/img.png"

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(_teams_mod, "cache_image_from_url", fake_cache_image)
            activity = self._make_activity([
                self._image_attachment(),
                self._file_download_attachment(),
            ])
            await adapter._on_message(self._make_ctx(activity))

        event = adapter.handle_message.call_args[0][0]
        assert event.message_type == MessageType.DOCUMENT
        assert len(event.media_urls) == 2


# ── Bot Framework connector attachments (pasted images) ──────────────────


class TestTeamsBotFrameworkAttachments:
    """Pasted/inline images arrive on smba.trafficmanager.net hosts and need
    the bot's own bearer token (unlike SharePoint downloadUrls). These tests
    pin the auth routing, the token cache, the attacker-host block, and the
    failure fallbacks of that path."""

    def _make_adapter(self):
        adapter = TeamsAdapter(_make_config(
            client_id="bot-id", client_secret="secret", tenant_id="tenant",
        ))
        adapter._app = MagicMock()
        adapter._app.id = "bot-id"
        adapter.handle_message = AsyncMock()
        adapter.set_authorization_check(lambda *args, **kwargs: True)  # the runner wires one at startup
        return adapter

    def _make_activity(self, attachments):
        activity = MagicMock()
        activity.text = "see attached"
        activity.id = "activity-att-001"
        activity.from_ = MagicMock()
        activity.from_.id = "user-123"
        activity.from_.aad_object_id = "aad-456"
        activity.from_.name = "Test User"
        activity.conversation = MagicMock()
        activity.conversation.id = "19:abc@thread.v2"
        activity.conversation.conversation_type = "personal"
        activity.conversation.name = "Test Chat"
        activity.conversation.tenant_id = "tenant-789"
        activity.attachments = attachments
        return activity

    def _make_ctx(self, activity):
        ctx = MagicMock()
        ctx.activity = activity
        return ctx

    def _bf_image_attachment(self, url=None):
        att = MagicMock()
        att.content_type = "image/png"
        att.content_url = url or "https://smba.trafficmanager.net/emea/b1/v3/attachments/0-abc/views/original"
        att.name = "pasted.png"
        return att

    @pytest.mark.anyio
    async def test_bf_url_predicate_exact_match_allowlist(self):
        """Only exact allowlisted hosts on https default port may receive the
        bot's bearer token — lookalikes, other schemes, and non-443 ports must
        NOT (any Azure customer can register <name>.trafficmanager.net)."""
        f = _teams_mod._is_botframework_attachment_url
        assert f("https://smba.trafficmanager.net/emea/v3/attachments/x")
        assert f("https://smba.infra.gov.teams.microsoft.us/amer/v3/attachments/x")
        assert f("https://smba.trafficmanager.net:443/emea/v3/attachments/x")
        # Attacker lookalikes / non-allowlisted / wrong scheme / wrong port
        assert not f("https://evil-trafficmanager.net/steal")
        assert not f("https://emea.smba.trafficmanager.net/v3/attachments/x")
        assert not f("https://notbotframework.com/steal")
        assert not f("https://trafficmanager.net.evil.com/steal")
        assert not f("http://smba.trafficmanager.net/v3/attachments/x")
        assert not f("https://smba.trafficmanager.net:444/v3/attachments/x")
        assert not f("")
        assert not f("https://sharepoint.com/x")

    @pytest.mark.anyio
    async def test_bf_image_routes_through_authenticated_fetch(self):
        adapter = self._make_adapter()
        adapter._fetch_attachment_bytes = AsyncMock(return_value=b"\x89PNG fake")
        adapter._get_botframework_token = AsyncMock(return_value="tok")

        async def fake_cache_media_bytes(data, **kwargs):
            return SimpleNamespace(
                path="/tmp/img.png", media_type="image/png", kind="image"
            )

        with patch.object(_teams_mod, "cache_media_bytes_async", fake_cache_media_bytes):
            activity = self._make_activity([self._bf_image_attachment()])
            await adapter._on_message(self._make_ctx(activity))

        event = adapter.handle_message.call_args[0][0]
        assert len(event.media_urls) == 1
        assert event.media_types == ["image/png"]
        # URL was fetched with auth (via _fetch_attachment_bytes, which the
        # token routing test below exercises end-to-end)
        adapter._fetch_attachment_bytes.assert_awaited_once_with(
            "https://smba.trafficmanager.net/emea/b1/v3/attachments/0-abc/views/original"
        )

    @pytest.mark.anyio
    async def test_non_bf_image_uses_generic_cache_helper(self):
        adapter = self._make_adapter()
        adapter._fetch_attachment_bytes = AsyncMock(side_effect=AssertionError("must not be called"))

        async def fake_cache_image(url, *a, **kw):
            return "/tmp/img.jpg"

        with patch.object(_teams_mod, "cache_image_from_url", fake_cache_image):
            activity = self._make_activity(
                [self._bf_image_attachment(url="https://contoso.sharepoint.com/img.png")]
            )
            await adapter._on_message(self._make_ctx(activity))

        event = adapter.handle_message.call_args[0][0]
        assert len(event.media_urls) == 1
        assert event.media_urls[0] == "/tmp/img.jpg"

    @pytest.mark.anyio
    async def test_fetch_attachment_bytes_sends_bearer_for_bf_host(self):
        """End-to-end over _fetch_attachment_bytes: BF host → token acquired
        and Authorization attached; non-BF host → no token call."""
        adapter = self._make_adapter()
        adapter._get_botframework_token = AsyncMock(return_value="the-token")

        captured = {}

        class _FakeStreamResponse:
            def __init__(self):
                self.headers = {}

            def raise_for_status(self):
                pass

            async def aiter_bytes(self):
                yield b"\x89PNG fake"

        class _FakeStreamCtx:
            def __init__(self, response):
                self._response = response

            async def __aenter__(self):
                return self._response

            async def __aexit__(self, *a):
                return None

        class _FakeClient:
            def __init__(self, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return None

            def stream(self, method, url, headers=None):
                captured["headers"] = headers or {}
                return _FakeStreamCtx(_FakeStreamResponse())

        with patch("utils.url_safety.create_ssrf_safe_async_client", lambda **kw: _FakeClient()), \
             patch("utils.url_safety.is_safe_url", lambda url: True):
            # BF host: bearer attached
            data = await adapter._fetch_attachment_bytes("https://smba.trafficmanager.net/emea/v3/attachments/x")
        assert captured["headers"].get("Authorization") == "Bearer the-token"
        assert data == b"\x89PNG fake"

        adapter._get_botframework_token = AsyncMock(return_value="the-token")
        with patch("utils.url_safety.create_ssrf_safe_async_client", lambda **kw: _FakeClient()), \
             patch("utils.url_safety.is_safe_url", lambda url: True):
            # Attacker lookalike host: NO bearer (exact-match allowlist)
            await adapter._fetch_attachment_bytes("https://evil-trafficmanager.net/steal")
        assert "Authorization" not in captured["headers"], (
            "bearer token must not be sent to attacker lookalike hosts"
        )
        adapter._get_botframework_token.assert_not_awaited()

    @pytest.mark.anyio
    async def test_token_refresh_is_serialized_under_lock(self):
        """Two concurrent token fetches on a cold cache share ONE POST —
        the lock prevents a token-endpoint stampede."""
        import asyncio as _asyncio

        adapter = self._make_adapter()
        posts = []
        release = _asyncio.Event()

        class _TokenResp:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"access_token": "tok-1", "expires_in": 3600}

        class _SlowTokenClient:
            def __init__(self, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return None

            async def post(self, url, data=None):
                posts.append((url, dict(data or {})))
                await release.wait()  # hold both callers at the STS door
                return _TokenResp()

        async def release_later():
            await _asyncio.sleep(0.05)
            release.set()

        with patch("httpx.AsyncClient", _SlowTokenClient):
            t1 = _asyncio.create_task(adapter._get_botframework_token())
            t2 = _asyncio.create_task(adapter._get_botframework_token())
            await release_later()
            tok1, tok2 = await t1, await t2
        assert tok1 == "tok-1" and tok2 == "tok-1"
        assert len(posts) == 1, f"concurrent cold-cache fetches must share one POST, got {len(posts)}"

    @pytest.mark.anyio
    async def test_token_acquisition_and_cache_reuse(self):
        adapter = self._make_adapter()

        posts = []

        class _TokenResp:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {"access_token": "tok-1", "expires_in": 3600}

        class _TokenClient:
            def __init__(self, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return None

            async def post(self, url, data=None):
                posts.append((url, dict(data or {})))
                return _TokenResp()

        with patch("httpx.AsyncClient", _TokenClient):
            tok1 = await adapter._get_botframework_token()
            tok2 = await adapter._get_botframework_token()
        assert tok1 == "tok-1" and tok2 == "tok-1"
        assert len(posts) == 1, "second call must hit the cache"
        assert posts[0][0] == "https://login.microsoftonline.com/tenant/oauth2/v2.0/token"
        assert posts[0][1]["scope"] == "https://api.botframework.com/.default"
        assert posts[0][1]["client_id"] == "bot-id"
        assert posts[0][1]["client_secret"] == "secret"

    @pytest.mark.anyio
    async def test_token_acquisition_failure_degrades_to_unauthenticated_fetch(self):
        """Token failure must not break the fetch: warning + fetch without
        Authorization (same net behavior as the pre-fix path)."""
        import httpx as _httpx

        adapter = self._make_adapter()
        adapter._get_botframework_token = AsyncMock(side_effect=ValueError("no creds"))

        captured = {}

        class _FakeStreamResponse:
            def __init__(self):
                self.headers = {}

            def raise_for_status(self):
                raise _httpx.HTTPStatusError(
                    "401", request=MagicMock(), response=MagicMock(status_code=401)
                )

            async def aiter_bytes(self):
                yield b""

        class _FakeStreamCtx:
            def __init__(self, response):
                self._response = response

            async def __aenter__(self):
                return self._response

            async def __aexit__(self, *a):
                return None

        class _FakeClient:
            def __init__(self, **kw):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *a):
                return None

            def stream(self, method, url, headers=None):
                captured["headers"] = headers or {}
                return _FakeStreamCtx(_FakeStreamResponse())

        with patch("utils.url_safety.create_ssrf_safe_async_client", lambda **kw: _FakeClient()), \
             patch("utils.url_safety.is_safe_url", lambda url: True):
            with pytest.raises(_httpx.HTTPStatusError):
                await adapter._fetch_attachment_bytes("https://smba.trafficmanager.net/v3/attachments/x")
        assert "Authorization" not in captured["headers"]

    @pytest.mark.anyio
    async def test_bf_image_invalid_bytes_logs_warning(self):
        """Non-image bytes from the BF endpoint must not be silently dropped
        — the else branch warns (regression guard for the silent-drop)."""
        adapter = self._make_adapter()
        adapter._fetch_attachment_bytes = AsyncMock(return_value=b"<html>error page</html>")

        async def _no_media(*a, **kw):
            return None

        with patch.object(_teams_mod, "cache_media_bytes_async", _no_media):
            with patch.object(_teams_mod.logger, "warning") as warn:
                activity = self._make_activity([self._bf_image_attachment()])
                await adapter._on_message(self._make_ctx(activity))

        event = adapter.handle_message.call_args[0][0]
        assert event.media_urls == []
        assert warn.called, "silent drop of invalid BF image bytes must log a warning"


# ── _standalone_send (out-of-process cron delivery) ──────────────────────


class _FakeAiohttpResponse:
    def __init__(self, status: int, payload, text_body: str = ""):
        self.status = status
        self._payload = payload
        self._text = text_body or (str(payload) if payload is not None else "")

    async def json(self):
        return self._payload

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None


class _FakeAiohttpSession:
    """Scripted aiohttp.ClientSession with a queue of responses so tests
    can assert calls in order."""

    def __init__(self, scripts):
        self._scripts = list(scripts)
        self.calls: list[tuple[str, dict]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return None

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if not self._scripts:
            raise AssertionError(f"No scripted response for POST {url}")
        return self._scripts.pop(0)


def _install_fake_aiohttp(monkeypatch, session):
    """Replace ``aiohttp`` in ``sys.modules`` so ``import aiohttp as _aiohttp``
    inside ``_standalone_send`` picks up our fake."""
    fake_aiohttp = types.SimpleNamespace(
        ClientSession=lambda timeout=None, **kwargs: session,
        ClientTimeout=lambda total=None: None,
    )
    monkeypatch.setitem(sys.modules, "aiohttp", fake_aiohttp)


class TestTeamsStandaloneSend:

    @pytest.mark.asyncio
    async def test_standalone_send_acquires_token_and_posts_activity(self, monkeypatch):
        monkeypatch.setenv("TEAMS_CLIENT_ID", "client-id")
        monkeypatch.setenv("TEAMS_CLIENT_SECRET", "secret")
        monkeypatch.setenv("TEAMS_TENANT_ID", "tenant")
        monkeypatch.delenv("TEAMS_SERVICE_URL", raising=False)

        token_resp = _FakeAiohttpResponse(200, {"access_token": "the-token"})
        activity_resp = _FakeAiohttpResponse(200, {"id": "msg-99"})
        session = _FakeAiohttpSession([token_resp, activity_resp])
        _install_fake_aiohttp(monkeypatch, session)

        result = await _teams_mod._standalone_send(
            PlatformConfig(enabled=True, extra={}),
            "19:abc@thread.skype",
            "hello cron",
        )

        assert result == {"success": True, "message_id": "msg-99"}
        assert len(session.calls) == 2

        token_url, token_kwargs = session.calls[0]
        assert "login.microsoftonline.com/tenant/oauth2/v2.0/token" in token_url
        assert token_kwargs["data"]["client_id"] == "client-id"
        assert token_kwargs["data"]["client_secret"] == "secret"
        assert token_kwargs["data"]["scope"] == "https://api.botframework.com/.default"

        activity_url, activity_kwargs = session.calls[1]
        # Default service URL when TEAMS_SERVICE_URL is unset
        assert "smba.trafficmanager.net" in activity_url
        assert "/v3/conversations/19:abc@thread.skype/activities" in activity_url
        assert activity_kwargs["headers"]["Authorization"] == "Bearer the-token"
        assert activity_kwargs["json"]["text"] == "hello cron"
        assert activity_kwargs["json"]["type"] == "message"


    @pytest.mark.asyncio
    async def test_standalone_send_propagates_token_failure(self, monkeypatch):
        monkeypatch.setenv("TEAMS_CLIENT_ID", "client-id")
        monkeypatch.setenv("TEAMS_CLIENT_SECRET", "secret")
        monkeypatch.setenv("TEAMS_TENANT_ID", "tenant")

        token_resp = _FakeAiohttpResponse(
            401,
            {"error": "unauthorized_client"},
            text_body='{"error":"unauthorized_client"}',
        )
        session = _FakeAiohttpSession([token_resp])
        _install_fake_aiohttp(monkeypatch, session)

        result = await _teams_mod._standalone_send(
            PlatformConfig(enabled=True, extra={}),
            "19:abc@thread.skype",
            "hi",
        )

        assert "error" in result
        assert "401" in result["error"]
        assert "token" in result["error"].lower()






# ---------------------------------------------------------------------------
# Tests: require_mention gating (RSC-delivered history)
# ---------------------------------------------------------------------------

class TestTeamsRequireMention:
    """With resource-specific consent Teams delivers every channel/groupChat message, not just
    mentions. ``require_mention`` must drop unaddressed non-personal posts BEFORE the attachment
    loop, keep @mentions (wire id ``28:<app id>``) / replies to the bot / personal chats, and be
    read env-over-YAML like every other adapter."""

    APP_ID = "bot-id"

    def _make_adapter(self, monkeypatch=None, **extra):
        adapter = TeamsAdapter(_make_config(
            client_id=self.APP_ID, client_secret="secret", tenant_id="tenant", **extra))
        adapter._app = MagicMock()
        adapter._app.id = self.APP_ID
        adapter.handle_message = AsyncMock()
        adapter.set_authorization_check(lambda *args, **kwargs: True)
        adapter._fetch_attachment_bytes = AsyncMock(return_value=b"\x89PNG" + b"\0" * 32)
        return adapter

    def _activity(self, conversation_type, *, text="hello", mentioned_id=None, reply_to_id=None):
        activity = MagicMock()
        activity.text = text
        activity.id = f"act-{conversation_type}-{mentioned_id}-{reply_to_id}"
        activity.from_ = MagicMock(aad_object_id="aad-456", name="Test User")
        activity.from_.id = "29:user-123"
        activity.recipient = MagicMock()
        activity.recipient.id = f"28:{self.APP_ID}"
        activity.conversation = MagicMock(conversation_type=conversation_type, tenant_id="t")
        activity.conversation.id = "19:conv@thread.v2"
        activity.conversation.name = "Conv"
        att = MagicMock(content_type="image/png")
        att.name = "a.png"
        att.content_url = "https://smba.trafficmanager.net/emea/v3/attachments/1/views/original"
        activity.attachments = [att]
        activity.reply_to_id = reply_to_id
        activity.entities = []
        if mentioned_id:
            entity = MagicMock(type="mention")
            entity.mentioned = MagicMock()
            entity.mentioned.id = mentioned_id
            activity.entities = [entity]
        return activity

    @pytest.mark.anyio
    @pytest.mark.parametrize("conversation_type, kwargs, dispatched", [
        ("channel", {}, False),
        ("groupChat", {}, False),
        ("channel", {"text": "<at>Alice</at> hi", "mentioned_id": "29:alice"}, False),  # someone else
        ("channel", {"text": "<at>Hermes</at> hi", "mentioned_id": "28:bot-id"}, True),  # wire form of the bot id
        ("groupChat", {"text": "<at>Hermes</at> hi", "mentioned_id": "bot-id"}, True),
        ("channel", {"reply_to_id": "bot-msg-1"}, True),
        ("personal", {}, True),
    ])
    async def test_gate_drops_unaddressed_non_personal_before_attachment_download(
        self, conversation_type, kwargs, dispatched,
    ):
        adapter = self._make_adapter(require_mention=True)
        adapter._sent_ids.append("bot-msg-1")
        ctx = MagicMock()
        ctx.activity = self._activity(conversation_type, **kwargs)
        await adapter._on_message(ctx)
        assert adapter.handle_message.await_count == (1 if dispatched else 0)
        assert adapter._fetch_attachment_bytes.await_count == (1 if dispatched else 0)

    @pytest.mark.parametrize("yaml_value, env_value, expected", [
        (None, None, False),      # opt-in: absent key leaves every conversation ungated
        (True, None, True),
        ("false", None, False),
        (True, "false", False),   # explicit env beats YAML, like MATRIX_/MATTERMOST_REQUIRE_MENTION
        (False, "true", True),
    ])
    def test_require_mention_read_env_over_yaml(self, monkeypatch, yaml_value, env_value, expected):
        monkeypatch.delenv("TEAMS_REQUIRE_MENTION", raising=False)
        if env_value is not None:
            monkeypatch.setenv("TEAMS_REQUIRE_MENTION", env_value)
        extra = {} if yaml_value is None else {"require_mention": yaml_value}
        adapter = self._make_adapter(**extra)
        assert adapter._require_mention is expected
        assert adapter._extra.get("require_mention") == yaml_value  # extras stay readable on the instance


@pytest.mark.anyio
async def test_expired_approval_click_keeps_the_request():
    """A click after the approval ended replaces the card; the replacement still shows command and reason."""
    adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant"))
    adapter._card_action_denied = lambda _from: None
    adapter._invoke_card = lambda body: body
    ctx = MagicMock()
    ctx.activity.value.action.data = {"hermes_action": "approve_once", "session_key": "s1",
                                      "cmd": "rm -rf ./build", "desc": "dangerous deletion"}
    with patch("approval.gate.has_blocking_approval", return_value=False):
        body = await adapter._on_card_action(ctx)
    texts = " ".join(str(block.text) for block in body)
    assert "rm -rf ./build" in texts and "dangerous deletion" in texts


@pytest.mark.anyio
async def test_resolved_card_shows_the_prompts_full_command_preview():
    """The button data carries the same command preview as the prompt card, so a command longer than a
    short stub is not cut short on the resolved card."""
    adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant"))
    adapter._app, adapter._card_action_denied, adapter._invoke_card = object(), (lambda _from: None), (lambda body: body)
    adapter._send_card = AsyncMock()
    command = "echo " + "x" * 600 + " END"
    buttons = []
    with patch.object(sys.modules[TeamsAdapter.__module__], "ExecuteAction", lambda **kw: buttons.append(kw)):
        await adapter.send_exec_approval(chat_id="c1", command=command, session_key="s1", description="flagged")
    ctx = MagicMock()
    ctx.activity.value.action.data = buttons[0]["data"]
    with patch("approval.gate.has_blocking_approval", return_value=True), \
            patch("approval.gate.resolve_gateway_approval", return_value=1):
        body = await adapter._on_card_action(ctx)
    assert command in " ".join(str(block.text) for block in body)


@pytest.mark.anyio
async def test_long_non_ascii_command_keeps_button_data_small():
    """Button data carries an id, not a copy of the preview per button, so a long CJK command
    cannot push the card past Teams' ~28 KB limit."""
    adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant"))
    adapter._app, adapter._send_card = object(), AsyncMock()
    adapter.send = AsyncMock(return_value=MagicMock(success=True))  # the full command, sent before the card
    command = "cat > notes.md <<'EOF'\n" + "这是一个很长的中文文档内容。" * 200 + "\nEOF"
    buttons = []
    with patch.object(sys.modules[TeamsAdapter.__module__], "ExecuteAction", lambda **kw: buttons.append(kw)):
        await adapter.send_exec_approval(chat_id="c1", command=command, session_key="s1", description="flagged")
    assert len(buttons) == 4
    assert sum(len(json.dumps(b["data"], ensure_ascii=False).encode()) for b in buttons) < 1024


@pytest.mark.anyio
async def test_shortened_card_preview_says_where_the_full_command_is():
    """Teams rebuilds its card from ``prompt.command``; a cut preview must still carry the shared notice."""
    adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant"))
    adapter._app, adapter._send_card = object(), AsyncMock()
    adapter.send = AsyncMock(return_value=MagicMock(success=True, raw_response=None))  # the full command
    texts = []
    module = sys.modules[TeamsAdapter.__module__]
    with patch.object(module, "ExecuteAction", lambda **kw: kw), \
            patch.object(module, "TextBlock", lambda text="", **kw: texts.append(text)):
        await adapter.send_exec_approval(chat_id="c1", command="echo " + "C" * 5000, session_key="s1")
    card_text = " ".join(texts)
    assert "Preview shortened" in card_text and "5005" in card_text


# ---------------------------------------------------------------------------
# Tests: file-consent delivery + ConversationReference sends
# ---------------------------------------------------------------------------

_CONSENT_CARD_TYPE = "application/vnd.microsoft.teams.card.file.consent"
_INFO_CARD_TYPE = "application/vnd.microsoft.teams.card.file.info"


class _NoSenderAppStub:
    """Minimal App with the SDK 2.1.1 surface: ``activity_sender`` was removed, ``send`` takes the
    conversation's own service_url."""

    def __init__(self):
        self.id = "bot-id"
        self.sends = []

    async def send(self, conversation_id, activity, *, service_url=None):
        self.sends.append((conversation_id, activity, service_url))
        return SimpleNamespace(id="sent-activity-id")


class TestTeamsConvRefSends:
    """SDK 2.1.1 removed ``App.activity_sender`` (its own ``send_or_update_activity`` docstring:
    "the same routing rules as the removed ActivitySender"), so every proactive send through a
    cached ConversationReference raised ``'App' object has no attribute 'activity_sender'``."""

    def _adapter(self):
        adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant"))
        adapter._app = _NoSenderAppStub()
        return adapter

    @pytest.mark.anyio
    async def test_cached_reference_routes_through_app_send_with_its_service_url(self):
        adapter = self._adapter()
        adapter._conv_refs["19:abc@thread.v2"] = SimpleNamespace(service_url="https://smba.trafficmanager.net/teams/")
        await adapter._send_via_conv_ref("19:abc@thread.v2", "activity", "fallback")
        # App.send carries the conversation's own service_url (regional tenants) instead of raising.
        assert adapter._app.sends == [("19:abc@thread.v2", "fallback", "https://smba.trafficmanager.net/teams/")]

    @pytest.mark.anyio
    async def test_activity_sender_still_used_when_the_sdk_has_it(self):
        adapter = self._adapter()
        sender = SimpleNamespace(send=AsyncMock(return_value=SimpleNamespace(id="sent-1")))
        adapter._app = SimpleNamespace(activity_sender=sender)
        conv_ref = SimpleNamespace(service_url="https://smba.trafficmanager.net/teams/")
        adapter._conv_refs["19:abc@thread.v2"] = conv_ref
        result = await adapter._send_via_conv_ref("19:abc@thread.v2", "activity", "fallback")
        sender.send.assert_awaited_once_with("activity", conv_ref)
        assert result.id == "sent-1"

    @pytest.mark.anyio
    async def test_unknown_conversation_sends_flat(self):
        adapter = self._adapter()
        await adapter._send_via_conv_ref("19:not-cached@thread.v2", "activity", "fallback")
        assert adapter._app.sends == [("19:not-cached@thread.v2", "fallback", None)]


class TestTeamsFileConsent:
    """Local files deliver through the file-consent flow. The v3 connector answers base64 data-URI
    attachments with ``400 Unknown attachment type``, so a local path must post a FileConsentCard
    whose acceptContext carries only an unguessable registry key; the accept invoke then PUTs the
    bytes to the OneDrive session and posts the file.info card that renders the file in chat."""

    def _adapter(self):
        adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant"))
        adapter._app = _NoSenderAppStub()
        return adapter

    def _invoke(self, *, action, key, chat_id="19:abc@thread.v2",
                upload_url="https://contoso-my.sharepoint.com/_api/v2.0/driveItems/uploadSession"):
        value = SimpleNamespace(action=action, context={"k": key} if key else None)
        value.upload_info = SimpleNamespace(
            upload_url=upload_url, content_url="https://contoso-my.sharepoint.com/personal/!file.pdf",
            name="report.pdf", unique_id="item-unique-id", file_type="pdf") if action == "accept" else None
        activity = SimpleNamespace(
            value=value,
            from_=SimpleNamespace(aad_object_id="aad-456", id="user-123"),
            conversation=SimpleNamespace(id=chat_id),
        )
        return SimpleNamespace(activity=activity)

    @staticmethod
    def _mt_api():
        return sys.modules["microsoft_teams.api"]

    @staticmethod
    def _teams_module():
        # SDK card classes are bound into the adapter module's globals at import time
        # (like every _SDK_IMPORTS symbol); only Attachment/MessageActivityInput are
        # runtime imports from the mock modules.
        return sys.modules[TeamsAdapter.__module__]

    @pytest.mark.anyio
    async def test_local_file_posts_consent_card_not_data_uri(self, tmp_path, monkeypatch):
        file = tmp_path / "report.pdf"
        file.write_bytes(b"%PDF-1.4 fake body")
        adapter, mt_api, teams_mod = self._adapter(), self._mt_api(), self._teams_module()
        # Per-test instance mocks: the shared module mock binds classes, which cannot record
        # constructor calls.
        attachment, consent_card = MagicMock(), MagicMock()
        monkeypatch.setattr(mt_api, "Attachment", attachment)
        monkeypatch.setattr(teams_mod, "FileConsentCard", consent_card)

        result = await adapter.send_document("19:abc@thread.v2", str(file), caption="the report")

        assert result.success is True
        # One pending upload, registered server-side; the card carries only the unguessable key.
        assert len(adapter._pending_file_uploads) == 1
        (pending,) = adapter._pending_file_uploads.values()
        assert pending["path"] == str(file)
        assert pending["chat_id"] == "19:abc@thread.v2"
        key = next(iter(adapter._pending_file_uploads))
        attachment.assert_called_once_with(
            content_type=_CONSENT_CARD_TYPE, content=consent_card.return_value, name="report.pdf")
        card_kwargs = consent_card.call_args.kwargs
        assert card_kwargs["size_in_bytes"] == file.stat().st_size
        assert card_kwargs["accept_context"] == {"k": key}
        assert card_kwargs["decline_context"] == {"k": key}
        # Sent to the right conversation through App.send (no activity_sender on 2.1.1).
        assert adapter._app.sends[0][0] == "19:abc@thread.v2"

    @pytest.mark.anyio
    async def test_remote_url_stays_a_reference_attachment(self, monkeypatch):
        adapter, mt_api = self._adapter(), self._mt_api()
        attachment = MagicMock()
        monkeypatch.setattr(mt_api, "Attachment", attachment)
        result = await adapter.send_document("19:abc@thread.v2", "https://example.com/report.pdf")
        assert result.success is True
        assert adapter._pending_file_uploads == {}
        attachment.assert_called_once_with(
            content_type="application/pdf", content_url="https://example.com/report.pdf")

    @pytest.mark.anyio
    async def test_missing_file_reports_failure_without_a_card(self):
        adapter = self._adapter()
        result = await adapter.send_document("19:abc@thread.v2", "/nonexistent/report.pdf")
        assert result.success is False
        assert "file not readable" in result.error
        assert adapter._app.sends == []

    @pytest.mark.anyio
    async def test_accept_uploads_with_content_range_and_posts_info_card(self, tmp_path, monkeypatch, public_dns):
        file = tmp_path / "report.pdf"
        file.write_bytes(b"%PDF-1.4 fake body")
        adapter, mt_api, teams_mod = self._adapter(), self._mt_api(), self._teams_module()
        adapter._get_botframework_token = AsyncMock(return_value="bf-token")
        adapter._card_action_denied = lambda _from: None
        adapter._conv_refs["19:abc@thread.v2"] = SimpleNamespace(service_url="https://smba.trafficmanager.net/teams/")
        attachment, info_card, msg_input = MagicMock(), MagicMock(), MagicMock()
        monkeypatch.setattr(mt_api, "Attachment", attachment)
        monkeypatch.setattr(mt_api, "MessageActivityInput", msg_input)
        monkeypatch.setattr(teams_mod, "FileInfoCard", info_card)

        assert (await adapter.send_document("19:abc@thread.v2", str(file))).success is True
        key = next(iter(adapter._pending_file_uploads))

        puts = []

        class _StubPut:
            def __init__(self, url, data, headers):
                puts.append((url, data, headers))
                self.status = 201

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def json(self):
                return {"id": "drive-item-1"}

            async def text(self):
                return ""

        class _StubAiohttpSession:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            def put(self, url, data=None, headers=None, timeout=None):
                return _StubPut(url, data, headers)

        import aiohttp as _aiohttp_module
        monkeypatch.setattr(_aiohttp_module, "ClientSession", _StubAiohttpSession)

        posts = []

        class _StubHttpxClient:
            def __init__(self, *args, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def post(self, url, headers=None, content=None):
                posts.append((url, headers, content))
                return SimpleNamespace(status_code=201, json=lambda: {"id": "info-activity-id"}, text="")

        monkeypatch.setattr("httpx.AsyncClient", _StubHttpxClient)

        await adapter._on_file_consent(self._invoke(action="accept", key=key))

        assert adapter._pending_file_uploads == {}  # the accept consumed the registry entry
        assert len(puts) == 1
        put_url, put_data, put_headers = puts[0]
        assert put_url == "https://contoso-my.sharepoint.com/_api/v2.0/driveItems/uploadSession"
        assert put_data == b"%PDF-1.4 fake body"
        # OneDrive upload sessions require byte-range framing even for a single PUT.
        assert put_headers["Content-Range"] == f"bytes 0-{len(put_data) - 1}/{len(put_data)}"
        assert put_headers["Content-Type"] == "application/octet-stream"

        assert len(posts) == 1
        post_url, post_headers, post_body = posts[0]
        assert post_url == "https://smba.trafficmanager.net/teams/v3/conversations/19:abc@thread.v2/activities"
        assert post_headers["Authorization"] == "Bearer bf-token"
        # The file.info card: attachment carries contentUrl + name, content carries {uniqueId, fileType}
        # from uploadInfo, and no etag (Microsoft's file-bot sample shape, verified live). This is the
        # SECOND Attachment call — the consent card during send_document was the first.
        assert attachment.call_args == call(
            content_type=_INFO_CARD_TYPE,
            content_url="https://contoso-my.sharepoint.com/personal/!file.pdf",
            name="report.pdf",
            content=info_card.return_value)
        info_card.assert_called_once_with(unique_id="item-unique-id", file_type="pdf")
        # The info-card activity is the SECOND MessageActivityInput (the consent card was first).
        assert msg_input.return_value.add_attachments.call_args == call(attachment.return_value)
        # The POST body is the serialized return of add_attachments (the adapter's msg_input).
        assert post_body == msg_input.return_value.add_attachments.return_value.model_dump_json.return_value

    @pytest.mark.anyio
    async def test_decline_drops_pending_upload_without_traffic(self, tmp_path):
        file = tmp_path / "report.pdf"
        file.write_bytes(b"%PDF-1.4 fake body")
        adapter = self._adapter()
        adapter._card_action_denied = lambda _from: None
        assert (await adapter.send_document("19:abc@thread.v2", str(file))).success is True
        key = next(iter(adapter._pending_file_uploads))
        # No client is stubbed: the conftest network fence fails the test if anything dials out.
        await adapter._on_file_consent(self._invoke(action="decline", key=key))
        assert adapter._pending_file_uploads == {}

    @pytest.mark.anyio
    async def test_accept_from_another_conversation_is_ignored(self, tmp_path):
        file = tmp_path / "report.pdf"
        file.write_bytes(b"%PDF-1.4 fake body")
        adapter = self._adapter()
        adapter._card_action_denied = lambda _from: None
        assert (await adapter.send_document("19:abc@thread.v2", str(file))).success is True
        key = next(iter(adapter._pending_file_uploads))
        # A key replayed from a different conversation must not upload or post anything (no stubs:
        # the network fence fails the test if a PUT/POST is attempted).
        await adapter._on_file_consent(self._invoke(action="accept", key=key, chat_id="19:other@thread.v2"))
        assert adapter._pending_file_uploads == {}

    @pytest.mark.anyio
    async def test_accept_with_unknown_key_is_ignored(self):
        adapter = self._adapter()
        adapter._card_action_denied = lambda _from: None
        await adapter._on_file_consent(self._invoke(action="accept", key="not-a-registered-key"))
        assert adapter._pending_file_uploads == {}

    @pytest.mark.anyio
    async def test_accept_from_sender_the_gate_denies_is_ignored(self, tmp_path):
        file = tmp_path / "report.pdf"
        file.write_bytes(b"%PDF-1.4 fake body")
        adapter = self._adapter()
        adapter._card_action_denied = lambda _from: "not authorized"
        assert (await adapter.send_document("19:abc@thread.v2", str(file))).success is True
        key = next(iter(adapter._pending_file_uploads))
        await adapter._on_file_consent(self._invoke(action="accept", key=key))
        assert adapter._pending_file_uploads == {}  # consumed without any upload (no stubs → fence)
