"""A bare ``/model`` renews no login: expired OAuth logins are routine, and their refresh tokens are single-use."""

import asyncio
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import hermes_yaml as yaml
from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore

CODEX = {"model": "gpt-5.4", "provider": "openai-codex", "base_url": "https://chatgpt.com/backend-api/codex"}


def _expired_token():
    claims = base64.urlsafe_b64encode(json.dumps({"exp": int(time.time()) - 60}).encode()).decode().rstrip("=")
    return f"stub.{claims}.stub"


@pytest.fixture()
def login_service(monkeypatch):
    """A loopback login service that is down, and slow to say so."""
    posts, answer = [], threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            posts.append(self.path)
            answer.wait(3)
            self.send_response(503)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for module in ("hermes_cli.auth", "hermes_cli.auth_codex"):
        monkeypatch.setattr(f"{module}.CODEX_OAUTH_TOKEN_URL", f"http://127.0.0.1:{server.server_port}/refresh")
    yield posts
    answer.set()
    server.shutdown()
    server.server_close()


@pytest.fixture()
def start(tmp_path, monkeypatch, login_service):
    """``start(default)`` -> a runner just restarted on a home with an expired stored Codex login."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run._hermes_home", home)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **kw: {})
    monkeypatch.setattr("hermes_cli.model_switch.list_authenticated_providers", lambda **kw: [])
    from hermes_cli.auth_codex import _save_codex_tokens
    _save_codex_tokens({"access_token": _expired_token(), "refresh_token": "standin"})
    stores = []

    def _start(default):
        (home / "config.yaml").write_text(yaml.safe_dump({"model": default, "custom_providers": [
            {"name": "alpha", "base_url": "http://127.0.0.1:9/alpha", "api_key": "k", "model": "alpha-model"}]}), encoding="utf-8")
        runner = object.__new__(GatewayRunner)
        runner.adapters, runner._voice_mode, runner._session_model_overrides = {}, {}, {}
        runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
            enabled=True, token="***",
            channel_overrides={"777": ChannelOverride(model="gpt-5.4", provider="openai-codex")})})
        runner.session_store = SessionStore(home / "sessions", runner.config)
        stores.append(runner.session_store)
        return runner

    _start.auth_file = home / "auth.json"
    yield _start
    for store in stores:
        store.close_all_db_handles()


def _model(thread_id):
    return MessageEvent(text="/model", message_type=MessageType.TEXT, source=SessionSource(
        platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm", thread_id=thread_id))


ALPHA = {"default": "alpha-model", "provider": "custom:alpha"}


@pytest.mark.asyncio
@pytest.mark.parametrize("default, thread_id, saved", [
    pytest.param(ALPHA, "888", CODEX, id="saved-pick"),
    pytest.param({"default": "gpt-5.4", "provider": "openai-codex"}, "888", None, id="default"),
    pytest.param({"default": "gpt-5.4"}, "888", None, id="no-provider-set"),
    pytest.param(ALPHA, "777", None, id="channel-override"),
])
async def test_reading_the_model_renews_no_login(start, login_service, default, thread_id, saved):
    runner, event = start(default), _model(thread_id)
    key = runner.session_store.get_or_create_session(event.source).session_key
    runner.session_store.set_model_override(key, saved)
    stored = start.auth_file.read_bytes()
    header = (await runner._handle_model_command(event)).splitlines()[0]
    assert "gpt-5.4" in header and "Codex" in header  # an expired login is still a login
    assert login_service == []
    assert start.auth_file.read_bytes() == stored
    assert not runner._session_model_overrides.get(key)  # read, not activated


@pytest.mark.asyncio
async def test_a_slow_login_service_does_not_hold_up_another_chat(start, login_service):
    runner, expired, healthy = start(ALPHA), _model("888"), _model("999")
    key = runner.session_store.get_or_create_session(expired.source).session_key
    runner.session_store.set_model_override(key, CODEX)
    first, second = await asyncio.wait_for(
        asyncio.gather(runner._handle_model_command(expired), runner._handle_model_command(healthy)), 2.5)
    assert "gpt-5.4" in first and "alpha-model" in second
    assert login_service == []


@pytest.mark.asyncio
async def test_a_saved_pick_without_any_login_shows_the_default(start):
    runner, event = start(ALPHA), _model("888")
    key = runner.session_store.get_or_create_session(event.source).session_key
    runner.session_store.set_model_override(key, CODEX)
    start.auth_file.write_text("{}", encoding="utf-8")
    assert "alpha-model" in (await runner._handle_model_command(event)).splitlines()[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, row, shown", [
    ("openai-codex", {"auth_type": "oauth", "refresh_token": "standin", "last_status": "dead"}, "alpha-model"),
    ("anthropic", {"auth_type": "oauth", "refresh_token": "standin", "last_status": "dead"}, "alpha-model"),
    ("openai-codex", {"auth_type": "oauth", "refresh_token": "standin", "last_status": None}, "picked-model"),
    ("minimax-oauth", {"auth_type": "api_key", "last_status": None}, "picked-model"),
    ("qwen-oauth", {"auth_type": "api_key", "last_status": None}, "picked-model"),
])
async def test_a_refused_login_is_none_and_a_pasted_key_is_one(start, provider, row, shown):
    runner, event = start(ALPHA), _model("888")
    key = runner.session_store.get_or_create_session(event.source).session_key
    runner.session_store.set_model_override(key, {"model": "picked-model", "provider": provider})
    start.auth_file.write_text(json.dumps({"version": 1, "credential_pool": {provider: [
        {"id": "r1", "label": "x", "source": "manual", "priority": 0, "access_token": _expired_token(), **row}]}}), encoding="utf-8")
    assert shown in (await runner._handle_model_command(event)).splitlines()[0]


@pytest.mark.asyncio
async def test_the_nous_row_renews_no_login_to_learn_its_tier(start, monkeypatch):
    from hermes_cli import model_switch_providers
    renewed = []
    monkeypatch.setattr("hermes_cli.auth.resolve_nous_access_token", lambda *a, **kw: renewed.append(1) or "")
    monkeypatch.setattr("hermes_cli.models.fetch_nous_recommended_models", lambda *a, **kw: {})
    monkeypatch.setattr("hermes_cli.models._free_tier_cache", {})
    monkeypatch.setattr("hermes_cli.model_switch.list_authenticated_providers", model_switch_providers.list_authenticated_providers)
    runner = start({"default": "hermes-4", "provider": "nous"})
    start.auth_file.write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {"nous": {
        "access_token": _expired_token(), "refresh_token": "standin", "expires_at": "2020-01-01T00:00:00+00:00",
        "portal_base_url": "https://portal.nousresearch.com"}}}), encoding="utf-8")
    reply = await runner._handle_model_command(_model("888"))
    assert "hermes-4" in reply.splitlines()[0] and "--provider nous" in reply
    assert renewed == []
