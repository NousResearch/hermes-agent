"""A /model switch sends each endpoint its own key, never another's, and stores the key the next turn needs.

Real loopback servers record what they receive and refuse a request without their key."""

import asyncio
import json
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import hermes_yaml as yaml
from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore

KEYS = {"alpha": "KEY_ALPHA", "beta": "KEY_BETA", "ollama": "KEY_OLLAMA", "plain": None}


class _Endpoint:
    """An OpenAI-compatible server (Ollama's ``/api/tags`` too); ``seen`` holds the keys it was sent."""

    def __init__(self, name):
        self.name, self.seen, own = name, [], KEYS[name]
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _answer(self):
                self.rfile.read(int(self.headers.get("content-length") or 0))
                key = (self.headers.get("authorization") or "").removeprefix("Bearer ")
                endpoint.seen.append(key)
                tags = self.path == "/api/tags"
                known = (name == "ollama") if tags else self.path.endswith(("/models", "/chat/completions"))
                self.send_response(404 if not known else 401 if own and key != own else 200)
                self.end_headers()
                models = [f"{name}-one", f"{name}-two"]
                self.wfile.write(json.dumps({"models": [{"name": m, "model": m} for m in models]} if tags else {
                    "data": [{"id": m} for m in models]}).encode())

            do_GET = do_POST = _answer

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"
        self.url = f"{self.origin}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


class _Picker:
    async def send_model_picker(self, *, on_model_selected, providers, **_kwargs):
        self.tap = on_model_selected
        self.current = next((row["slug"] for row in providers if row["is_current"]), None)
        return types.SimpleNamespace(success=True)


@pytest.fixture()
def endpoints():
    servers = {name: _Endpoint(name) for name in KEYS}
    yield servers
    for endpoint in servers.values():
        endpoint.server.shutdown()
        endpoint.server.server_close()


# route -> (default provider, channel provider, saved pick's (provider, endpoint), endpoint the chat is on)
ROUTES = {
    "named channel key, pick on another origin": ("custom:beta", "custom:alpha", ("custom", "plain"), "plain"),
    "channel key, pick on another origin": ("alpha address", "custom", ("custom", "plain"), "plain"),
    "channel key, pick on the same origin": ("alpha address", "custom", ("custom", "alpha"), "alpha"),
    "channel key, pick on another path of its origin": ("alpha address", "custom", ("custom", "alpha", "/v2"), "alpha"),
    "keyless pick": ("alpha address", None, ("custom", "plain"), "plain"),
    "named entry with its own key": ("custom:alpha", None, ("custom:beta", "beta"), "beta"),
    "keyed Ollama address": ("ollama address", None, ("custom", "ollama"), "ollama"),
    "default route only": ("alpha address", None, None, "alpha"),
}
ACTIONS = {"picker tap": "", "typed": "{model}", "--provider custom": "{model} --provider custom", "--once": "{model} --once"}
STATES = ["restarted"]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("action", ACTIONS)
@pytest.mark.parametrize("route", ROUTES)
async def test_a_switch_keeps_each_key_on_its_own_server(tmp_path, monkeypatch, endpoints, route, action, state):
    default, channel, saved, on = ROUTES[route]
    # With named entries configured, an explicit bare ``custom`` means the first of them.
    names_custom = action == "--provider custom" or (action == "picker tap" and saved and saved[0] == "custom")
    # With a bare custom default, a name typed alone goes back to the configured address.
    back_to_config = default == "alpha address" and action in ("typed", "--once", "--session")
    lands_on = "alpha" if (default.startswith("custom:") and names_custom) or back_to_config else on
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("gateway.run._hermes_home", home)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **kw: {})
    model = {"default": f"{on}-one", "provider": default}
    if default.endswith(" address"):  # a bare custom endpoint with its key beside it
        name = default.removesuffix(" address")
        model.update(provider="custom", base_url=endpoints[name].url, api_key=KEYS[name])
    (home / "config.yaml").write_text(yaml.safe_dump({"model": model, "custom_providers": [
        {"name": name, "base_url": endpoints[name].url, "api_key": KEYS[name], "model": f"{name}-one"}
        for name in ("alpha", "beta") if model["provider"] != "custom"],
        **({"providers": {"ollama": {"base_url": endpoints["ollama"].url}}} if on == "ollama" else {})}), encoding="utf-8")

    picker = _Picker()
    runner = object.__new__(GatewayRunner)
    runner.adapters, runner._voice_mode, runner._session_model_overrides = {Platform.TELEGRAM: picker}, {}, {}
    runner._running_agents = {}
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token="***",
        channel_overrides={"12345": ChannelOverride(model=f"{on}-one", provider=channel)} if channel else {})})
    runner.session_store = SessionStore(home / "sessions", runner.config)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm")

    def _command(args):
        return runner._handle_model_command(MessageEvent(
            text=f"/model {args}".strip(), message_type=MessageType.TEXT, source=source))

    try:
        key = runner.session_store.get_or_create_session(source).session_key
        if saved:
            runner.session_store.set_model_override(
                key, {"model": f"{on}-one", "provider": saved[0], "base_url": endpoints[saved[1]].origin + (saved[2:] or ("/v1",))[0]})
        if state == "running":  # a message came before the switch and loaded the pick
            runner._resolve_session_agent_runtime(source=source, session_key=key)
        if action == "picker tap":
            assert await _command("") is None
            reply = await picker.tap("12345", f"{on}-two", picker.current)
        else:
            reply = await _command(ACTIONS[action].format(model=f"{on}-two"))
        received = {name: sorted(set(endpoint.seen)) for name, endpoint in endpoints.items() if endpoint.seen}
        stored = runner._session_model_override(key) or {}
        next_model, runtime = runner._resolve_session_agent_runtime(source=source, session_key=key)
        answer = await asyncio.to_thread(
            httpx.post, f"{runtime['base_url']}/chat/completions", json={"model": next_model},
            headers={"Authorization": f"Bearer {runtime['api_key'] or '-'}"})
    finally:
        runner.session_store.close_all_db_handles()

    def _where(url):
        return next((name for name, endpoint in endpoints.items() if (url or "").startswith(endpoint.origin)), url)

    print("ROW", json.dumps([route, action, state, received, [stored.get("api_key"), _where(stored.get("base_url"))],
                             [next_model, runtime["api_key"], _where(runtime["base_url"]), answer.status_code]]), reply.splitlines()[0])
    for name, endpoint in endpoints.items():
        foreign = set(KEYS.values()) - {KEYS[name], None}
        assert not foreign.intersection(endpoint.seen), f"{name} was sent another server's key"
    assert (next_model, _where(runtime["base_url"]), answer.status_code) == (f"{on}-two", lands_on, 200)
    assert _where(stored.get("base_url")) == lands_on
    assert KEYS[lands_on] is None or stored.get("api_key") == KEYS[lands_on]
