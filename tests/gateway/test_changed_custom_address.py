"""``providers.custom`` gets a new address while a chat is open: ``/model <name>`` goes there, with the new key.

Only an address the user gave himself stays. Which of the two it was is recorded when the route is made: afterwards
an address that left the config looks the same as one that never was in it."""
import json
import sqlite3
from types import SimpleNamespace

import pytest

from tests.fixtures.local_and_custom_servers import OwnServer
from tests.gateway.test_local_pick_text_stays_local import gateway_chat  # noqa: F401 -- fixture


def _configure(home, url, key="old-key", name="custom", **extra):
    import hermes_yaml as yaml
    path = home / "config.yaml"
    config = yaml.safe_load(path.read_text()) if path.exists() else {}  # a running app may have rewritten it
    config.update(model={"provider": "custom", "default": "m1", "context_length": 131072}, **extra)
    config["providers"] = {**config.get("providers", {}), name: {"base_url": url, "api_key": key, "model": "m1"}}
    path.write_text(json.dumps(config))


def _origin(home, sid):
    with sqlite3.connect(home / "state.db") as db:
        config = json.loads(db.execute("SELECT model_config FROM sessions WHERE id=?", (sid,)).fetchone()[0])
    return (config.get("_context_route") or {}).get("route_origin")


@pytest.fixture
def two_servers():
    old, new = OwnServer(), OwnServer()
    yield old, new
    for server in (old, new):
        server.close()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("old_server, restart", [("on", False), ("off", False), ("on", True)])
def test_a_gateway_chat_follows_the_changed_entry(gateway_chat, two_servers, old_server, restart):  # noqa: F811
    servers, run = gateway_chat
    old, new = two_servers
    saved = {}

    async def first(chat):
        _configure(servers.home, old.url)
        chat.sid = saved["sid"] = (await chat.call("session.create", source="tui", request_id="c", toolsets=[]))["session_id"]
        await chat.turn("PRIVATE one")
        _configure(servers.home, new.url, "new-key")
        await chat.turn("PRIVATE two")  # the frozen chat still runs on the old address: that must not make it a typed one
        assert old.answered("PRIVATE two") and _origin(servers.home, chat.sid) is None
        if not restart:
            await switch(chat)

    async def switch(chat):
        if old_server == "off":
            old.close()
        chat.sid = saved["sid"]
        await chat.model(model="m2")
        await chat.turn("PRIVATE three")
        assert (new.answered("PRIVATE three"), new.last_key) == ("m2", "new-key")
        assert not old.answered("PRIVATE three")

    async def later(chat):
        _configure(servers.home, new.url, "new-key")
        await switch(chat)
    run(first)
    if restart:
        run(later)


@pytest.mark.platforms("linux")
def test_a_gateway_chat_on_a_typed_address_ignores_the_changed_entry(gateway_chat, two_servers):  # noqa: F811
    servers, run = gateway_chat
    entry, moved = two_servers
    own, saved = OwnServer(), {}

    async def first(chat):
        _configure(servers.home, entry.url)
        chat.sid = saved["sid"] = (await chat.call(
            "session.create", source="cli", request_id="c", toolsets=[], model="m1", provider="custom",
            base_url=own.url))["session_id"]
        await chat.turn("PRIVATE one")
        _configure(servers.home, moved.url)
        await chat.model(model="m2")
        await chat.turn("PRIVATE two")
        assert _origin(servers.home, chat.sid) == "typed"

    async def later(chat):
        _configure(servers.home, moved.url)
        chat.sid = saved["sid"]
        await chat.model(model="m1")
        await chat.turn("PRIVATE three")
    try:
        run(first)
        run(later)
        assert [own.answered(t) for t in ("PRIVATE one", "PRIVATE two", "PRIVATE three")] == ["m1", "m2", "m1"]
        assert not entry.bodies and not moved.bodies
    finally:
        own.close()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **kw: {})
    return tmp_path


def _cli(home, url, name="custom", typed=False):
    """The CLI's own route, as its startup resolved it while the entry *name* was at *url* (or *url* was typed)."""
    from hermes_cli.runtime_provider import resolve_runtime_provider
    if not typed:
        _configure(home, url, name=name)
    chat = resolve_runtime_provider(requested=name, **({"explicit_base_url": url, "explicit_api_key": "old-key"} if typed else {}))
    assert chat["base_url"] == url
    return SimpleNamespace(model="m1", **{k: chat[k] for k in ("provider", "requested_provider", "base_url", "api_key")})


def _cli_switch(cli):
    from hermes_cli.cli_model_switch_mixin import _switch_model_from
    from hermes_cli.config import get_compatible_custom_providers, load_config
    config = load_config()
    return _switch_model_from(cli, "m2", is_global=False, explicit_provider="", user_providers=config.get("providers"),
                              custom_providers=get_compatible_custom_providers(config))


@pytest.mark.parametrize("old_server", ["on", "off"])
def test_the_cli_follows_the_changed_entry(home, two_servers, old_server):
    old, new = two_servers
    cli = _cli(home, old.url)
    _configure(home, new.url, "new-key")
    if old_server == "off":
        old.close()
    result = _cli_switch(cli)
    assert (result.success, result.base_url, result.api_key) == (True, new.url, "new-key")


def test_the_cli_takes_a_new_key_and_keeps_a_typed_address(home, two_servers):
    old, new = two_servers
    cli = _cli(home, old.url)
    _configure(home, old.url, "new-key")
    result = _cli_switch(cli)
    assert (result.base_url, result.api_key) == (old.url, "new-key")
    _configure(home, new.url)
    result = _cli_switch(_cli(home, old.url, typed=True))
    assert (result.base_url, result.api_key) == (old.url, "old-key")


@pytest.mark.parametrize("name", ["llamacpp", "ollama", "vllm", "local"])
def test_an_entry_with_a_local_name_is_followed_to_its_new_address(home, two_servers, name):
    """And not to ``providers.custom``, which the alias table reads those names as."""
    old, new = two_servers
    outside = OwnServer()
    try:
        _configure(home, outside.url)
        cli = _cli(home, old.url, name)
        _configure(home, new.url, "new-key", name)
        result = _cli_switch(cli)
        assert (result.base_url, result.api_key) == (new.url, "new-key")
    finally:
        outside.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_messaging_model_follows_the_entry_and_keeps_a_typed_address(home, two_servers, restart):
    from gateway.config import GatewayConfig, Platform
    from gateway.platforms.event import MessageEvent, MessageType
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource, SessionStore
    old, new = two_servers
    own = OwnServer()
    _configure(home, old.url, model_aliases={"mine": {"model": "m3", "provider": "custom", "base_url": own.url}})
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1", chat_type="dm", user_id="u")
    stores = []

    def runner():
        made = object.__new__(GatewayRunner)
        made.adapters, made._voice_mode, made._session_model_overrides, made.config = {}, {}, {}, GatewayConfig()
        made.session_store = SessionStore(home / "sessions", made.config)
        stores.append(made.session_store)
        return made

    async def pick(gateway, text):
        await gateway._handle_model_command(MessageEvent(text=f"/model {text} --session", message_type=MessageType.TEXT, source=source))
        key = gateway.session_store.get_or_create_session(source).session_key
        _, runtime = gateway._resolve_session_agent_runtime(source=source, session_key=key)
        return runtime["base_url"], runtime["api_key"]
    try:
        gateway = runner()
        gateway.session_store.get_or_create_session(source)
        assert (await pick(gateway, "m2"))[0] == old.url
        _configure(home, new.url, "new-key")
        gateway = runner() if restart else gateway
        assert await pick(gateway, "m1") == (new.url, "new-key")
        assert (await pick(gateway, "mine"))[0] == own.url
        gateway = runner() if restart else gateway
        assert (await pick(gateway, "m2"))[0] == own.url
    finally:
        for store in stores:
            store.close_all_db_handles()
        own.close()
