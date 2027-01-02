"""After a restart a bare ``/model`` names the route the turn's own resolver picks, for every way to choose one."""

import re

import pytest

import hermes_yaml as yaml
from gateway.config import ChannelOverride, GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore

URL = "http://127.0.0.1:9"
NAMED = {"default": "alpha-model", "provider": "custom:alpha"}
BARE = {"default": "bare-model", "provider": "custom", "base_url": f"{URL}/bare/v1"}
OLLAMA = {**BARE, "provider": "ollama"}
ENTRIES = [{"name": name, "base_url": f"{URL}/{name}/v1", "model": f"{name}-model", **key}
           for name, key in (("alpha", {"api_key": "k"}), ("beta", {"api_key": "k"}), ("nokey", {}))]


def _pick(model, provider, path=None):
    return {"model": model, "provider": provider, "base_url": path and f"{URL}/{path}/v1"}


ROUTES = {
    "default": (NAMED, None, None),
    "pick: named entry": (NAMED, None, _pick("beta-model", "custom:beta", "beta")),
    "pick: named entry without a key": (NAMED, None, _pick("nokey-model", "custom:nokey", "nokey")),
    "pick: provider removed": (NAMED, None, _pick("gone-model", "custom:gone", "gone")),
    "pick: bare custom address": (NAMED, None, _pick("own-model", "custom", "own")),
    "pick: bare custom, address in config": (BARE, None, _pick("own-model", "custom")),
    "pick: bare custom, no address": (NAMED, None, _pick("own-model", "custom")),
    "pick: LM Studio without a key": (NAMED, None, _pick("lm-model", "lmstudio", "lm")),
    "pick: Ollama, address in config": (OLLAMA, None, _pick("oll-model", "ollama")),
    "pick: Ollama, no address in config": (NAMED, None, _pick("oll-model", "ollama", "own")),
    "pick: llama.cpp, no server": (NAMED, None, _pick("ll-model", "llamacpp")),
    "pick: DeepSeek without a key": (NAMED, None, _pick("deepseek-v4-flash", "deepseek")),
    "channel: named entry only": (NAMED, ("", "custom:beta"), None),
    "channel: LM Studio only": (NAMED, ("", "lmstudio"), None),
    "channel: model only": (NAMED, ("lane-model", ""), None),
    "channel: model only, bare custom default": (BARE, ("lane-model", ""), None),
    "channel: model and named entry": (NAMED, ("lane-model", "custom:beta"), None),
    "channel: model and bare custom": (BARE, ("lane-model", "custom"), None),
    "channel: bare custom only": (BARE, ("", "custom"), None),
    "pick over channel": (NAMED, ("lane-model", "custom:beta"), _pick("nokey-model", "custom:nokey", "nokey")),
    "removed pick over channel": (NAMED, ("lane-model", "custom:beta"), _pick("gone-model", "custom:gone", "gone")),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_model_shows_the_route_the_next_reply_uses(tmp_path, monkeypatch, route):
    from hermes_cli import model_switch
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError, session_provider_identity
    default, channel, saved = ROUTES[route]
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("LM_BASE_URL", f"{URL}/lm/v1")
    monkeypatch.setattr("gateway.run._hermes_home", home)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **kw: {})
    (home / "config.yaml").write_text(yaml.safe_dump({"model": default, "custom_providers": ENTRIES}), encoding="utf-8")
    rows, real = [], model_switch.list_authenticated_providers
    monkeypatch.setattr(model_switch, "list_authenticated_providers", lambda **kw: rows.extend(real(**kw)) or rows)
    runner = object.__new__(GatewayRunner)
    runner.adapters, runner._voice_mode, runner._session_model_overrides = {}, {}, {}
    overrides = {"12345": ChannelOverride(model=channel[0], provider=channel[1])} if channel else {}
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(
        enabled=True, token="***", channel_overrides=overrides)})
    runner.session_store = SessionStore(home / "sessions", runner.config)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm")
    typed = {}

    async def _capture(ctx, *_args):
        typed.update(model=ctx.current_model, provider=ctx.current_provider)
        return None, "stop"

    monkeypatch.setattr(runner, "_perform_model_switch", _capture)
    try:
        key = runner.session_store.get_or_create_session(source).session_key
        runner.session_store.set_model_override(key, saved)
        reply = await runner._handle_model_command(MessageEvent(text="/model", message_type=MessageType.TEXT, source=source))
        await runner._handle_model_command(MessageEvent(text="/model other --session", message_type=MessageType.TEXT, source=source))
        if route == "pick: llama.cpp, no server":  # the message waits for that server: no other model gets it
            with pytest.raises(LocalRuntimeUnavailableError):
                runner._resolve_session_agent_runtime(source=source, session_key=key)
            assert (saved["model"] in reply.splitlines()[0], typed) == (True, {"model": saved["model"], "provider": "llamacpp"})
            return
        model, runtime = runner._resolve_session_agent_runtime(source=source, session_key=key)
    finally:
        runner.session_store.close_all_db_handles()
    provider = session_provider_identity(runtime["provider"], runtime["requested_provider"], runtime["base_url"], model)
    shown = re.search(r"`([^`]*)`", reply.splitlines()[0]).group(1)
    current = [row for row in rows if row["is_current"]]
    print("ROW", "|".join([route, shown, ",".join(row["slug"] for row in current) or "-",
                           f"{typed['model']} @ {typed['provider']}", model, provider, runtime["base_url"]]))
    assert (shown, typed) == (model, {"model": model, "provider": provider})
    if provider != "ollama":  # the list has no row under a local server's own name, so none can be marked
        assert [row["slug"] for row in current] == [provider]
        assert model in current[0]["models"]
