"""A ``providers:`` entry that declares its wire keeps it on every route that names it.

Shape under test (a local Claude proxy): ``providers.claude-proxy`` with
``transport: anthropic_messages`` on a plain ``http://host:port`` URL. URL inference
alone says ``chat_completions`` for that URL, so any path that loses the entry's
declared transport POSTs ``/chat/completions`` to an Anthropic Messages endpoint,
gets a 404 and falls back to another model.

Seen live on v1.0.0: a ``/model`` picker tap stored the switch on the bare picker
slug with ``chat_completions``; the next turn built an OpenAI-wire client, three
404s, then the fallback model answered. The switch's credential step swallows a
failed provider lookup and lets URL inference pick the wire. The tests below cover
the picker tap (normal, and with that lookup failing or missing the entry), the
typed command, a rehydrated override, ``auxiliary.<task>`` with an explicit
``api_mode``, a MoA reference slot without one, and a pinned cron job.
"""

import asyncio
import logging
import socket
import types

import hermes_yaml as yaml
import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource

PROXY = "http://127.0.0.1:9"  # nothing listens; every connect below is refused anyway
SLUG = "claude-proxy"
FABLE = "claude-fable-5-2"
CHAT_ID = "-1001234567890"
THREAD = "8631"
SESSION_KEY = f"agent:main:telegram:group:{CHAT_ID}:{THREAD}"

_MAIN_OPUS = {"default": "claude-opus-5-5", "provider": f"custom:{SLUG}", "api_mode": "anthropic_messages"}
_MAIN_NEON = {"default": "gemini-4-neon", "provider": "google-ai-ultra"}


def _config(main: dict) -> dict:
    return {
        "model": dict(main),
        "providers": {SLUG: {
            "api": PROXY, "key_env": "CLAUDE_PROXY_KEY", "transport": "anthropic_messages",
            "default_model": "claude-opus-5-5", "models": [FABLE, "claude-opus-5-5", "claude-sonnet-5"],
        }},
        "fallback_providers": [
            {"provider": f"custom:{SLUG}", "model": "claude-opus-5-5", "base_url": PROXY,
             "api_mode": "anthropic_messages"},
        ],
        "auxiliary": {"review": {"provider": f"custom:{SLUG}", "model": FABLE, "base_url": "", "api_key": "",
                                 "api_mode": "anthropic_messages"}},
        "moa": {"default_preset": "default", "presets": {"default": {
            "reference_models": [{"provider": f"custom:{SLUG}", "model": FABLE, "reasoning_effort": "high"}],
            "aggregator": {"provider": f"custom:{SLUG}", "model": "claude-opus-5-5"}, "enabled": True,
        }}},
    }


@pytest.fixture(autouse=True)
def _no_connects(monkeypatch):
    def refuse(*_a, **_k):
        raise ConnectionRefusedError("test: no network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(params=["opus-main", "neon-main"])
def home(request, tmp_path, monkeypatch):
    import gateway.run as gateway_run
    home = tmp_path / "hermes"
    home.mkdir()
    main = _MAIN_OPUS if request.param == "opus-main" else _MAIN_NEON
    (home / "config.yaml").write_text(yaml.safe_dump(_config(main)), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CLAUDE_PROXY_KEY", "sk-proxy-test")
    monkeypatch.setattr(gateway_run, "_hermes_home", home)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    return home


class _PickerAdapter:
    def __init__(self):
        self.callback = None

    async def send_model_picker(self, *, on_model_selected, **kwargs):
        self.callback = on_model_selected
        return types.SimpleNamespace(success=True)


def _runner(adapter=None):
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.TELEGRAM: adapter or _PickerAdapter()}
    runner._voice_mode = {}
    runner._session_model_overrides = {}
    runner._running_agents = {}
    return runner


def _source():
    return SessionSource(platform=Platform.TELEGRAM, chat_id=CHAT_ID, chat_type="group", thread_id=THREAD)


def _event(text):
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=_source())


def _tap(runner, adapter, model=FABLE, slug=SLUG):
    async def run():
        assert await runner._handle_model_command(_event("/model")) is None  # picker sent
        assert adapter.callback is not None
        return await adapter.callback(CHAT_ID, model, slug)
    return asyncio.run(run())


def _wire_of_turn(runner):
    """The turn after the switch: runtime resolution, then the agent the gateway builds from it."""
    from run_agent import AIAgent
    model, runtime = runner._resolve_session_agent_runtime(source=_source(), session_key=SESSION_KEY)
    route = runner._resolve_turn_agent_config("", model, runtime, tier=None)
    agent = AIAgent(model=route["model"], **route["runtime"], quiet_mode=True, skip_context_files=True,
                    skip_memory=True, platform="telegram")
    return model, runtime, agent


def _assert_messages_wire(model, runtime, agent):
    assert model == FABLE
    assert runtime["api_mode"] == "anthropic_messages"
    assert runtime["base_url"] == PROXY
    assert agent.api_mode == "anthropic_messages"
    assert agent._anthropic_client is not None  # Messages client: POST {PROXY}/v1/messages


# --- /model picker tap ---------------------------------------------------------------------------

def test_picker_tap_stores_and_runs_the_entry_wire(home):
    adapter = _PickerAdapter()
    runner = _runner(adapter)
    reply = _tap(runner, adapter)
    assert FABLE in str(reply)
    override = runner._session_model_overrides[SESSION_KEY]
    assert (override["model"], override["api_mode"], override["base_url"]) == (FABLE, "anthropic_messages", PROXY)
    _assert_messages_wire(*_wire_of_turn(runner))


def test_picker_tap_keeps_the_declared_wire_when_the_provider_lookup_fails(home, monkeypatch, caplog):
    """The live failure: the resolver raised inside the switch and the swallowed error let URL
    inference store ``chat_completions``. The entry declares its wire; the switch must use it,
    and say what failed."""
    from hermes_cli import model_switch

    def lookup_fails(self, **kwargs):
        raise RuntimeError("simulated provider lookup failure")
    monkeypatch.setattr(model_switch._Switch, "resolve_runtime", lookup_fails)
    adapter = _PickerAdapter()
    runner = _runner(adapter)
    with caplog.at_level(logging.WARNING):
        _tap(runner, adapter)
    override = runner._session_model_overrides[SESSION_KEY]
    assert override["api_mode"] == "anthropic_messages"
    assert override["base_url"] == PROXY
    assert override["api_key"] == "sk-proxy-test"
    assert "simulated provider lookup failure" in caplog.text
    monkeypatch.undo()  # the turn resolves normally
    _assert_messages_wire(*_wire_of_turn(runner))


def test_picker_tap_keeps_the_declared_wire_when_the_lookup_misses_the_entry(home, monkeypatch):
    """The resolver answers, but from the URL (the named entry was not matched): same 404 shape."""
    from hermes_cli import model_switch

    def url_inferred(self, **kwargs):
        self.api_key = kwargs.get("explicit_api_key") or ""
        self.base_url = kwargs.get("explicit_base_url") or ""
        self.api_mode = "chat_completions"
    monkeypatch.setattr(model_switch._Switch, "resolve_runtime", url_inferred)
    adapter = _PickerAdapter()
    runner = _runner(adapter)
    _tap(runner, adapter)
    assert runner._session_model_overrides[SESSION_KEY]["api_mode"] == "anthropic_messages"


def test_switch_model_codex_runtime_opt_in_is_not_overridden(home, monkeypatch):
    """Only a URL-inferred ``chat_completions`` yields to the declared wire; any other answer from
    the resolver (here the ``model.openai_runtime`` app-server overlay) stands."""
    from hermes_cli import model_switch

    def app_server(self, **kwargs):
        self.api_key, self.base_url, self.api_mode = "k", PROXY, "codex_app_server"
    monkeypatch.setattr(model_switch._Switch, "resolve_runtime", app_server)
    result = model_switch.switch_model(
        FABLE, current_provider=f"custom:{SLUG}", current_model="claude-opus-5-5", explicit_provider=SLUG,
        user_providers=_config(_MAIN_OPUS)["providers"], custom_providers=None)
    assert result.api_mode == "codex_app_server"


# --- typed /model ----------------------------------------------------------------------------------

@pytest.mark.parametrize("command", [f"/model {FABLE}", f"/model {FABLE} --provider {SLUG}",
                                     f"/model {FABLE} --provider custom:{SLUG}"])
def test_typed_switch_runs_the_entry_wire(home, command):
    runner = _runner()
    reply = asyncio.run(runner._handle_model_command(_event(command)))
    assert FABLE in str(reply)
    assert runner._session_model_overrides[SESSION_KEY]["api_mode"] == "anthropic_messages"
    _assert_messages_wire(*_wire_of_turn(runner))


# --- override rehydrated after a restart ----------------------------------------------------------

@pytest.mark.parametrize("provider", [SLUG, f"custom:{SLUG}"])
def test_rehydrated_override_runs_the_entry_wire(home, provider):
    stored = {"model": FABLE, "provider": provider, "base_url": PROXY}

    class _Store:
        def get_model_override(self, key):
            return dict(stored) if key == SESSION_KEY else None

    runner = _runner()
    runner.session_store = _Store()
    _assert_messages_wire(*_wire_of_turn(runner))


# --- auxiliary.review, MoA reference slot, cron job -------------------------------------------------

def test_auxiliary_review_uses_the_messages_client(home):
    from agent.auxiliary_client import AnthropicAuxiliaryClient, get_text_auxiliary_client
    client, model = get_text_auxiliary_client("review")
    assert model == FABLE
    assert isinstance(client, AnthropicAuxiliaryClient)


def test_moa_reference_slot_resolves_the_entry_wire(home):
    from agent import moa_loop
    moa_loop._runtime_cache.clear()
    runtime = moa_loop._slot_runtime({"provider": f"custom:{SLUG}", "model": FABLE, "reasoning_effort": "high"})
    assert runtime["api_mode"] == "anthropic_messages"
    assert runtime["base_url"] == PROXY


def test_moa_reference_slot_call_builds_the_messages_client(home):
    """What the slot's ``call_llm`` resolves: the named entry's Messages client, not an OpenAI one."""
    from agent import moa_loop
    from agent.auxiliary_client import AnthropicAuxiliaryClient, resolve_provider_client
    moa_loop._runtime_cache.clear()
    runtime = moa_loop._call_runtime(moa_loop._slot_runtime({"provider": f"custom:{SLUG}", "model": FABLE}))
    client, model = resolve_provider_client(
        runtime["provider"], runtime["model"], explicit_base_url=runtime.get("base_url"),
        explicit_api_key=runtime.get("api_key"), api_mode=runtime.get("api_mode"))
    assert model == FABLE
    assert isinstance(client, AnthropicAuxiliaryClient)


def test_pinned_cron_job_resolves_the_entry_wire(home):
    """Job ``Monthly review (pinned model)``: model and provider pinned, no base_url/api_mode."""
    from cron import scheduler
    job = {"id": "a1b2c3d4e5f6", "name": "Monthly review (pinned model)", "model": FABLE,
           "provider": f"custom:{SLUG}", "base_url": None}
    jc = scheduler._load_cron_job_config(job, job["id"], job["name"])
    runtime, model = scheduler._resolve_job_runtime(job, job["id"], jc)
    assert model == FABLE
    assert runtime["api_mode"] == "anthropic_messages"
    assert runtime["base_url"] == PROXY
