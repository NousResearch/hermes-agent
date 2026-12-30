"""The SDK reads the session's saved cache clock without a live agent or a turn."""

import json
import os
import time
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from agent import prompt_cache_clock as clock
from agent.prompt_cache_lifecycle.tier import adaptive_start_tier, maybe_upgrade_cache_tier
from hermes_cli import plugins
from hermes_cli.plugin_sdk.services import bind_services
from hermes_cli.plugins_idle_tasks import iter_state_files, run_plugin_idle_tasks
from hermes_sdk import PromptCache
from hermes_sdk.services import SessionStoreError
from hermes_sdk.testing import FakeServices
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import ReplaceSessionConfig
from persistence.core.errors import PersistenceError
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session, seed_usage
from tests.gateway.test_tui_session_reads import owner as reads_owner
from tests.hermes_cli.plugin_host_support import _home_with_plugins

tui = reads_owner  # the TUI-reads owner fixture under a local name

_ROUTE = ("anthropic", "https://api.anthropic.com", "claude-sonnet-4-6")
_SENT = 1_800_000_000.0
_FIVE_MINUTES = PromptCache(_SENT + 300, _SENT + 300, 300, "declared")
_UNKNOWN = PromptCache(None, None, None, "unknown")

_PLUGIN = """
import json
import os
from dataclasses import asdict
from hermes_sdk import Plugin, PromptCache

plugin = Plugin()

@plugin.idle_task("cache-probe", interval_hours=1, min_idle_hours=0, first_run="immediate")
def cache_probe(services, run):
    cache = services.sessions.prompt_cache("cached")
    assert isinstance(cache, PromptCache)
    return json.dumps({"pid": os.getpid(), "cache": asdict(cache)})
"""


def _event(session_id, *, route=_ROUTE):
    return clock.CacheEvent(
        route=route, destination=route, route_class="anthropic_spec", requested_ttl="5m", sent_at=_SENT,
        read_tokens=0, write_tokens=4800, tier="5m", confidence="declared", reason="requested_tier",
        coverage={"5m": _SENT + 300}, guaranteed_until=_SENT + 300, estimated_until=_SENT + 300,
        session_id=session_id, generation=0,
    )


def _save(store, event):
    seed_usage(store, event.session_id, cache_write_tokens=event.write_tokens, api_call_count=1,
               prompt_cache_clock=clock.event_to_json(event))


def _reader(home):
    manager = plugins.PluginManager(scope_key=str(home), owner_home=home)
    context = plugins.PluginContext(plugins.PluginManifest(name="cache-probe"), manager)
    return bind_services(context).sessions


@pytest.fixture
def stored(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with open_persistence(profile_scope(home=tmp_path)) as store:
        yield store, _reader(tmp_path)


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_prompt_cache_in_a_background_task_in_both_modes(tmp_path, monkeypatch, isolation):
    home = _home_with_plugins(tmp_path, monkeypatch, {"cache-probe": _PLUGIN}, isolation=isolation)
    with open_persistence(profile_scope(home=home)) as store:
        seed_session(store, "cached", "cli")
        _save(store, _event("cached"))

    manager = plugins.get_plugin_manager()
    manager.discover_and_load(force=True)
    try:
        assert not manager.failed_loads(), manager.failed_loads()
        [worker] = run_plugin_idle_tasks(idle_for_seconds=60, manager=manager).values()
        worker.join(timeout=20)
        assert not worker.is_alive()
        [(_, state)] = iter_state_files("cache-probe")
        assert state["last_status"] == "ok", state["last_error"]
        result = json.loads(state["last_summary"])
        assert result["cache"] == asdict(_FIVE_MINUTES)
        assert (result["pid"] != os.getpid()) == (isolation == "host")
    finally:
        manager.unload()
        if host := manager._running_plugin_host():
            host.shutdown()


def test_prompt_cache_unknown_route_is_distinct_from_missing_clock(stored):
    store, sessions = stored
    seed_session(store, "untouched", "cli")
    seed_session(store, "foreign", "cli", profile_name="other")
    _save(store, _event("foreign"))
    seed_session(store, "unobserved", "cli")
    route = ("custom", "https://provider.example/v1", "unknown-model")
    _save(store, replace(_event("unobserved", route=route), route_class="unobserved", confidence="unknown",
                         reason="runtime_tier_unreported", tier=None, guaranteed_until=None, estimated_until=None))
    seed_session(store, "broken", "cli")

    broken = _event("broken")
    for raw in ("invalid JSON", clock.event_to_json(replace(broken, route=("invalid",))),
                clock.event_to_json(replace(broken, guaranteed_until="invalid"))):
        seed_usage(store, "broken", prompt_cache_clock=raw)
        assert sessions.prompt_cache("broken") is None
    assert sessions.prompt_cache("unobserved") == _UNKNOWN
    for session_id in ("untouched", "missing", "foreign"):
        assert sessions.prompt_cache(session_id) is None


@pytest.mark.parametrize("change", ["compaction", "rotation", "route"])
def test_prompt_cache_no_longer_reports_a_rewritten_prefix_as_warm(stored, change):
    store, sessions = stored
    session_id = seed_session(store, "rewritten", "cli")
    provider, base_url, model = _ROUTE
    store.sessions.update_model(session_id, model, provider, base_url=base_url)
    seed_messages(store, session_id, {"role": "user", "content": "Hello"},
                  {"role": "assistant", "content": "How can I help?"})
    _save(store, _event(session_id))
    assert sessions.prompt_cache(session_id) == _FIVE_MINUTES

    summary = [NewMessage.from_live({"role": "user", "content": "Summary"})]
    if change == "compaction":
        store.messages.compact(session_id, summary)
    elif change == "rotation":
        store.lineage.publish_compression_child(
            session_id, CompressionChild("continuation", "cli"), summary, require_compression_lease=False,
        )
        assert sessions.prompt_cache("continuation") is None
    else:
        store.sessions.update_model(session_id, model, provider, base_url="https://other.example")
    assert sessions.prompt_cache(session_id) == _UNKNOWN


def test_prompt_cache_of_a_fallback_is_unknown_until_the_primary_answers(stored):
    store, sessions = stored
    fallback = ("openrouter", "https://openrouter.ai/api/v1", "backup-model")
    session_id = seed_session(store, "fell-back", "telegram")

    def answered(route, *, fallback_active):
        provider, base_url, model = _ROUTE
        runtime = {"provider": provider, "base_url": base_url, "model": model, "fallback_active": fallback_active}
        store.sessions.replace_session_config(
            session_id, ReplaceSessionConfig(model_config={"gateway_runtime": runtime}, model=route[2]))
        _save(store, _event(session_id, route=route))

    answered(_ROUTE, fallback_active=False)
    assert sessions.prompt_cache(session_id) == _FIVE_MINUTES
    answered(fallback, fallback_active=True)
    assert sessions.prompt_cache(session_id) == _UNKNOWN
    answered(_ROUTE, fallback_active=False)
    assert sessions.prompt_cache(session_id) == _FIVE_MINUTES


def test_prompt_cache_store_failure_is_an_error_not_an_unknown_window(stored, monkeypatch):
    store, sessions = stored
    seed_session(store, "unreadable", "cli")
    _save(store, _event("unreadable"))

    def fail(self, session_id):
        raise PersistenceError("disk I/O error")

    monkeypatch.setattr(type(store.usage), "prompt_cache_generation", fail)
    with pytest.raises(SessionStoreError):
        sessions.prompt_cache("unreadable")


def test_prompt_cache_reads_the_actual_tier_after_auto_upgrades(stored):
    store, sessions = stored
    session_id = seed_session(store, "auto-upgrades", "cli")
    provider, base_url, model = _ROUTE
    agent = SimpleNamespace(session_id=session_id, provider=provider, base_url=base_url, model=model,
                            _session_db=store, persistence=store, platform="cli", _cache_ttl_auto=True)
    agent._cache_ttl = adaptive_start_tier(agent, "1h")

    def save_reply(sent_at):
        tier = agent._cache_ttl
        event = clock.record_cache_response(
            agent, SimpleNamespace(cache_write_tokens=4800, cache_write_by_ttl={tier: 4800}),
            provider=provider, base_url=base_url, model=model, api_mode="anthropic_messages",
            attempt={"sent_at": sent_at, "marker_ttl": tier},
        )
        _save(store, event)

    save_reply(_SENT)
    assert sessions.prompt_cache(session_id) == replace(_FIVE_MINUTES, confidence="proven")

    resumed_at = _SENT + 301
    assert maybe_upgrade_cache_tier(agent, now=resumed_at)
    save_reply(resumed_at)
    assert sessions.prompt_cache(session_id) == PromptCache(resumed_at + 3600, resumed_at + 3600, 3600, "proven")


@pytest.mark.asyncio
async def test_prompt_cache_matches_context_for_warm_maybe_and_cold(tui, monkeypatch):
    from agent import system_prompt
    from gateway.session_tui_reads import _stored_id

    owner = tui
    route = ("custom", "http://127.0.0.1:9/v1", "fake-model")
    provider, base_url, model = route
    (owner.home / "config.yaml").write_text(
        f'model: {{default: {model}, provider: {provider}, base_url: "{base_url}", context_length: 128000}}\n',
    )
    session_id = (await owner.call("session.create", request_id="cache", source="tui",
                                   cwd=str(owner.workdir)))["session_id"]
    stored_id = _stored_id(owner.authority, SimpleNamespace(session_id=session_id))
    store = owner.authority.persistence
    event = replace(_event(stored_id, route=route), coverage={"5m": _SENT + 300, "1h": _SENT + 3600},
                    estimated_until=_SENT + 3600)
    _save(store, event)

    cache = _reader(owner.home).prompt_cache(stored_id)
    assert cache == PromptCache(_SENT + 300, _SENT + 3600, 300, "declared")
    window = {"guaranteed_until": cache.warm_until, "estimated_until": cache.maybe_warm_until,
              "tier": "5m", "confidence": cache.confidence}
    payload = (await owner.call("session.context_breakdown", session_id=session_id))["prompt_cache"]
    assert {key: payload[key] for key in window} == window

    agent = SimpleNamespace(session_id=stored_id, provider=provider, base_url=base_url, model=model,
                            _session_db=store, persistence=store)
    owner.authority.runner._cached_agent_for = lambda route: agent
    monkeypatch.setattr(system_prompt, "build_system_prompt_parts", lambda agent: {"stable": "Test prompt"})
    for age, status in ((60, "warm until"), (301, "may still be warm"), (3601, "expired")):
        now = _SENT + age
        monkeypatch.setattr(clock, "time", SimpleNamespace(time=lambda: now, strftime=time.strftime,
                                                          localtime=time.localtime))
        output = (await owner.call("slash.exec", session_id=session_id, command="context"))["output"]
        line = clock.render_prompt_cache_line(window, now=now)
        assert status in line
        assert line in output.splitlines()


def test_prompt_cache_uses_the_offline_fake_contract():
    with FakeServices() as fake, pytest.raises(RuntimeError, match="Supply a test implementation"):
        fake.to_services().sessions.prompt_cache("cached")

    old_reader = SimpleNamespace(usage=lambda session_id: None)
    with FakeServices(sessions=old_reader) as fake:
        assert fake.to_services().sessions.usage("cached") is None
        assert not hasattr(fake.to_services().sessions, "prompt_cache")
