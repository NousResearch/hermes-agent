"""Reload, session ownership, credentials and recovery across manual selection."""
import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway.run_manual_fallback import turn_chain
from hermes_constants import get_hermes_home
from tests.gateway.test_fallback_command import ENTRY, KEY, reopen, send
from tests.gateway import test_fallback_command as command_cases

routed = command_cases.routed
manual = command_cases.manual


@pytest.mark.asyncio
async def test_stale_writer_and_failed_reset_preserve_resources(manual, monkeypatch):
    runner, _, entry = manual
    assert "ON" in await send(manual, "/fallback on")
    from gateway.platforms.event import MessageEvent
    event = MessageEvent(text="/new", source=manual[1])
    store, key = runner.session_store, entry.session_key
    assert not store.set_manual_fallback(entry, "another", False)
    evict = Mock()
    monkeypatch.setattr(runner, "_evict_cached_agent", evict)
    with monkeypatch.context() as m:
        m.setattr(type(store._routing_persistence.routing), "replace_routing_entries", Mock(side_effect=OSError()))
        reply = await runner._handle_reset_command(event)
        assert "failed" in reply.lower()
        evict.assert_not_called()
        assert reopen(store, key).metadata[KEY] == 0
    await runner._handle_reset_command(event)
    assert not store.set_manual_fallback(entry, entry.session_id, True)
    row = reopen(store, key)
    assert row.session_id != entry.session_id and KEY not in row.metadata


@pytest.mark.asyncio
async def test_idle_prune_preserves_selection(manual):
    runner, _, entry = manual
    assert "ON" in await send(manual, "/fallback on")
    entry.updated_at = datetime.now() - timedelta(days=200)
    assert runner.session_store.prune_old_entries(max_age_days=90) == 0
    assert reopen(runner.session_store, entry.session_key).metadata[KEY] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [{"api_mode": "bedrock_converse"}, {"api_mode": "codex_app_server"},
                                 {"base_url": "https://bad host.invalid"}, {"api_key": "${MISSING_SECRET}"},
                                 {"base_url": "https://user:password@example.invalid"}])
async def test_invalid_activation_does_not_spill_or_replace(manual, bad):
    get_hermes_home().joinpath("config.yaml").write_text(json.dumps({"fallback_providers": [{**ENTRY, **bad}]}))
    reply = await send(manual, "/fallback on")
    assert "/fallback off" in reply and KEY not in manual[2].metadata
    assert not any(token in reply for token in ("fixture-manual-key", "private-path", "password", "MISSING_SECRET"))


@pytest.mark.parametrize("manual_index, switched, evicted", [(0, True, True), (0, False, False), (None, True, False)])
def test_failed_turn_drift(manual, monkeypatch, manual_index, switched, evicted):
    runner, source, entry = manual
    evict = Mock()
    monkeypatch.setattr(runner, "_evict_cached_agent", evict)
    agent = SimpleNamespace(model="backup", _manual_fallback_index=manual_index, _provider_fallback_active=switched)
    ctx = SimpleNamespace(source=source, session_key=entry.session_key, agent_holder=[agent],
                          result_holder=[{"failed": True}])
    runner._run_agent_evict_on_fallback(ctx)
    if evicted:
        evict.assert_called_once_with(entry.session_key)
    else:
        evict.assert_not_called()


def test_reload_limits_tier_tail_and_drift(manual, monkeypatch):
    runner, source, entry = manual
    entry.metadata[KEY] = 0
    signatures = []
    monkeypatch.setattr(runner, "_refresh_fallback_model", Mock(side_effect=AssertionError("automatic refresh")))
    for limit in (32, 64, None):
        selected = dict(ENTRY, service_tier_override=" NORMAL ")
        if limit:
            selected["max_output_tokens"] = limit
        get_hermes_home().joinpath("config.yaml").write_text(json.dumps({"fallback_providers": [selected]}))
        model, runtime = runner._resolve_session_agent_runtime(source=source)
        route = runner._resolve_turn_agent_config("", model, runtime)
        assert turn_chain(runner, route) == []
        assert route["runtime"]["max_tokens"] == limit
        assert route["runtime"]["fallback_service_tier_override"] == "normal"
        signatures.append(runner._agent_config_signature(model, runtime, [], ""))
    assert len(set(signatures)) == 3
    evict = Mock()
    monkeypatch.setattr(runner, "_evict_cached_agent", evict)
    agent = SimpleNamespace(model=model, _manual_fallback_index=0, _provider_fallback_active=False)
    ctx = SimpleNamespace(source=source, session_key=entry.session_key, agent_holder=[agent], result_holder=[{}])
    runner._run_agent_evict_on_fallback(ctx)
    evict.assert_not_called()
    agent._provider_fallback_active = True
    runner._run_agent_evict_on_fallback(ctx)
    evict.assert_called_once_with(entry.session_key)


@pytest.mark.asyncio
async def test_two_profile_selection_and_restore(manual, monkeypatch, tmp_path):
    runner, source, _ = manual
    outer = get_hermes_home()
    monkeypatch.setattr(runner.config, "multiplex_profiles", True)
    from dataclasses import replace
    source = replace(source, profile="other")
    monkeypatch.setattr(runner, "_hm_admit_event", command_cases.pause._admission(source))
    other = outer / "profiles" / "other"
    other.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(runner, "_resolve_profile_home_for_source", lambda s: other)
    other.joinpath("config.yaml").write_text(json.dumps({"fallback_providers": [dict(ENTRY, model="secondary")]}))
    with runner._profile_scope_for_source(source):
        assert get_hermes_home() == other
    from gateway.platforms.event import MessageEvent
    assert "admin-only" in await send(manual, "/fallback on")
    key = runner._session_key_for_source(source)
    assert runner.session_store.lookup_by_session_key(key) is None
    assert "ON" in await runner._handle_fallback_command(MessageEvent(source=source, text="/fallback on"))
    assert runner.session_store.lookup_by_session_key(key).metadata[KEY] == 0
    assert runner._resolve_session_agent_runtime(source=source, session_key=key)[0] == "secondary"
    other.joinpath("config.yaml").write_text("{}")
    with pytest.raises(RuntimeError, match="/fallback off"):
        runner._resolve_session_agent_runtime(source=source)
    assert get_hermes_home() == outer


def test_independent_stale_writer_cannot_undo_new_session(manual):
    from gateway.session import SessionStore
    runner, _, entry = manual
    store = runner.session_store
    stale = SessionStore(store.sessions_dir, store.config)
    key = entry.session_key
    try:
        old = stale.lookup_by_session_key(key)
        assert old.session_id == entry.session_id
        fresh = store.reset_session(key)
        with pytest.raises(OSError):
            stale.set_manual_fallback(old, old.session_id, True)
        assert reopen(store, key).session_id == fresh.session_id
    finally:
        stale.close_all_db_handles()


@pytest.fixture
def switched_manual_route(manual):
    from dataclasses import replace
    from gateway.session import SessionStore
    from tests.fixtures.storage_seed import seed_session

    runner, source, departed = manual
    store = runner.session_store
    peer = store.get_or_create_session(replace(source, chat_id="43", user_id="43"))
    assert store.set_manual_fallback(departed, departed.session_id, True)
    seed_session(store._routing_persistence, "restore-target", "telegram", user_id="42")
    target = store.switch_session(departed.session_key, "restore-target",
                                  expected_session_id=departed.session_id, preserve_prompt_pin=False)
    assert target is not None and target.session_id == "restore-target" and KEY not in target.metadata
    other = SessionStore(store.sessions_dir, store.config)
    try:
        assert other.release_route(peer.session_key, peer.session_id)
        added = other.get_or_create_session(replace(source, chat_id="44", user_id="44"))
        yield store, departed, target, other, peer, added
    finally:
        other.close_all_db_handles()


@pytest.mark.parametrize("change", ["reset", "repoint", "metadata"])
def test_manual_rollback_rejects_newer_durable_route(switched_manual_route, change):
    from tests.fixtures.storage_seed import seed_session

    store, departed, target, other, _, _ = switched_manual_route
    key = target.session_key
    if change == "reset":
        fresh = other.reset_session(key)
    elif change == "repoint":
        seed_session(other._routing_persistence, "newer-target", "telegram", user_id="42")
        fresh = other.switch_session(key, "newer-target", preserve_prompt_pin=False)
    else:
        assert other.set_session_metadata(key, "newer", True)
        fresh = other.lookup_by_session_key(key)
    assert fresh is not None and fresh.session_id != departed.session_id
    routing = other._routing_persistence.routing
    before = routing.load_routing_entries(routing_scope=other._routing_scope())
    assert store.restore_route(departed, expected_session_id=target.session_id) is False
    assert routing.load_routing_entries(routing_scope=other._routing_scope()) == before
    assert store.lookup_by_session_key(key) is target and KEY not in target.metadata
    durable = reopen(store, key)
    assert durable is not None and durable.session_id == fresh.session_id and durable.metadata == fresh.metadata


def test_manual_rollback_restores_only_its_route(switched_manual_route):
    store, departed, target, other, peer, added = switched_manual_route
    assert store.restore_route(departed, expected_session_id=target.session_id) is True
    restored = reopen(store, target.session_key)
    assert restored is not None and restored.session_id == departed.session_id and restored.metadata[KEY] == 0
    assert reopen(store, peer.session_key) is None
    kept = reopen(store, added.session_key)
    assert kept is not None and kept.session_id == added.session_id
    rows = other._routing_persistence.routing.load_routing_entries(routing_scope=other._routing_scope())
    assert peer.session_key not in rows and json.loads(rows[added.session_key])["session_id"] == added.session_id


def test_manual_rollback_primary_failure_keeps_target(switched_manual_route, monkeypatch):
    store, departed, target, *_ = switched_manual_route
    with monkeypatch.context() as m:
        m.setattr(type(store._routing_persistence.routing), "replace_routing_entries",
                  Mock(side_effect=OSError("primary unavailable")))
        with pytest.raises(OSError, match="primary unavailable"):
            store.restore_route(departed, expected_session_id=target.session_id)
    assert store.lookup_by_session_key(target.session_key) is target and KEY not in target.metadata
    durable = reopen(store, target.session_key)
    assert durable is not None and durable.session_id == target.session_id and KEY not in durable.metadata


def test_atomic_topic_restore_and_conflict(manual):
    from dataclasses import replace
    runner, source, _ = manual
    store = runner.session_store
    db = store._routing_persistence
    source = replace(source, thread_id="7")
    old = store.get_or_create_session(source)
    key = old.session_key
    assert store.set_manual_fallback(old, old.session_id, True)
    db.routing.bind_topic(chat_id="42", user_id="42", thread_id="7", session_id=old.session_id, session_key=key)
    from tests.fixtures.storage_seed import seed_session
    for sid in ("occupied", "target"):
        seed_session(db, sid, "telegram", user_id="42")
    db.routing.bind_topic(chat_id="42", user_id="42", thread_id="8", session_id="occupied", session_key="other")
    with pytest.raises((ValueError, OSError)):
        store.restore_selected_topic(old, "occupied", "default", db)
    assert reopen(store, key).metadata[KEY] == 0
    assert db.routing.get_topic_binding(chat_id="42", thread_id="7").session_id == old.session_id
    fresh = store.restore_selected_topic(old, "target", "default", db)
    assert fresh.session_id == "target" and KEY not in fresh.metadata
    assert reopen(store, key).session_id == "target"
    assert db.routing.get_topic_binding(chat_id="42", thread_id="7").session_id == "target"


@pytest.mark.parametrize("bad", [
    {"provider": "custom:bad"},
    {"provider": "auto"},
    {"provider": "vertex", "base_url": "https://foreign.invalid/v1"},
    {"provider": "vertex", "api_mode": "bedrock_converse"},
    {"provider": "custom", "api_mode": "codex_app_server"},
    {"provider": "custom", "base_url": "https://bad_name.invalid/v1"},
    {"provider": "custom", "base_url": "https://example.invalid:/v1"},
    {"provider": "custom", "api_key": 123},
])
def test_invalid_declarations_stop_before_credential_resolution(manual, monkeypatch, bad):
    from gateway import run_manual_fallback as mf
    probe = Mock(side_effect=RuntimeError("private-sentinel"))
    monkeypatch.setattr(mf, "resolve_runtime_provider", probe)
    config = {"custom_providers": [dict(name="bad", base_url="https://bad host.invalid/v1")]}
    config["fallback_providers"] = [dict(bad, model="fixture")]
    get_hermes_home().joinpath("config.yaml").write_text(json.dumps(config))
    runner, source, entry = manual
    entry.metadata[KEY] = 0
    with pytest.raises(mf.ManualFallbackUnavailable, match="/fallback off"):
        runner._resolve_session_agent_runtime(source=source)
    probe.assert_not_called()


def test_stale_manual_reset_cannot_replace_the_new_route(manual):
    from gateway.session import SessionStore
    runner, _, entry = manual
    store = runner.session_store
    assert store.set_manual_fallback(entry, entry.session_id, True)
    stale = SessionStore(store.sessions_dir, store.config)
    key = entry.session_key
    try:
        old = stale.lookup_by_session_key(key)
        fresh = store.reset_session(key)
        assert old is not None and fresh is not None
        with pytest.raises(OSError):
            stale.reset_session(key, expected_entry=(old, old.session_id))
        assert reopen(store, key).session_id == fresh.session_id
    finally:
        stale.close_all_db_handles()


def test_manual_selection_retains_another_account_on_the_same_route(manual):
    runner, source, entry = manual
    entry.metadata[KEY] = 0
    second = dict(ENTRY, api_key="fixture-backup-account")
    path = get_hermes_home() / "config.yaml"
    path.write_text(json.dumps({"fallback_providers": [ENTRY, second]}))
    model, runtime = runner._resolve_session_agent_runtime(source=source)
    route = runner._resolve_turn_agent_config("", model, runtime)
    assert turn_chain(runner, route) == [second]


def test_explicit_selected_account_is_not_retried_via_default_url(manual):
    runner, source, entry = manual
    entry.metadata[KEY] = 0
    account = dict(name="selected", base_url=ENTRY["base_url"], api_key=ENTRY["api_key"])
    alias = dict(provider="custom:selected", model="fixture", api_key=ENTRY["api_key"])
    selected = dict(alias, base_url=account["base_url"])
    second = dict(selected, api_key="fixture-backup-account")
    path = get_hermes_home() / "config.yaml"
    path.write_text(json.dumps({"custom_providers": [account], "fallback_providers": [selected, second, alias]}))
    model, runtime = runner._resolve_session_agent_runtime(source=source)
    assert turn_chain(runner, runner._resolve_turn_agent_config("", model, runtime)) == [second]


def test_named_backup_account_is_only_tried_once(manual):
    runner, source, entry = manual
    entry.metadata[KEY] = 0
    account = dict(name="selected", base_url=ENTRY["base_url"], api_key=ENTRY["api_key"])
    selected = dict(provider="custom:selected", model="fixture", api_key=ENTRY["api_key"])
    second = dict(selected, api_key="fixture-backup-account")
    duplicate = dict(second, base_url=account["base_url"])
    path = get_hermes_home() / "config.yaml"
    path.write_text(json.dumps({"custom_providers": [account], "fallback_providers": [selected, second, duplicate]}))
    model, runtime = runner._resolve_session_agent_runtime(source=source)
    assert turn_chain(runner, runner._resolve_turn_agent_config("", model, runtime)) == [second]


def test_named_alias_not_retried_and_empty_tail_stays_empty(manual):
    runner, source, entry = manual
    entry.metadata[KEY] = 0
    account = dict(name="selected", base_url=ENTRY["base_url"], api_key=ENTRY["api_key"])
    selected = dict(provider="custom:selected", model="fixture")
    path = get_hermes_home() / "config.yaml"
    for tail in ([dict(ENTRY, model="next")], []):
        path.write_text(json.dumps({"custom_providers": [account], "fallback_providers": [selected, *tail],
                                    "fallback_model": dict(selected, base_url=account["base_url"])}))
        model, runtime = runner._resolve_session_agent_runtime(source=source)
        route = runner._resolve_turn_agent_config("", model, runtime)
        assert turn_chain(runner, route) == tail


def test_manual_diagnostic_removes_preexisting_endpoint_even_if_other_fields_match(manual):
    runner, _, entry = manual
    db = runner.session_store._routing_persistence
    from persistence.conversation.sessions import ReplaceSessionConfig
    sid = entry.session_id
    agent = SimpleNamespace(provider="custom", requested_provider="custom:shared", model="fixture",
                            api_mode="chat_completions", base_url=ENTRY["base_url"], _manual_fallback_index=0)
    runner._sync_session_model_from_agent(sid, agent)
    row = db.sessions.get(sid)
    assert row.model == agent.model
    cfg = dict(row.model_config)
    cfg["gateway_runtime"]["base_url"] = ENTRY["base_url"]
    db.sessions.replace_session_config(sid, ReplaceSessionConfig(model_config=cfg, model=agent.model))
    runner._sync_session_model_from_agent(sid, agent)
    current = db.sessions.get(sid).model_config["gateway_runtime"]
    assert "base_url" not in current and "private-path" not in str(current)


def test_warm_selected_agent_updates_tail_and_refuses_broken_selection(manual, monkeypatch):
    from gateway.run_turn_runner import TurnRunner
    from gateway.run_manual_fallback import ManualFallbackUnavailable
    runner, source, entry = manual
    entry.metadata[KEY] = 0
    path = get_hermes_home() / "config.yaml"
    ctx = SimpleNamespace(session_key=entry.session_key, session_id=entry.session_id, source=source,
                          _interrupt_depth=0, user_config={}, enabled_toolsets=[], interim_assistant_messages_enabled=False)
    from typing import cast
    from gateway.turn_context import TurnContext
    turn = TurnRunner(runner, cast(TurnContext, ctx))
    agent = SimpleNamespace(model=ENTRY["model"], api_mode="chat_completions", _fallback_activated=False,
                            context_compressor=SimpleNamespace(threshold_tokens=10000), _manual_fallback_index=0)
    build = Mock(return_value=agent)
    monkeypatch.setattr(turn, "_build_fresh_agent", build)
    monkeypatch.setattr(runner, "_refresh_fallback_model", Mock(side_effect=AssertionError("normal refresh")))

    def acquire():
        model, raw = runner._resolve_session_agent_runtime(source=source)
        route = runner._resolve_turn_agent_config("", model, raw)
        return turn._resolve_turn_agent(route, "telegram", "", 10, None, {})

    assert acquire() == (agent, False)
    tail = dict(ENTRY, model="secondary")
    path.write_text(json.dumps({"fallback_providers": [ENTRY, tail]}))
    assert acquire() == (agent, True)
    assert agent._fallback_chain == [tail]
    path.write_text(json.dumps({"fallback_providers": [ENTRY]}))
    assert acquire() == (agent, True)
    assert agent._fallback_chain == []
    path.write_text("bad: [")
    with pytest.raises(ManualFallbackUnavailable):
        acquire()
    build.assert_called_once()
    agent._fallback_activated = agent._provider_fallback_active = True
    ctx.agent_holder, ctx.result_holder = [agent], [{}]
    runner._run_agent_evict_on_fallback(ctx)
    assert entry.session_key not in runner._agent_cache
