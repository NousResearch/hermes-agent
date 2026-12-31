from persistence_assembly import open_persistence, profile_scope
"""Tests for gateway /status behavior and token persistence."""

import asyncio
from datetime import datetime
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import (
    AsyncSessionStore,
    SessionEntry,
    SessionSource,
    SessionStore,
    build_session_key,
)
from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
from terminal_backends.process_registry import ProcessSession, process_registry
from tests.fixtures.storage_seed import seed_session


def _make_source(platform: Platform = Platform.TELEGRAM) -> SessionSource:
    return SessionSource(
        platform=platform,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


def _make_event(text: str, *, platform: Platform = Platform.TELEGRAM) -> MessageEvent:
    return MessageEvent(
        text=text,
        source=_make_source(platform),
        message_id="m1",
    )


def _row(**fields):
    """A session record as the storage interface returns it; fields /status reads and the test omits are None."""
    columns = ("model", "billing_provider", "billing_base_url", "title", "input_tokens", "output_tokens",
               "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
    return SimpleNamespace(**{**dict.fromkeys(columns), **fields})


def _route(model, billing_provider, billing_base_url=None):
    """A recent-route usage row as the storage interface returns it."""
    return SimpleNamespace(route=SimpleNamespace(model=model, billing_provider=billing_provider,
                                                 billing_base_url=billing_base_url, billing_mode=None),
                           api_call_count=0)


def _make_runner(session_entry: SessionEntry, *, platform: Platform = Platform.TELEGRAM):
    from gateway.run import GatewayRunner

    class _Runner(GatewayRunner):
        persistence = None  # the storage interface handle the test gives the runner

    runner = object.__new__(_Runner)
    runner.config = GatewayConfig(
        platforms={platform: PlatformConfig(enabled=True, token="***")}
    )
    adapter = MagicMock()
    adapter.send = AsyncMock()
    runner.adapters = {platform: adapter}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = True
    runner.session_store.append_to_transcript = MagicMock()
    runner.session_store.rewrite_transcript = MagicMock()
    runner.session_store.update_session = MagicMock()
    runner._running_agents = {}
    runner._pending_messages = {}
    runner._session_db = MagicMock()
    runner.persistence = MagicMock()
    runner.persistence.aio.sessions.get_title = AsyncMock(return_value=None)
    runner.persistence.aio.usage.recent_route = AsyncMock(return_value=None)
    # Default: no DB row → /status reports 0 tokens.  Tests that exercise
    # the populated path override this.
    runner.persistence.aio.sessions.get = AsyncMock(return_value=None)
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._agent_cache = {}
    runner._agent_cache_lock = MagicMock()
    runner._show_reasoning = False
    runner._is_user_authorized = lambda _source: True
    runner._set_session_env = lambda _context: None
    runner._should_send_voice_reply = lambda *_args, **_kwargs: False
    runner._send_voice_reply = AsyncMock()
    runner._emit_gateway_run_progress = AsyncMock()
    return runner


@pytest.mark.asyncio
async def test_status_command_reads_token_totals_from_session_db():
    """Regression test for #17158: /status must source token totals from the
    SQLite store (where run_agent.py persists them) and sum all component
    counts, not from SessionEntry (which the agent never writes)."""
    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        total_tokens=0,  # SessionEntry never gets written to — always 0.
    )
    runner = _make_runner(session_entry)
    runner.persistence.aio.sessions.get.return_value = _row(
        input_tokens=1000,
        output_tokens=250,
        cache_read_tokens=500,
        cache_write_tokens=100,
        reasoning_tokens=50,
    )

    result = await runner._handle_message(_make_event("/status"))

    # 1000 + 250 + 500 + 100 + 50 = 1,900
    assert "**Lifetime tokens billed:** 1,900" in result


@pytest.mark.asyncio
async def test_status_command_includes_live_agent_model_and_context():
    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        total_tokens=0,
    )
    runner = _make_runner(session_entry)
    runner.persistence.aio.sessions.get.return_value = _row(
        input_tokens=1000,
        output_tokens=250,
        cache_read_tokens=0,
        cache_write_tokens=0,
        reasoning_tokens=0,
        model="openai/gpt-test",
    )
    running_agent = SimpleNamespace(
        model="openai/gpt-test",
        provider="openai",
        context_compressor=_engine(12_345, 100_000),
        interrupt=MagicMock(),
    )
    runner._running_agents[build_session_key(_make_source())] = running_agent

    result = await runner._handle_message(_make_event("/status"))

    assert "**Model:** `openai/gpt-test` (openai)" in result
    assert "**Context:** 12,345 / 100,000 (12%)" in result
    assert "**Lifetime tokens billed:** 1,250" in result


@pytest.mark.asyncio
async def test_status_command_uses_most_recent_persisted_model_route(tmp_path):
    """Persisted status uses the latest coherent route, not the lifetime-dominant route."""
    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner = _make_runner(session_entry)
    runner.persistence = db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "sess-1", "telegram", model="z-ai/glm-5.2")
        db.usage.queue_usage("sess-1", UsageDelta(
            tokens=TokenCounts(input_tokens=480),
            api_call_count=48,
            route=BillingRoute(model="z-ai/glm-5.2", billing_provider="nvidia",
                               billing_base_url="https://integrate.api.nvidia.com/v1/"),
        ))
        db.usage.queue_usage("sess-1", UsageDelta(
            tokens=TokenCounts(input_tokens=60),
            api_call_count=6,
            route=BillingRoute(model="upstage/solar-pro4:free", billing_provider="nous",
                               billing_base_url="https://inference-api.nousresearch.com/v1/"),
        ))
        db.usage.flush_usage()
        # Reproduce the inconsistent legacy summary observed in #87227.
        db.sessions.update_model("sess-1", "z-ai/glm-5.2")
        db.usage.set_billing_route(
            "sess-1",
            provider="nous",
            base_url="https://inference-api.nousresearch.com/v1/",
        )

        result = await runner._handle_message(_make_event("/status"))

        assert "**Model:** `upstage/solar-pro4:free` (nous)" in result
        assert "**Model:** `z-ai/glm-5.2` (nvidia)" not in result
    finally:
        db.close()


@pytest.mark.asyncio
async def test_status_command_prefers_rehydrated_session_model_override(tmp_path):
    """A committed /model switch is current before the selected model records usage."""
    source = _make_source()
    store = SessionStore(sessions_dir=tmp_path / "sessions", config=GatewayConfig())
    session_entry = store.get_or_create_session(source)
    runner = _make_runner(session_entry)
    runner.session_store = store
    runner._async_session_store = AsyncSessionStore(store)
    runner.persistence = db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, session_entry.session_id, "telegram", model="model-a")
        db.usage.queue_usage(session_entry.session_id, UsageDelta(
            tokens=TokenCounts(input_tokens=480),
            api_call_count=48,
            route=BillingRoute(model="model-a", billing_provider="provider-a"),
        ))
        db.usage.flush_usage()
        result = SimpleNamespace(
            new_model="model-b",
            target_provider="provider-b",
            provider_label="Provider B",
            api_key="secret",
            base_url="https://b.example/v1",
            api_mode=None,
            request_overrides={},
            runtime_capabilities={},
            alias_endpoint_applied=False,
        )
        switch_ctx = SimpleNamespace(
            session_key=session_entry.session_key,
            current_model="model-a",
            persist_global=False,
            restore_snapshot=None,
        )
        await runner._record_model_switch(
            result, switch_ctx, source=source, one_turn=False, picker=False
        )
        # Simulate a restart: /status must lazily recover the durable override.
        runner._session_state(session_entry.session_key).conversation.model_override = None

        status = await runner._handle_message(_make_event("/status"))

        assert "**Model:** `model-b` (provider-b)" in status
        assert "**Model:** `model-a` (provider-a)" not in status
    finally:
        db.close()


def _runner_with_session_override(override: dict, *, last_prompt_tokens: int):
    """Runner whose session has a committed /model override but no resident agent (no compressor)."""
    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    session_entry.last_prompt_tokens = last_prompt_tokens
    runner = _make_runner(session_entry)
    runner._session_state(session_entry.session_key).conversation.model_override = override
    return runner


@pytest.mark.asyncio
async def test_status_reads_policy_usage_under_the_source_profile_off_the_loop(monkeypatch, tmp_path):
    """A provider whose ``account_usage_policy()`` sets ``show_in_status`` is read inside the worker
    thread under the source's profile (its plugin + login), never on the event loop."""
    from threading import get_ident
    from hermes_constants import get_hermes_home

    runner = _runner_with_session_override(
        {"model": "pooled-test", "provider": "acme-pooled"}, last_prompt_tokens=0,
    )
    runner.config.multiplex_profiles = True
    runner._resolve_route_context = AsyncMock(return_value=None)
    runner._status_egress_lines = lambda source: []
    event = _make_event("/status")
    loop_thread = get_ident()

    def resolve(source):
        assert source is event.source and get_ident() != loop_thread
        return tmp_path

    def section(provider):
        assert get_ident() != loop_thread and get_hermes_home() == tmp_path
        return ["", f"{provider} pooled allowance"]

    runner._resolve_profile_home_for_source = resolve
    monkeypatch.setattr("hermes_cli.status_report.account_usage_status_lines", section)
    assert "acme-pooled pooled allowance" in await runner._handle_status_command(event)

    def broken(provider):
        raise RuntimeError("provider down")

    monkeypatch.setattr("hermes_cli.status_report.account_usage_status_lines", broken)
    assert "pooled allowance" not in await runner._handle_status_command(event)


@pytest.mark.asyncio
async def test_status_command_resolves_window_of_session_only_model_switch():
    """After a session-only /model switch with no turn yet, /status must show used / window for the
    switched-to route (looked up against THAT route's endpoint, and never the default route's
    ``model.context_length`` pin) instead of the occupancy-only line (#111436)."""
    override = {"model": "kimi-k3", "provider": "kimi-coding",
                "base_url": "https://api.kimi.com/coding", "api_key": "sk-override"}
    runner = _runner_with_session_override(override, last_prompt_tokens=79_455)
    config = {"model": {"default": "default-model", "provider": "openrouter", "context_length": 80_000}}

    with patch("gateway.run._load_gateway_config", return_value=config), patch(
        "gateway.run._resolve_runtime_agent_kwargs"
    ) as default_runtime, patch(
        "agent.model_metadata.get_model_context_length", return_value=1_048_576
    ) as lookup:
        result = await runner._handle_message(_make_event("/status"))

    assert "**Model:** `kimi-k3` (kimi-coding)" in result
    assert "**Context:** 79,455 / 1,048,576 (8%)" in result
    assert "80,000" not in result
    default_runtime.assert_not_called()
    kwargs = lookup.call_args.kwargs
    assert (kwargs["base_url"], kwargs["api_key"], kwargs["provider"]) == (
        override["base_url"], override["api_key"], "kimi-coding")
    assert kwargs["config_context_length"] is None


@pytest.mark.asyncio
async def test_status_command_keeps_occupancy_only_for_unknown_model_window():
    """A model the resolver cannot size falls to DEFAULT_FALLBACK_CONTEXT; /status must not present
    that invented number as the window (a catalog-listed model of the same size still counts)."""
    from agent.context_default_record import mark_context_defaulted, records_context_defaults
    from agent.model_metadata import DEFAULT_FALLBACK_CONTEXT

    @records_context_defaults  # the resolver records that it defaulted; a catalog 256K below does not
    def _unsized(model, base_url="", **_kwargs):
        mark_context_defaulted()
        return DEFAULT_FALLBACK_CONTEXT

    runner = _runner_with_session_override(
        {"model": "proxy-mystery-model", "provider": "custom:proxy", "base_url": "http://127.0.0.1:1/v1"},
        last_prompt_tokens=4_321,
    )
    with patch("gateway.run._load_gateway_config", return_value={}), patch(
        "agent.model_metadata.get_model_context_length", _unsized
    ):
        result = await runner._handle_message(_make_event("/status"))
    assert "**Context:** ~4,321 tokens" in result
    assert f"{DEFAULT_FALLBACK_CONTEXT:,}" not in result

    runner = _runner_with_session_override(
        {"model": "grok-4", "provider": "xai", "base_url": ""}, last_prompt_tokens=4_321)
    # No real credential resolution inside the bounded lookup: a slow host must not hide the window.
    with patch("gateway.run._load_gateway_config", return_value={}), patch(
        "gateway.run._resolve_runtime_agent_kwargs", return_value={}
    ), patch(
        "agent.model_metadata.get_model_context_length", return_value=DEFAULT_FALLBACK_CONTEXT
    ):
        result = await runner._handle_message(_make_event("/status"))
    assert f"**Context:** 4,321 / {DEFAULT_FALLBACK_CONTEXT:,} (2%)" in result


@pytest.mark.asyncio
async def test_status_command_default_route_keeps_runtime_endpoint_and_context_pin():
    """No /model switch and no resident agent (first /status after a restart): when the winning
    persisted route or session row carries no endpoint of its own, the window must
    be resolved against the default runtime route (custom base_url + key, ``model.context_length``
    pin intact) exactly as /context does, not against an empty endpoint that drops the pin."""
    config = {"model": {"default": "my-local-model", "provider": "custom",
                        "base_url": "http://127.0.0.1:1/v1", "context_length": 32_768}}
    runtime = {"model": "my-local-model", "provider": "custom",
               "base_url": "http://127.0.0.1:1/v1", "api_key": "local-key"}
    route = {"model": "my-local-model", "billing_provider": "custom"}
    for persisted_route, session_row in ((route, None), ({}, dict(route))):
        session_entry = SessionEntry(
            session_key=build_session_key(_make_source()),
            session_id="sess-1",
            created_at=datetime.now(),
            updated_at=datetime.now(),
            platform=Platform.TELEGRAM,
            chat_type="dm",
        )
        session_entry.last_prompt_tokens = 9_000
        runner = _make_runner(session_entry)
        runner.persistence.aio.sessions.get.return_value = _row(**session_row) if session_row else None
        runner.persistence.aio.usage.recent_route.return_value = _route(**persisted_route) if persisted_route else None

        with patch("gateway.run._load_gateway_config", return_value=config), patch(
            "gateway.run._resolve_runtime_agent_kwargs", return_value=runtime
        ) as default_runtime, patch(
            "agent.model_metadata.get_model_context_length",
            side_effect=lambda _model, **kw: kw["config_context_length"] or 8_192,
        ) as lookup:
            result = await runner._handle_message(_make_event("/status"))

        assert "**Model:** `my-local-model` (custom)" in result
        assert "**Context:** 9,000 / 32,768 (27%)" in result
        default_runtime.assert_called_once()
        kwargs = lookup.call_args.kwargs
        assert (kwargs["base_url"], kwargs["api_key"], kwargs["config_context_length"]) == (
            runtime["base_url"], runtime["api_key"], 32_768)


@pytest.mark.asyncio
@pytest.mark.parametrize("route_source", ["recent_usage", "session_row"])
async def test_status_command_preserves_persisted_endpoint_in_source_profile(
    tmp_path, monkeypatch, route_source,
):
    """A persisted endpoint must keep its own capacity and never receive the default route's key."""
    from hermes_constants import get_hermes_home

    root = tmp_path / ".hermes"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    endpoint_a, endpoint_b = "https://a.example/v1", "https://b.example/v1"
    default_runtime = MagicMock(return_value={
        "provider": "custom:proxy", "base_url": endpoint_a, "api_key": "key-only-for-a",
    })
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", default_runtime)
    monkeypatch.setattr("hermes_cli.auth.resolve_provider", lambda *_: "custom:proxy")
    lookup = MagicMock(side_effect=lambda _model, **kw: kw["config_context_length"] or 8_192)
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lookup)

    # Real profile/config readers must still resolve current and legacy provider pins.
    for i, (profile, capacity) in enumerate((("current", 65_536), ("legacy", 98_304), ("current", 65_536))):
        home = root / "profiles" / profile
        home.mkdir(parents=True, exist_ok=True)
        config: dict = {"model": {"default": "proxy-model", "provider": "custom:proxy",
                                  "base_url": endpoint_a, "context_length": 32_768}}
        if profile == "current":
            config["providers"] = {"proxy": {"api": endpoint_b, "context_length": capacity}}
        else:
            config["custom_providers"] = [
                {"name": "proxy", "base_url": endpoint_b, "context_length": capacity}]
        (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        event = _make_event("/status")
        event.source.profile = profile
        session_id = f"sess-{profile}-{i}"
        entry = SessionEntry(
            session_key=build_session_key(event.source), session_id=session_id,
            created_at=datetime.now(), updated_at=datetime.now(),
            platform=Platform.TELEGRAM, chat_type="dm", last_prompt_tokens=9_000,
        )
        runner = _make_runner(entry)
        runner.config.multiplex_profiles = True
        runner.persistence = db = open_persistence(profile_scope(home=home))
        try:
            seed_session(db, session_id, "telegram", model="proxy-model")
            if route_source == "recent_usage":
                db.usage.queue_usage(session_id, UsageDelta(
                    tokens=TokenCounts(input_tokens=1_000), api_call_count=1,
                    route=BillingRoute(model="proxy-model", billing_provider="custom:proxy",
                                       billing_base_url=endpoint_b),
                ))
                db.usage.flush_usage()
                recent = db.usage.recent_route(session_id)
                assert recent is not None and recent.route.billing_base_url == endpoint_b
                # The older session summary must not replace the winning usage endpoint.
                db.usage.set_billing_route(session_id, provider="custom:proxy", base_url=endpoint_a)
            else:
                db.usage.set_billing_route(session_id, provider="custom:proxy", base_url=endpoint_b)
                assert db.usage.recent_route(session_id) is None
                assert db.sessions.get(session_id).billing_base_url == endpoint_b

            result = await runner._handle_status_command(event)

            assert "**Model:** `proxy-model` (custom:proxy)" in result
            assert f"/ {capacity:,} (" in result
            assert "32,768" not in result
            kwargs = lookup.call_args.kwargs
            assert (kwargs["base_url"], kwargs["api_key"], kwargs["provider"]) == (
                endpoint_b, "", "custom:proxy")
            assert kwargs["config_context_length"] == capacity
            assert get_hermes_home() == root
        finally:
            db.close()


@pytest.mark.asyncio
async def test_status_command_default_replacement_drops_stale_recorded_endpoint():
    """A recorded route replaced by the chat's default must not keep the old route's endpoint:
    the window is looked up on the default runtime route (its key and context pin), never on the
    stale endpoint without credentials."""
    config = {"model": {"default": "my-local-model", "provider": "custom",
                        "base_url": "http://127.0.0.1:1/v1", "context_length": 32_768}}
    runtime = {"model": "my-local-model", "provider": "custom",
               "base_url": "http://127.0.0.1:1/v1", "api_key": "local-key"}
    stale = {"model": "old-model", "billing_provider": "old-provider",
             "billing_base_url": "https://old.example/v1"}
    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    session_entry.last_prompt_tokens = 9_000
    runner = _make_runner(session_entry)
    runner.persistence.aio.sessions.get.return_value = _row(**stale)
    runner.persistence.aio.usage.recent_route.return_value = _route(**stale)
    runner.session_store.get_model_override.return_value = None  # no /model pin: the default runs next

    with patch("gateway.run._load_gateway_config", return_value=config), patch(
        "gateway.run._resolve_runtime_agent_kwargs", return_value=runtime
    ), patch(
        "agent.model_metadata.get_model_context_length",
        side_effect=lambda _model, **kw: kw["config_context_length"] or 8_192,
    ) as lookup:
        result = await runner._handle_message(_make_event("/status"))

    assert "**Model:** `my-local-model` (custom)" in result
    assert "**Context:** 9,000 / 32,768 (27%)" in result
    kwargs = lookup.call_args.kwargs
    assert (kwargs["base_url"], kwargs["api_key"], kwargs["config_context_length"]) == (
        runtime["base_url"], runtime["api_key"], 32_768)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, capacity", [
    pytest.param("timeout", None, id="timeout"),
    pytest.param("cancel", None, id="cancellation"),
    pytest.param("return", True, id="boolean"),
    pytest.param("return", "65536", id="numeric-string"),
    pytest.param("return", 65_536.5, id="float"),
    pytest.param("return", -1, id="negative"),
    pytest.param("return", 0, id="zero"),
    pytest.param("return", None, id="missing"),
    pytest.param("return", 65_536, id="positive-integer"),
])
async def test_status_command_optional_context_preserves_response(monkeypatch, outcome, capacity):
    """Optional metadata cannot stall /status or turn invalid capacity into a fake limit."""
    runner = _runner_with_session_override(
        {"model": "proxy-model", "provider": "custom:proxy", "base_url": "https://b.example/v1"},
        last_prompt_tokens=4_321,
    )
    runner.persistence.aio.sessions.get.return_value = _row(input_tokens=1_000, output_tokens=250)
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda *_a, **_k: {})
    monkeypatch.setattr("hermes_cli.auth.resolve_provider", lambda *_: "custom:proxy")
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    loop = asyncio.get_running_loop()

    def metadata_lookup(*_args, **_kwargs):
        loop.call_soon_threadsafe(started.set)
        try:
            if outcome in {"timeout", "cancel"}:
                release.wait(10)
            return capacity
        finally:
            finished.set()

    monkeypatch.setattr("agent.model_metadata.get_model_context_length", metadata_lookup)
    deadlines = []

    async def observe_deadline(awaitable, timeout):
        deadlines.append(timeout)
        return await asyncio.wait_for(awaitable, timeout=timeout)

    # Observe only this module's time boundary; the real resolver, worker and cancellation run.
    monkeypatch.setattr("gateway.slash_commands_status.asyncio", SimpleNamespace(
        to_thread=asyncio.to_thread, wait_for=observe_deadline,
    ))
    task = asyncio.create_task(runner._handle_status_command(_make_event("/status")))
    try:
        await asyncio.wait_for(started.wait(), timeout=6)
        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return
        result = await asyncio.wait_for(task, timeout=6)
        if outcome == "timeout":
            assert deadlines == [3.0]
        assert "**Lifetime tokens billed:** 1,250" in result
        if type(capacity) is int and capacity > 0:
            assert f"4,321 / {capacity:,}" in result
        else:
            assert "**Context:** ~4,321 tokens" in result
            assert "4,321 /" not in result
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert await asyncio.to_thread(finished.wait, 6)


@pytest.mark.asyncio
async def test_agents_command_reports_active_agents_and_processes(monkeypatch):
    session_key = build_session_key(_make_source())
    session_entry = SessionEntry(
        session_key=session_key,
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
        total_tokens=0,
    )
    runner = _make_runner(session_entry)
    running_agent = SimpleNamespace(
        session_id="sess-running",
        model="openrouter/test-model",
        interrupt=MagicMock(),
        get_activity_summary=lambda: {"seconds_since_activity": 0},
    )
    runner._running_agents[session_key] = running_agent
    runner._session_state(session_key).turn.started_ts = time.time() - 8
    runner._background_tasks = set()

    process = ProcessSession(id="proc-1", command="sleep 30", session_key=session_key, started_at=time.time() - 17)
    monkeypatch.setattr(process_registry, "_running", {"proc-1": process})
    monkeypatch.setattr(process_registry, "_refresh_detached_session", lambda session: session)
    monkeypatch.setattr(process_registry, "_reconcile_local_exit", lambda session: None)

    result = await runner._handle_message(_make_event("/agents"))

    assert "**Active agents:** 1" in result
    assert "**Running background processes:** 1" in result
    assert "proc-1" in result
    running_agent.interrupt.assert_not_called()


@pytest.mark.asyncio
async def test_first_run_slack_home_channel_onboarding_uses_parent_command(monkeypatch):
    import gateway.run as gateway_run

    session_entry = SessionEntry(
        session_key=build_session_key(_make_source(Platform.SLACK)),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.SLACK,
        chat_type="dm",
    )
    runner = _make_runner(session_entry, platform=Platform.SLACK)
    runner.session_store.load_transcript.return_value = []
    runner.session_store.has_any_sessions.return_value = False
    runner._run_agent = AsyncMock(
        return_value={
            "final_response": "ok",
            "messages": [],
            "tools": [],
            "history_offset": 0,
            "last_prompt_tokens": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "model": "openai/test-model",
        }
    )

    monkeypatch.delenv("SLACK_HOME_CHANNEL", raising=False)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    monkeypatch.setattr(
        "agent.model_metadata.get_model_context_length",
        lambda *_args, **_kwargs: 100000,
    )

    result = await runner._handle_message(_make_event("hello", platform=Platform.SLACK))

    assert result == "ok"
    runner.adapters[Platform.SLACK].send.assert_awaited_once()
    onboarding = runner.adapters[Platform.SLACK].send.await_args.args[1]
    assert "/hermes sethome" in onboarding
    assert "Type /sethome" not in onboarding


@pytest.mark.asyncio
async def test_handle_message_stale_result_keeps_newer_generation_callback(monkeypatch):
    import gateway.run as gateway_run

    class _Adapter:
        def __init__(self):
            self._post_delivery_callbacks = {}

        async def send(self, *args, **kwargs):
            return None

        def pop_post_delivery_callback(self, session_key, *, generation=None):
            entry = self._post_delivery_callbacks.get(session_key)
            if entry is None:
                return None
            if isinstance(entry, tuple):
                entry_generation, callback = entry
                if generation is not None and entry_generation != generation:
                    return None
                self._post_delivery_callbacks.pop(session_key, None)
                return callback
            if generation is not None:
                return None
            return self._post_delivery_callbacks.pop(session_key, None)

    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner = _make_runner(session_entry)
    runner.session_store.load_transcript.return_value = [{"role": "user", "content": "earlier"}]
    session_key = session_entry.session_key
    adapter = _Adapter()
    runner.adapters[Platform.TELEGRAM] = adapter

    async def _stale_result(**kwargs):
        # Simulate a newer run claiming the callback slot before the stale run unwinds.
        runner._session_state(session_key).persistent.run_generation = 2
        adapter._post_delivery_callbacks[session_key] = (2, lambda: None)
        return {
            "final_response": "late reply",
            "messages": [],
            "tools": [],
            "history_offset": 0,
            "last_prompt_tokens": 80,
            "input_tokens": 120,
            "output_tokens": 45,
            "model": "openai/test-model",
        }

    runner._run_agent = AsyncMock(side_effect=_stale_result)

    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "***"})
    monkeypatch.setattr(
        "agent.model_metadata.get_model_context_length",
        lambda *_args, **_kwargs: 100000,
    )

    result = await runner._handle_message(_make_event("hello"))

    assert result is None
    assert session_key in adapter._post_delivery_callbacks
    assert adapter._post_delivery_callbacks[session_key][0] == 2


@pytest.mark.asyncio
async def test_profile_command_reports_source_stamped_profile(monkeypatch, tmp_path):
    """On a multiplexed gateway, /profile reports the profile SERVING the
    source (source.profile — URL prefix / per-credential adapter / room map),
    not the multiplexer's active profile, which is always the default and
    made /profile answer "default" in every persona chat."""
    hermes_home = tmp_path / ".hermes"
    profile_home = hermes_home / "profiles" / "milo"
    profile_home.mkdir(parents=True)
    (profile_home / "config.yaml").write_text("{}\n")  # identity marker: a bare dir is not a profile

    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-1",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner = _make_runner(session_entry)
    runner.config.multiplex_profiles = True
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    event = _make_event("/profile")
    event.source.profile = "milo"

    result = await runner._handle_profile_command(event)

    assert "**Profile:** `milo`" in result
    # The reply renders display_hermes_home() for the routed profile, which abbreviates a home
    # under $HOME to ``~/…``; compare against the same rendering rather than the raw path.
    from gateway.run import _profile_runtime_scope
    from hermes_constants import display_hermes_home

    with _profile_runtime_scope(profile_home):
        expected_home = display_hermes_home()
    assert f"**Home:** `{expected_home}`" in result


# ── /context command tests ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_context_command_keeps_configured_window_without_resident_agent():
    """The no-agent fallback must not replace a custom-provider context pin."""
    model = "unsloth/Qwen3.8-27B-GGUF:Q8_0"
    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-context-pin",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    session_entry.last_prompt_tokens = 66_570
    runner = _make_runner(session_entry)
    runner.persistence.aio.sessions.get.return_value = _row(model=model)

    config = {
        "model": {
            "default": model,
            "provider": "custom-local-qwen",
            "context_length": 262_144,
        },
        "custom_providers": [
            {
                "name": "custom-local-qwen",
                "base_url": "http://127.0.0.1:8080/v1",
                "models": {},
            }
        ],
    }
    runtime = {
        "provider": "custom-local-qwen",
        "base_url": "http://127.0.0.1:8080/v1",
        "api_key": "",
    }

    with patch("gateway.run._load_gateway_config", return_value=config), patch(
        "gateway.run._resolve_runtime_agent_kwargs", return_value=runtime
    ), patch(
        "hermes_cli.config.get_compatible_custom_providers",
        return_value=config["custom_providers"],
    ), patch(
        "agent.model_metadata.get_model_context_length",
        side_effect=lambda *args, **kwargs: kwargs.get("config_context_length") or 131_072,
    ) as context_lookup:
        result = await runner._handle_context_command(_make_event("/context"))

    assert "Window: 262,144 tokens" in result
    assert "In use: 66,570 / 262,144 (25%)" in result
    assert "131,072" not in result
    assert context_lookup.call_count == 1
    assert context_lookup.call_args.kwargs["config_context_length"] == 262_144


def _engine(prompt_tokens: int, window: int, *, compressions: int = 0, savings: float = 0.0):
    """A real built-in engine with one provider reading: what /status, /usage and /context read through
    the typed ``ContextSnapshot``."""
    from agent.compaction.context_compressor import ContextCompressor
    engine = ContextCompressor(model="openai/gpt-test", config_context_length=window, quiet_mode=True)
    engine.update_from_response({"prompt_tokens": prompt_tokens, "completion_tokens": 0})
    engine.compression_count = compressions
    if savings:
        engine._last_compression_savings_pct = savings
    return engine


def _stub_agent(**overrides) -> SimpleNamespace:
    """Build a stub agent with the attributes _handle_context_command reads."""
    props = dict(
        model="openai/gpt-test",
        context_compressor=_engine(47_231, 200_000, compressions=2, savings=63.0),
        session_api_calls=47,
        session_input_tokens=410_000,
        session_output_tokens=38_000,
        session_reasoning_tokens=12_000,
        session_total_tokens=3_158_641,
        session_cache_read_tokens=2_900_000,
        session_cache_write_tokens=48_000,
    )
    props.update(overrides)
    return SimpleNamespace(**props)


@pytest.mark.asyncio
async def test_context_all_appends_expanded_listings():
    """/context all appends per-toolset and per-skill cost listings."""
    session_entry = SessionEntry(
        session_key=build_session_key(_make_source()),
        session_id="sess-6",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.TELEGRAM,
        chat_type="dm",
    )
    runner = _make_runner(session_entry)
    agent = _stub_agent()
    runner._running_agents[session_entry.session_key] = agent

    fake_payload = {
        "categories": [
            {"id": "skills", "label": "Skills", "tokens": 2_000},
        ],
        "context_max": 200_000,
        "context_percent": 24,
        "context_used": 47_231,
        "estimated_total": 2_000,
        "model": "openai/gpt-test",
    }
    fake_details = {
        "skills": [
            {"name": "hermes-agent", "index_tokens": 30, "skill_md_tokens": 2_500},
        ],
        "toolsets": [
            {"toolset": "terminal", "tool_count": 4, "schema_tokens": 5_100},
        ],
    }
    from unittest.mock import patch as _patch
    with _patch(
        "agent.compaction.ui.display.compute_session_context_breakdown",
        return_value=fake_payload,
    ), _patch(
        "agent.compaction.ui.display.compute_context_details",
        return_value=fake_details,
    ):
        result = await runner._handle_context_command(_make_event("/context all"))

    assert "Toolsets by schema cost" in result
    assert "terminal" in result and "5,100 tokens" in result
    assert "Skills by cost" in result
    assert "hermes-agent" in result
    # Expanded view drops the hint
    assert "Use /context all" not in result


def _context_entry(session_id: str, *, stored_prompt_tokens: int = 0) -> SessionEntry:
    entry = SessionEntry(session_key=build_session_key(_make_source()), session_id=session_id,
                         created_at=datetime.now(), updated_at=datetime.now(), platform=Platform.TELEGRAM,
                         chat_type="dm")
    entry.last_prompt_tokens = stored_prompt_tokens
    return entry


@pytest.mark.asyncio
async def test_context_full_view_reads_every_compaction_figure_off_the_snapshot():
    """The full view's trigger, its percent, the headroom to it, the count and the last savings are the
    engine's ``ContextSnapshot`` (the route plan the runtime compacts by), not raw ledger fields."""
    from agent.compaction.ui.display import context_snapshot
    runner = _make_runner(_context_entry("sess-snap"))
    agent = _stub_agent()
    snapshot = context_snapshot(agent)
    assert snapshot is not None and snapshot.threshold_tokens > snapshot.used_tokens == 47_231
    with patch.object(type(runner), "_resident_agent_for", lambda self, key: agent, create=True), \
            patch.object(type(runner), "_context_breakdown_block", lambda self, *a: [], create=True):
        result = await runner._handle_context_command(_make_event("/context"))

    assert f"In use: 47,231 / 200,000 ({snapshot.percent}%)" in result
    assert (f"Auto-compresses at: {snapshot.threshold_tokens:,} ({snapshot.threshold_percent * 100:.0f}%) "
            f"— {snapshot.headroom_tokens:,} to go") in result
    assert "Compressions this session: 2" in result
    assert "Last compression freed: 63% of context" in result


@pytest.mark.asyncio
async def test_surfaces_show_no_pre_compaction_figure_while_awaiting_the_first_reading():
    """Right after a compaction the engine's last reading priced the old prompt, and so did the figure the
    SessionStore kept. /status, /usage and /context must not show either as the current occupancy."""
    from gateway.slash_commands_status import _usage_agent_stats_lines
    stale = 181_234
    agent = _stub_agent(provider="openai", interrupt=MagicMock(), get_rate_limit_state=lambda: None)
    agent.context_compressor.update_from_response({"prompt_tokens": stale, "completion_tokens": 0})
    agent.context_compressor.awaiting_real_usage_after_compression = True  # what a committed compaction leaves
    runner = _make_runner(_context_entry("sess-await", stored_prompt_tokens=stale))
    runner._running_agents[build_session_key(_make_source())] = agent

    status = await runner._handle_message(_make_event("/status"))
    usage = "\n".join(_usage_agent_stats_lines(agent, include_rate_limits=False))
    with patch.object(type(runner), "_resident_agent_for", lambda self, key: agent, create=True), \
            patch.object(type(runner), "_context_breakdown_block", lambda self, *a: [], create=True):
        context = await runner._handle_context_command(_make_event("/context"))

    for text in (status, usage, context):
        assert f"{stale:,}" not in text
    assert "**Context:** 0 / 200,000 (0%)" in status
    assert "Context:" not in usage and "Compressions: 2" in usage
    assert "In use:" not in context
    # The live agent's details survive the compaction; only the gauge and the trigger headroom wait.
    assert "Compressions this session: 2" in context and "200,000" in context
    assert "Auto-compresses at" not in context and "Estimated context" not in context

    # The first real reading after the compaction is shown again everywhere.
    agent.context_compressor.update_from_response({"prompt_tokens": 61_000, "completion_tokens": 0})
    status = await runner._handle_message(_make_event("/status"))
    assert "**Context:** 61,000 / 200,000 (30%)" in status
    assert any("61,000 / 200,000 (30%)" in line for line in _usage_agent_stats_lines(agent, include_rate_limits=False))
