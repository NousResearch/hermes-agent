"""Credit notices belong to the route that produced them, not the agent's lifetime."""

from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock

from agent import credits_tracker
from agent.memory_provider import spawn_context_thread

import pytest

from agent.credits_tracker import CreditsState, new_credits_latch
from run_agent import AIAgent


@pytest.fixture
def agent(monkeypatch):
    a = AIAgent.__new__(AIAgent)
    a.provider = a.requested_provider = "nous"
    a.model = "paid-model"
    a.base_url = "https://inference-api.nousresearch.com/v1"
    a.api_key = "test-key"
    a.api_mode = "chat_completions"
    a.client = Mock()
    a._client_kwargs = {}
    a.context_compressor = None
    a._primary_runtime = {}
    a._fallback_chain = []
    a._credits_state = CreditsState(paid_access=False, captured_at=1)
    a._credits_session_start_micros = 0
    a._credits_latch = new_credits_latch()
    a._credits_notices_enabled_cache = True
    a.notice_callback = Mock()
    a.notice_clear_callback = Mock()
    monkeypatch.setattr(a, "_create_openai_client", Mock(return_value=Mock()))
    monkeypatch.setattr("hermes_cli.models_pricing.peek_cached_pricing", lambda *_: {"paid-model": {}})
    monkeypatch.setattr("agent.credits_tracker.is_free_tier_model", lambda *_: False)
    return a


def switch_to(a, provider="openai-codex"):
    a.switch_model(
        new_model="paid-model", new_provider=provider, api_key="test-key",
        base_url=("https://inference-api.nousresearch.com/v1" if provider == "nous"
                  else "https://chatgpt.com/backend-api/codex"),
        api_mode="chat_completions",
    )


def test_successful_switch_clears_only_this_agents_credit_notices(agent):
    agent._emit_credits_notices()
    assert agent.notice_callback.call_args.args[0].key == "credits.depleted"
    switch_to(agent)
    assert agent._credits_state is None
    assert agent._credits_session_start_micros is None
    assert not agent._credits_latch["active"]
    agent.notice_clear_callback.assert_called_once_with("credits.depleted")
    agent.notice_callback.reset_mock()
    agent._emit_credits_notices()
    agent.notice_callback.assert_not_called()


def test_failed_switch_keeps_valid_warning(agent):
    agent._emit_credits_notices()
    state = agent._credits_state
    agent._create_openai_client.side_effect = RuntimeError("client build failed")
    with pytest.raises(RuntimeError, match="client build failed"):
        switch_to(agent)
    assert agent.provider == "nous"
    assert agent._credits_state is state
    assert "credits.depleted" in agent._credits_latch["active"]
    agent.notice_clear_callback.assert_not_called()


@pytest.mark.parametrize("worker", ["seed", "pricing"])
@pytest.mark.parametrize("switch_back", [False, True])
def test_delayed_credit_worker_cannot_publish_after_route_switch(agent, monkeypatch, worker, switch_back):
    entered, release = Event(), Event()
    threads = []

    def spawn(target, **kwargs):
        thread = spawn_context_thread(target, **kwargs)
        threads.append(thread)
        return thread

    def warm():
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr("agent.memory_provider.spawn_context_thread", spawn)
    monkeypatch.setattr(credits_tracker, "_warm_nous_pricing_cache", warm)
    monkeypatch.setattr("hermes_cli.nous_account.get_nous_portal_account_info",
                        lambda **_: SimpleNamespace(paid_service_access=False))
    if worker == "seed":
        agent._credits_state = None
        assert credits_tracker.seed_credits_at_session_start(agent)
    else:
        monkeypatch.setattr("hermes_cli.models_pricing.peek_cached_pricing", lambda *_: {})
        monkeypatch.setattr("hermes_cli.models_pricing.pricing_fetch_suppressed", lambda *_: False)
        agent._emit_credits_notices()
    try:
        assert entered.wait(10)
        switch_to(agent)
        if switch_back:
            switch_to(agent, "nous")
        # An old rewarm must not evaluate a fresh route's state either.
        if worker == "pricing":
            agent._credits_state = CreditsState(paid_access=False, captured_at=1)
        agent.notice_callback.reset_mock()
    finally:
        release.set()
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()
    agent.notice_callback.assert_not_called()
    if worker == "seed":
        assert agent._credits_state is None


def test_fallback_and_snapshot_restore_drop_only_departed_route_credit_state(agent, monkeypatch):
    from agent.route_binding import RouteEntryClient, bind_route_entry, reinstall_runtime_snapshot

    switch_to(agent, "openai-codex")
    primary = agent._primary_runtime
    client = SimpleNamespace(base_url="https://inference-api.nousresearch.com/v1", api_key="test-key")
    monkeypatch.setattr("agent.route_binding.resolve_route_entry_client",
                        lambda *_: RouteEntryClient(client, "paid-model", True, "chat_completions"))
    assert bind_route_entry(agent, {}, "nous", "paid-model") is not None
    agent._credits_state = CreditsState(paid_access=False, captured_at=1)
    agent._emit_credits_notices()
    assert "credits.depleted" in agent._credits_latch["active"]
    agent.context_compressor = Mock()
    reinstall_runtime_snapshot(agent, primary)
    assert agent.provider == "openai-codex"
    assert agent._credits_state is None
    agent.notice_clear_callback.assert_called_once_with("credits.depleted")

    agent.context_compressor = None
    # A successful fallback away from Nous has the same cleanup contract.
    switch_to(agent, "nous")
    agent._credits_state = CreditsState(paid_access=False, captured_at=1)
    agent._emit_credits_notices()
    agent.notice_clear_callback.reset_mock()
    client.base_url = "https://chatgpt.com/backend-api/codex"
    assert bind_route_entry(agent, {}, "openai-codex", "paid-model") is not None
    assert agent._credits_state is None
    agent.notice_clear_callback.assert_called_once_with("credits.depleted")


@pytest.mark.parametrize("used_bp,key", [(9500, "credits.window.day"), (10000, "credits.window_limit")])
def test_route_change_clears_window_notices_without_suppressing_new_account_warning(agent, monkeypatch, used_bp, key):
    from agent.usage_gauges import WindowGauge

    monkeypatch.setattr(credits_tracker, "_seen_window_notices", {})
    agent.session_id = "window-switch-session"
    state = CreditsState(denominator_kind="usage_window", captured_at=1,
                         gauges=(WindowGauge("day", "all", "Daily", used_bp, 2_000_000_000_000),))
    agent._credits_state = state
    agent._emit_credits_notices()
    assert agent.notice_callback.call_args.args[0].key == key
    # Selecting the same account must not hide a genuine warning.
    switch_to(agent, "nous")
    agent.notice_clear_callback.assert_not_called()
    switch_to(agent)
    assert key in [c.args[0] for c in agent.notice_clear_callback.call_args_list]
    switch_to(agent, "nous")
    agent.notice_callback.reset_mock()
    agent._credits_state = state
    agent._emit_credits_notices()
    assert agent.notice_callback.call_args.args[0].key == key


def test_old_pricing_worker_does_not_bypass_new_routes_cold_catalog_gate(agent, monkeypatch):
    entered, release = Event(), Event()
    threads = []

    def spawn(target, **kwargs):
        thread = spawn_context_thread(target, **kwargs)
        threads.append(thread)
        return thread

    def warm():
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr("agent.memory_provider.spawn_context_thread", spawn)
    monkeypatch.setattr(credits_tracker, "_warm_nous_pricing_cache", warm)
    monkeypatch.setattr("hermes_cli.models_pricing.peek_cached_pricing", lambda *_: {})
    monkeypatch.setattr("hermes_cli.models_pricing.pricing_fetch_suppressed", lambda *_: False)
    agent._emit_credits_notices()
    try:
        assert entered.wait(10)
        switch_to(agent)
        switch_to(agent, "nous")
        agent._credits_state = CreditsState(paid_access=False, captured_at=1)
        agent._emit_credits_notices()
        agent.notice_callback.assert_not_called()
        assert len(threads) == 2
    finally:
        release.set()
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()
    agent.notice_callback.assert_called_once()


@pytest.mark.parametrize("live_header", [False, True])
def test_concurrent_seeds_keep_live_headers_and_do_not_duplicate_warnings(agent, monkeypatch, live_header):
    from tests.agent.test_credits_tracker import HEALTHY_HEADERS

    ready, release = Barrier(3), Event()
    threads = []

    def spawn(target, **kwargs):
        thread = spawn_context_thread(target, **kwargs)
        threads.append(thread)
        return thread

    def account(**_):
        ready.wait(10)
        assert release.wait(10)
        return SimpleNamespace(paid_service_access=False)

    monkeypatch.setattr("agent.memory_provider.spawn_context_thread", spawn)
    monkeypatch.setattr(credits_tracker, "_warm_nous_pricing_cache", lambda: None)
    monkeypatch.setattr("hermes_cli.nous_account.get_nous_portal_account_info", account)
    agent._credits_state = None
    for _ in range(2):
        assert credits_tracker.seed_credits_at_session_start(agent)
    try:
        ready.wait(10)
        if live_header:
            agent._capture_credits(SimpleNamespace(headers=HEALTHY_HEADERS))
            assert agent._credits_state.from_header
    finally:
        release.set()
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()
    if live_header:
        assert agent._credits_state.from_header
        assert agent._credits_state.paid_access
        agent.notice_callback.assert_not_called()
    else:
        agent.notice_callback.assert_called_once()
        assert agent.notice_callback.call_args.args[0].key == "credits.depleted"
