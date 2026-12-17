"""Tests for gateway /usage command — agent cache lookup and output fields."""

import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _make_mock_agent(**overrides):
    """Create a mock AIAgent with realistic session counters."""
    agent = MagicMock()
    defaults = {
        "model": "anthropic/claude-sonnet-4.6",
        "provider": "openrouter",
        "base_url": None,
        "session_total_tokens": 50_000,
        "session_api_calls": 5,
        "session_prompt_tokens": 40_000,
        "session_completion_tokens": 10_000,
        "session_input_tokens": 35_000,
        "session_output_tokens": 10_000,
        "session_cache_read_tokens": 5_000,
        "session_cache_write_tokens": 2_000,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(agent, k, v)

    # Rate limit state
    rl = MagicMock()
    rl.has_data = True
    agent.get_rate_limit_state.return_value = rl

    # Context compressor
    ctx = MagicMock()
    ctx.last_prompt_tokens = 30_000
    ctx.context_length = 200_000
    ctx.compression_count = 1
    agent.context_compressor = ctx

    return agent


def _make_runner(session_key, agent=None, cached_agent=None):
    """Build a bare GatewayRunner with just the fields _handle_usage_command needs."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    runner.session_store = MagicMock()
    runner.session_store.persistence = None

    if agent is not None:
        runner._running_agents[session_key] = agent

    if cached_agent is not None:
        runner._agent_cache[session_key] = (cached_agent, "sig")

    # Wire helper
    runner._session_key_for_source = MagicMock(return_value=session_key)

    return runner


SK = "agent:main:telegram:private:12345"


def _handle(session=None, route=None):
    """A storage interface handle whose session record and most recent route are fixed."""
    handle = MagicMock()
    handle.aio.sessions.get = AsyncMock(return_value=session)
    handle.aio.usage.recent_route = AsyncMock(return_value=route)
    return handle


class TestUsageCachedAgent:
    """The main fix: /usage should find agents in _agent_cache between turns."""

    @pytest.mark.asyncio
    async def test_cached_agent_shows_detailed_usage(self):
        agent = _make_mock_agent()
        runner = _make_runner(SK, cached_agent=agent)
        event = MagicMock()

        with patch("agent.rate_limit_tracker.format_rate_limit_compact", return_value="RPM: 50/60"):
            result = await runner._handle_usage_command(event)

        assert "claude-sonnet-4.6" in result
        assert "35,000" in result  # input tokens
        assert "10,000" in result  # output tokens
        assert "50,000" in result  # total
        assert "30,000" in result  # context
        assert "Compressions: 1" in result

    @pytest.mark.asyncio
    async def test_running_agent_preferred_over_cache(self):
        """When agent is in both dicts, the running one wins."""
        running = _make_mock_agent(session_api_calls=10, session_total_tokens=80_000)
        cached = _make_mock_agent(session_api_calls=5, session_total_tokens=50_000)
        runner = _make_runner(SK, agent=running, cached_agent=cached)
        event = MagicMock()

        with patch("agent.rate_limit_tracker.format_rate_limit_compact", return_value="RPM: 50/60"), \
             patch("agent.usage_pricing.estimate_usage_cost") as mock_cost:
            mock_cost.return_value = MagicMock(amount_usd=None, status="unknown")
            result = await runner._handle_usage_command(event)

        assert "80,000" in result   # running agent's total
        assert "API calls: 10" in result


class TestUsageAccountSection:
    """Account-limits section appended to /usage output (PR #2486)."""


    @pytest.mark.asyncio
    async def test_usage_command_uses_persisted_provider_when_agent_not_running(self, monkeypatch):
        runner = _make_runner(SK)
        runner.session_store.persistence = _handle(session=SimpleNamespace(
            billing_provider="openai-codex",
            billing_base_url="https://chatgpt.com/backend-api/codex",
        ))
        session_entry = MagicMock()
        session_entry.session_id = "sess-1"
        runner.session_store.get_or_create_session.return_value = session_entry
        runner.session_store.load_transcript.return_value = [
            {"role": "user", "content": "earlier"},
        ]

        calls = []

        async def _fake_to_thread(fn, *args, **kwargs):
            # /usage dispatches BOTH the account fetch (fetch_account_usage, called
            # with the provider positionally) and the Nous credits fetch
            # (nous_credits_lines, markdown-only) through to_thread — record every
            # call rather than last-wins so we can pick out the account fetch.
            calls.append({"args": args, "kwargs": kwargs})
            return fn(*args, **kwargs)

        monkeypatch.setattr("gateway.run.asyncio.to_thread", _fake_to_thread)
        monkeypatch.setattr(
            "gateway.slash_commands_status.fetch_account_usage",
            lambda provider, base_url=None, api_key=None: object(),
        )
        monkeypatch.setattr(
            "gateway.slash_commands_status.render_account_usage_lines",
            lambda snapshot, markdown=False: [
                "📈 **Account limits**",
                "Provider: openai-codex (Pro)",
            ],
        )
        # The credits block routes through the shared nous_credits_lines() helper;
        # stub it so this account-section test stays hermetic (no portal/auth lookup).
        monkeypatch.setattr("agent.account_usage_nous.nous_credits_lines", lambda **_kw: [])

        event = MagicMock()
        result = await runner._handle_usage_command(event)

        account_call = next(c for c in calls if c["args"] == ("openai-codex",))
        assert account_call["kwargs"]["base_url"] == "https://chatgpt.com/backend-api/codex"
        assert "📈 **Account limits**" in result

    @pytest.mark.asyncio
    async def test_usage_command_falls_back_to_configured_provider_without_history(self, monkeypatch):
        """#15167: no agent, no persisted route, empty transcript -> still fetch account limits
        for the configured provider instead of the bare "no data" stub."""
        runner = _make_runner(SK)
        runner.session_store.persistence = _handle()
        session_entry = MagicMock()
        session_entry.session_id = "sess-fresh"
        runner.session_store.get_or_create_session.return_value = session_entry
        runner.session_store.load_transcript.return_value = []

        calls = []

        async def _fake_to_thread(fn, *args, **kwargs):
            calls.append({"fn": fn, "args": args, "kwargs": kwargs})
            return fn(*args, **kwargs)

        monkeypatch.setattr("gateway.run.asyncio.to_thread", _fake_to_thread)
        # The route the session's first turn resolves (a profile on Codex).
        runner._resolve_session_agent_runtime = lambda **kw: ("gpt-5.5", {"provider": "openai-codex"})
        monkeypatch.setattr(
            "gateway.slash_commands_status.fetch_account_usage",
            lambda provider, base_url=None, api_key=None: object(),
        )
        monkeypatch.setattr(
            "gateway.slash_commands_status.render_account_usage_lines",
            lambda snapshot, markdown=False: ["📈 **Account limits**", "Provider: openai-codex (Plus)",
                                              "Weekly: 91% remaining (9% used)"],
        )
        monkeypatch.setattr("agent.account_usage_nous.nous_credits_lines", lambda **_kw: [])

        result = await runner._handle_usage_command(MagicMock())

        assert any(c["args"] == ("openai-codex",) for c in calls)
        assert "📈 **Account limits**" in result and "Weekly: 91% remaining" in result

    @pytest.mark.asyncio
    async def test_usage_command_prefers_recent_persisted_route(self, monkeypatch):
        runner = _make_runner(SK)
        runner.session_store.persistence = _handle(
            session=SimpleNamespace(
                billing_provider="nous",
                billing_base_url="https://inference-api.nousresearch.com/v1/",
            ),
            route=SimpleNamespace(route=SimpleNamespace(
                model="z-ai/glm-5.2",
                billing_provider="nvidia",
                billing_base_url="https://integrate.api.nvidia.com/v1/",
                billing_mode=None,
            ), api_call_count=0),
        )
        session_entry = MagicMock(session_id="sess-1")
        runner.session_store.get_or_create_session.return_value = session_entry

        calls = []

        async def _fake_to_thread(fn, *args, **kwargs):
            calls.append({"args": args, "kwargs": kwargs})
            return fn(*args, **kwargs)

        monkeypatch.setattr("gateway.run.asyncio.to_thread", _fake_to_thread)
        monkeypatch.setattr(
            "gateway.slash_commands_status.fetch_account_usage",
            lambda provider, base_url=None, api_key=None: object(),
        )
        monkeypatch.setattr(
            "gateway.slash_commands_status.render_account_usage_lines",
            lambda snapshot, markdown=False: ["account limits"],
        )
        monkeypatch.setattr("agent.account_usage_nous.nous_credits_lines", lambda **_kw: [])

        await runner._handle_usage_command(MagicMock())

        account_call = next(c for c in calls if c["args"] == ("nvidia",))
        assert account_call["kwargs"]["base_url"] == "https://integrate.api.nvidia.com/v1/"


class TestUsageReset:
    """`/usage reset [--force]` — banked Codex reset redemption via the gateway."""

    def _event(self, args):
        event = MagicMock()
        event.get_command_args.return_value = args
        return event

    @pytest.mark.asyncio
    async def test_reset_dispatches_redeem_for_codex_agent(self, monkeypatch):
        agent = _make_mock_agent(provider="openai-codex",
                                 base_url="https://chatgpt.com/backend-api/codex",
                                 api_key="tok")
        runner = _make_runner(SK, cached_agent=agent)

        seen = {}

        def fake_redeem(*, base_url=None, api_key=None, force=False):
            seen.update(base_url=base_url, api_key=api_key, force=force)
            from agent.account_usage import CodexResetRedeemResult
            return CodexResetRedeemResult(status="reset", message="✅ redeemed", available_count=1)

        monkeypatch.setattr("agent.account_usage.redeem_codex_reset_credit", fake_redeem)

        result = await runner._handle_usage_command(self._event("reset"))

        assert result == "✅ redeemed"
        assert seen["force"] is False
        assert seen["api_key"] == "tok"


class TestUsageContextBreakdown:
    """The /usage output includes the per-category context breakdown."""

    @pytest.mark.asyncio
    async def test_breakdown_lines_rendered_for_live_agent(self):
        agent = _make_mock_agent()
        runner = _make_runner(SK, cached_agent=agent)
        session_entry = MagicMock()
        session_entry.session_id = "sess-bd"
        runner.session_store.get_or_create_session.return_value = session_entry
        runner.session_store.load_transcript.return_value = [
            {"role": "user", "content": "hi"},
        ]
        event = MagicMock()

        fake_payload = {
            "categories": [
                {"id": "system_prompt", "label": "System prompt", "tokens": 4000, "color": "x"},
                {"id": "tool_definitions", "label": "Tool definitions", "tokens": 6000, "color": "x"},
                {"id": "conversation", "label": "Conversation", "tokens": 0, "color": "x"},
            ],
            "estimated_total": 10000,
            "context_max": 200000,
            "context_percent": 5,
            "context_used": 30000,
            "model": "anthropic/claude-sonnet-4.6",
        }

        with patch("agent.rate_limit_tracker.format_rate_limit_compact", return_value="RPM: 50/60"), \
             patch("agent.context_breakdown.compute_session_context_breakdown", return_value=fake_payload):
            result = await runner._handle_usage_command(event)

        # Localized header + at least the two non-zero category labels appear,
        # each labelled as a percentage of the estimated total.
        assert "Context breakdown" in result
        assert "System prompt" in result
        assert "Tool definitions" in result
        assert "4,000" in result   # system prompt tokens, comma-formatted
        assert "40%" in result     # 4000 / 10000
        assert "60%" in result     # 6000 / 10000
        # Zero-token category is dropped, not rendered.
        assert "Conversation" not in result



@pytest.mark.asyncio
async def test_policy_usage_is_fetched_and_rendered_inside_the_owning_profile_scope(monkeypatch):
    """A provider declaring ``account_usage_policy()`` (plugin installed only in the owning
    profile) is fetched AND rendered under that profile: rendering reads the declared policy, so
    rendering outside the scope fell back to the ambient profile's legacy lines."""
    from contextlib import contextmanager

    runner = _make_runner(SK)
    runner.session_store.persistence = _handle(session=SimpleNamespace(
        billing_provider="acme-pooled", billing_base_url=None))
    runner.session_store.get_or_create_session.return_value = MagicMock(session_id="sess-1")
    runner.session_store.load_transcript.return_value = []
    scoped = threading.local()

    @contextmanager
    def owner_scope(source):
        scoped.on = True
        try:
            yield
        finally:
            scoped.on = False

    runner._profile_scope_for_source = owner_scope
    runner._declares_usage_policy = lambda source, provider: provider == "acme-pooled"
    seen = []

    def fetch(provider, base_url=None, api_key=None):
        seen.append(("fetch", getattr(scoped, "on", False)))
        return object()

    def render(snapshot, markdown=False):
        seen.append(("render", getattr(scoped, "on", False)))
        return ["Acme pooled allowance: 99.9% used"] if getattr(scoped, "on", False) else ["ambient legacy"]

    monkeypatch.setattr("gateway.slash_commands_status.fetch_account_usage", fetch)
    monkeypatch.setattr("gateway.slash_commands_status.render_account_usage_lines", render)
    monkeypatch.setattr("agent.account_usage_nous.nous_credits_lines", lambda **_kw: [])

    result = await runner._handle_usage_command(MagicMock())
    assert seen == [("fetch", True), ("render", True)]
    assert "Acme pooled allowance: 99.9% used" in result and "ambient legacy" not in result

    def broken(snapshot, markdown=False):
        raise RuntimeError("render failed")

    monkeypatch.setattr("gateway.slash_commands_status.render_account_usage_lines", broken)
    assert "Acme pooled allowance" not in await runner._handle_usage_command(MagicMock())


def _private_usage_runner(monkeypatch, chat_type, *, admin=True, snapshot=True):
    """Runner with ``privacy.private_account_usage: true`` and a Codex route; records every fetch."""
    from contextlib import nullcontext

    runner = _make_runner(SK, cached_agent=_make_mock_agent(
        provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex", api_key="tok"))
    runner._profile_scope_for_source = lambda source: nullcontext()
    monkeypatch.setattr("agent.rate_limit_tracker.format_rate_limit_compact", lambda state: "RPM: 50/60")
    monkeypatch.setattr("gateway.run._load_gateway_config",
                        lambda config_path=None: {"privacy": {"private_account_usage": True}})
    policy = SimpleNamespace(enabled=not admin, is_admin=lambda uid: admin)
    monkeypatch.setattr("gateway.slash_commands_status.policy_for_runner_source", lambda r, s: policy,
                        raising=False)
    fetched = []
    monkeypatch.setattr("gateway.slash_commands_status.fetch_account_usage",
                        lambda provider, base_url=None, api_key=None: fetched.append(provider) or (
                            object() if snapshot else None))
    monkeypatch.setattr("gateway.slash_commands_status.render_account_usage_lines",
                        lambda snap, markdown=False: ["Plan: Plus (source: openai-codex)", "Weekly resets in 3d"])
    monkeypatch.setattr("agent.account_usage_nous.nous_usage_lines",
                        lambda **_kw: fetched.append("nous") or ["Nous credits: $12.00"])
    redeemed = []
    monkeypatch.setattr("agent.account_usage.redeem_codex_reset_credit", lambda **kw: redeemed.append(kw))

    def event(args=""):
        ev = MagicMock()
        ev.get_command_args.return_value = args
        ev.source = SimpleNamespace(platform="telegram", chat_type=chat_type, chat_id="-100", user_id="u1")
        return ev
    return runner, event, fetched, redeemed


@pytest.mark.asyncio
async def test_private_account_usage_withholds_account_detail_outside_a_private_owner_chat(monkeypatch):
    """Opted in: a group /usage keeps session stats, never fetches account data and invites the
    owner to a private chat; /usage reset is refused there without redeeming."""
    runner, event, fetched, redeemed = _private_usage_runner(monkeypatch, "group")

    result = await runner._handle_usage_command(event())
    assert "50,000" in result  # session token stats stay
    assert fetched == [] and "Plan: Plus" not in result and "Nous credits" not in result
    assert "direct message" in result

    assert "direct message" in await runner._handle_usage_command(event("reset"))
    assert redeemed == []

    # A DM from a non-owner under an admin policy is withheld the same way.
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, "dm", admin=False)
    assert "direct message" in await runner._handle_usage_command(event())
    assert fetched == []


@pytest.mark.asyncio
async def test_private_account_usage_shows_owner_detail_and_marks_missing_data_unknown(monkeypatch):
    runner, event, _, _ = _private_usage_runner(monkeypatch, "dm")
    result = await runner._handle_usage_command(event())
    assert "Plan: Plus (source: openai-codex)" in result and "Nous credits: $12.00" in result
    assert "direct message" not in result

    runner, event, _, _ = _private_usage_runner(monkeypatch, "dm", snapshot=False)
    result = await runner._handle_usage_command(event())
    assert "unknown" in result.lower() and "openai-codex" in result
