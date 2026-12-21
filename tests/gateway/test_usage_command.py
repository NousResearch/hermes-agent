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


def _private_usage_runner(monkeypatch, tmp_path, chat_type, *, admin=True, snapshot=True, shared=False,
                          config_text="privacy:\n  private_account_usage: true\n", user_id="u1",
                          platform_extra=None):
    """Runner whose profile config.yaml (a real file under *tmp_path*) holds *config_text* and a Codex
    route; records every fetch. *platform_extra* resolves the real slash-access policy from that
    Telegram ``extra`` block instead of the *admin* stub."""
    from contextlib import nullcontext

    from agent.account_usage import CodexResetRedeemResult
    from gateway.config import GatewayConfig, Platform, PlatformConfig

    runner = _make_runner(SK, cached_agent=_make_mock_agent(
        provider="openai-codex", base_url="https://chatgpt.com/backend-api/codex", api_key="tok"))
    runner._profile_scope_for_source = lambda source: nullcontext()
    monkeypatch.setattr("agent.rate_limit_tracker.format_rate_limit_compact", lambda state: "RPM: 50/60")
    (tmp_path / "config.yaml").write_text(config_text, encoding="utf-8")
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    if platform_extra is None:
        policy = SimpleNamespace(enabled=not admin, is_admin=lambda uid: admin)
        monkeypatch.setattr("gateway.slash_commands_status.policy_for_runner_source", lambda r, s: policy,
                            raising=False)
    else:
        runner.config = GatewayConfig(platforms={
            Platform.TELEGRAM: PlatformConfig(enabled=True, token="***", extra=platform_extra)})
    fetched = []
    monkeypatch.setattr("gateway.slash_commands_status.fetch_account_usage",
                        lambda provider, base_url=None, api_key=None: fetched.append(provider) or (
                            object() if snapshot else None))
    monkeypatch.setattr("gateway.slash_commands_status.render_account_usage_lines",
                        lambda snap, markdown=False: ["Plan: Plus (source: openai-codex)", "Weekly resets in 3d"])
    monkeypatch.setattr("agent.account_usage_nous.nous_usage_lines",
                        lambda **_kw: fetched.append("nous") or ["Nous credits: $12.00"])
    redeemed = []
    monkeypatch.setattr("agent.account_usage.redeem_codex_reset_credit", lambda **kw: redeemed.append(kw) or (
        CodexResetRedeemResult(status="reset", message="✅ redeemed", available_count=0)))

    def event(args=""):
        ev = MagicMock()
        ev.get_command_args.return_value = args
        ev.source = SimpleNamespace(platform=Platform.SLACK if shared else Platform.TELEGRAM, chat_type=chat_type,
                                    chat_id="-100", user_id=user_id, shared_session=shared)
        return ev
    return runner, event, fetched, redeemed


@pytest.mark.asyncio
async def test_private_account_usage_withholds_account_detail_outside_a_private_owner_chat(monkeypatch, tmp_path):
    """Opted in: a group /usage keeps session stats, never fetches account data, omits the cached
    provider rate limits and invites the owner to a private chat; /usage reset is refused there."""
    runner, event, fetched, redeemed = _private_usage_runner(monkeypatch, tmp_path, "group")

    result = await runner._handle_usage_command(event())
    assert "50,000" in result and "Session Token Usage" in result  # session token stats stay
    assert fetched == [] and "Plan: Plus" not in result and "Nous credits" not in result
    assert "RPM: 50/60" not in result  # cached account rate limits are account detail too
    assert "direct message" in result

    assert "direct message" in await runner._handle_usage_command(event("reset"))
    assert redeemed == []

    # A DM from a non-owner under an admin policy is withheld the same way.
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "dm", admin=False)
    assert "direct message" in await runner._handle_usage_command(event())
    assert fetched == []


@pytest.mark.asyncio
async def test_private_account_usage_shows_owner_detail_and_marks_missing_data_unknown(monkeypatch, tmp_path):
    runner, event, _, _ = _private_usage_runner(monkeypatch, tmp_path, "dm")
    result = await runner._handle_usage_command(event())
    assert "Plan: Plus (source: openai-codex)" in result and "Nous credits: $12.00" in result
    assert "RPM: 50/60" in result and "direct message" not in result

    runner, event, _, _ = _private_usage_runner(monkeypatch, tmp_path, "dm", snapshot=False)
    result = await runner._handle_usage_command(event())
    assert "unknown" in result.lower() and "openai-codex" in result


@pytest.mark.asyncio
async def test_private_account_usage_treats_a_slack_group_dm_as_shared(monkeypatch, tmp_path):
    """A Slack multi-person DM is keyed ``dm`` but marked ``shared_session``: the owner's account
    detail stays out of it like any group."""
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "dm", shared=True)
    result = await runner._handle_usage_command(event())
    assert "direct message" in result and "RPM: 50/60" not in result
    assert fetched == [] and "Plan: Plus" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("config_text", ["privacy: [unterminated\n", "- not a mapping\n"],
                         ids=["broken-yaml", "non-mapping-root"])
async def test_private_account_usage_fails_closed_on_an_unreadable_config(monkeypatch, tmp_path, config_text):
    """A config.yaml that cannot be read withholds account detail in a group instead of exposing it."""
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "group", config_text=config_text)
    result = await runner._handle_usage_command(event())
    assert "direct message" in result and fetched == [] and "RPM: 50/60" not in result


@pytest.mark.asyncio
async def test_private_account_usage_absent_from_config_keeps_group_usage_open(monkeypatch, tmp_path):
    """No ``privacy`` key (the default) is off: a group still gets the account blocks."""
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "group", config_text="model: x\n")
    result = await runner._handle_usage_command(event())
    assert "Plan: Plus" in result and "RPM: 50/60" in result and "direct message" not in result
    assert fetched  # the account blocks were fetched


@pytest.mark.parametrize("chat_type,shown", [("group", False), ("dm", True)], ids=["group", "owner-dm"])
def test_private_account_usage_keeps_status_account_section_to_the_owner_chat(monkeypatch, tmp_path,
                                                                             chat_type, shown):
    """A provider's ``show_in_status`` account section is account detail: opted in, /status in a group
    leaves it out without asking the provider, the owner's DM still gets it."""
    runner, event, _, _ = _private_usage_runner(monkeypatch, tmp_path, chat_type)
    asked = []
    monkeypatch.setattr("hermes_cli.status_report.account_usage_status_lines",
                        lambda provider: asked.append(provider) or ["", "acme pooled allowance"])
    lines = runner._status_account_usage_lines(event().source, "acme")
    assert ("acme pooled allowance" in lines) is shown and bool(asked) is shown


_OWNER, _MEMBER = "111", "999"


@pytest.mark.asyncio
@pytest.mark.parametrize("platform_extra,chat_type,user_id,shown", [
    ({}, "dm", _OWNER, True), ({}, "dm", _MEMBER, True), ({}, "group", _OWNER, False),
    ({"allow_admin_from": [_OWNER]}, "dm", _OWNER, True), ({"allow_admin_from": [_OWNER]}, "dm", _MEMBER, False),
    ({"allow_admin_from": [_OWNER], "group_allow_admin_from": [_OWNER]}, "group", _OWNER, False),
], ids=["ungated-owner-dm", "ungated-member-dm", "ungated-group",
        "gated-owner-dm", "gated-member-dm", "gated-group"])
async def test_private_account_usage_follows_the_real_slash_access_policy(monkeypatch, tmp_path, platform_extra,
                                                                         chat_type, user_id, shown):
    """The owner is whoever the platform's real slash policy makes admin: anyone allowed in a DM while
    gating is off, only an ``allow_admin_from`` id once it is on; a group never sees account detail."""
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, chat_type, user_id=user_id,
                                                      platform_extra=platform_extra)
    result = await runner._handle_usage_command(event())
    assert ("Plan: Plus" in result) is shown and ("RPM: 50/60" in result) is shown
    assert ("direct message" in result) is not shown and bool(fetched) is shown


@pytest.mark.asyncio
async def test_private_account_usage_still_redeems_a_reset_in_the_owner_dm(monkeypatch, tmp_path):
    runner, event, _, redeemed = _private_usage_runner(monkeypatch, tmp_path, "dm", user_id=_OWNER,
                                                       platform_extra={"allow_admin_from": [_OWNER]})
    assert await runner._handle_usage_command(event("reset")) == "✅ redeemed"
    assert redeemed == [{"base_url": "https://chatgpt.com/backend-api/codex", "api_key": "tok", "force": False}]


@pytest.mark.asyncio
async def test_private_account_usage_withheld_with_no_agent_or_history_returns_the_pointer(monkeypatch, tmp_path):
    """No resident agent and an empty transcript: the withheld reply is the DM pointer, not "no data"."""
    from agent.i18n import t

    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "group")
    runner._agent_cache.clear()
    runner.session_store.get_or_create_session.return_value = SimpleNamespace(session_id="s1")
    runner.session_store.load_transcript.return_value = []
    assert await runner._handle_usage_command(event()) == t("gateway.usage.private_only", command="/usage")
    assert fetched == []


@pytest.mark.asyncio
async def test_private_account_usage_fails_closed_when_the_config_backend_is_unavailable(monkeypatch, tmp_path):
    """``ConfigBackendUnavailable`` is a ``SystemExit``: it withholds instead of escaping the command."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "group", config_text="model: x\n")

    def unavailable(*_a, **_kw):
        raise ConfigBackendUnavailable("remote config backend unreachable")

    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", unavailable)
    result = await runner._handle_usage_command(event())
    assert "direct message" in result and fetched == []


@pytest.mark.asyncio
@pytest.mark.parametrize("managed_text", ["privacy: [unterminated\n", "- not a mapping\n"],
                         ids=["broken-yaml", "non-mapping-root"])
async def test_private_account_usage_fails_closed_on_a_malformed_managed_overlay(monkeypatch, tmp_path,
                                                                                managed_text):
    """An administrator's managed config that cannot be read withholds even when the user file is silent."""
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(managed_text, encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "group", config_text="model: x\n")
    result = await runner._handle_usage_command(event())
    assert "direct message" in result and fetched == []


@pytest.mark.asyncio
async def test_private_account_usage_withholds_on_a_non_boolean_value(monkeypatch, tmp_path):
    """A quoted ``"false"`` is not a boolean: the setting fails closed rather than reading as off."""
    runner, event, fetched, _ = _private_usage_runner(
        monkeypatch, tmp_path, "group", config_text='privacy:\n  private_account_usage: "false"\n')
    assert "direct message" in await runner._handle_usage_command(event()) and fetched == []


@pytest.mark.asyncio
@pytest.mark.parametrize("config_text", [
    "privacy:\n  private_account_usage: null\n",
    "privacy:\n  private_account_usage:\n",
    "privacy: null\n",
    "privacy:\n",
    "privacy: private\n",
    "privacy: [private_account_usage]\n",
], ids=["null-value", "empty-value", "null-section", "empty-section", "string-section", "list-section"])
async def test_private_account_usage_withholds_on_a_null_or_malformed_privacy_setting(monkeypatch, tmp_path,
                                                                                     config_text):
    """A present but null or malformed setting fails closed in a group; the owner's DM keeps the detail."""
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "group", config_text=config_text)
    result = await runner._handle_usage_command(event())
    assert "direct message" in result and fetched == [] and "RPM: 50/60" not in result

    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "dm", config_text=config_text)
    result = await runner._handle_usage_command(event())
    assert "Plan: Plus" in result and "direct message" not in result and fetched


@pytest.mark.asyncio
@pytest.mark.parametrize("config_text", ["privacy: {}\n", "privacy:\n  redact_pii: true\n",
                                         "privacy:\n  private_account_usage: false\n"],
                         ids=["empty-mapping", "key-absent", "explicit-false"])
async def test_private_account_usage_off_or_absent_in_a_privacy_mapping_keeps_group_usage_open(
        monkeypatch, tmp_path, config_text):
    runner, event, fetched, _ = _private_usage_runner(monkeypatch, tmp_path, "group", config_text=config_text)
    result = await runner._handle_usage_command(event())
    assert "Plan: Plus" in result and "RPM: 50/60" in result and "direct message" not in result and fetched
