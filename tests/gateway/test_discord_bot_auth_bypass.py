"""Regression guard for #4466: DISCORD_ALLOW_BOTS works without DISCORD_ALLOWED_USERS.

The bug had two sequential gates both rejecting bot messages:

  Gate 1 — `on_message` in gateway/platforms/discord.py ran the user-allowlist
  check BEFORE the bot filter, so bot senders were dropped with a warning
  before the DISCORD_ALLOW_BOTS policy was ever evaluated.

  Gate 2 — `_is_user_authorized` in gateway/run.py rejected bots at the
  gateway level even if they somehow reached that layer.

These tests assert both gates now pass a bot message through when
DISCORD_ALLOW_BOTS permits it AND no user allowlist entry exists.
"""

from types import SimpleNamespace

import pytest

from gateway.session import Platform, SessionSource


@pytest.fixture(autouse=True)
def _isolate_discord_env(monkeypatch):
    """Make every test start with a clean Discord env so prior tests in the
    session (or CI setups) can't leak DISCORD_ALLOWED_ROLES / DISCORD_ALLOWED_USERS
    / DISCORD_ALLOW_BOTS and silently flip the auth result.
    """
    for var in (
        "DISCORD_ALLOW_BOTS",
        "DISCORD_ALLOWED_USERS",
        "DISCORD_ALLOWED_ROLES",
        "DISCORD_ALLOW_ALL_USERS",
        "TELEGRAM_ALLOW_BOTS",
        "GATEWAY_ALLOW_ALL_USERS",
        "GATEWAY_ALLOWED_USERS",
    ):
        monkeypatch.delenv(var, raising=False)


# -----------------------------------------------------------------------------
# Gate 2: _is_user_authorized bypasses allowlist for permitted bots
# -----------------------------------------------------------------------------


def _make_bare_runner():
    """Build a GatewayRunner skeleton with just enough wiring for the auth test.

    Uses ``object.__new__`` to skip the heavy __init__ — many gateway tests
    use this pattern (see AGENTS.md pitfall #17).
    """
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    # _is_user_authorized reads self.pairing_store.is_approved(...) before
    # any allowlist check succeeds; stub it to never approve so we exercise
    # the real allowlist path.
    runner.pairing_store = SimpleNamespace(is_approved=lambda *_a, **_kw: False)
    return runner


def _make_discord_bot_source(bot_id: str = "999888777"):
    return SessionSource(
        platform=Platform.DISCORD,
        chat_id="123",
        chat_type="channel",
        user_id=bot_id,
        user_name="SomeBot",
        is_bot=True,
    )


def _make_discord_human_source(user_id: str = "100200300"):
    return SessionSource(
        platform=Platform.DISCORD,
        chat_id="123",
        chat_type="channel",
        user_id=user_id,
        user_name="SomeHuman",
        is_bot=False,
    )


def test_discord_bot_authorized_when_allow_bots_mentions(monkeypatch):
    """DISCORD_ALLOW_BOTS=mentions must authorize a bot sender even when
    DISCORD_ALLOWED_USERS is set and the bot's ID is NOT in it.

    This is the exact scenario from #4466 — a Cloudflare Worker webhook
    posts Notion events to Discord, the Hermes bot gets @mentioned, and
    the webhook's bot ID is not (and shouldn't be) on the human
    allowlist.
    """
    runner = _make_bare_runner()

    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "mentions")
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "100200300")  # human-only allowlist

    source = _make_discord_bot_source(bot_id="999888777")
    assert runner._is_user_authorized(source) is True


def test_bot_bypass_does_not_leak_to_other_platforms(monkeypatch):
    """The is_bot bypass is Discord-specific — a Telegram bot source with
    is_bot=True must NOT be authorized just because DISCORD_ALLOW_BOTS=all.
    """
    runner = _make_bare_runner()

    monkeypatch.setenv("DISCORD_ALLOW_BOTS", "all")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "100200300")

    telegram_bot = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="123",
        chat_type="channel",
        user_id="999888777",
        is_bot=True,
    )
    assert runner._is_user_authorized(telegram_bot) is False


# -----------------------------------------------------------------------------
# DISCORD_ALLOWED_ROLES no longer bypasses the gateway allowlist (#30742)
#
# Prior behavior: setting DISCORD_ALLOWED_ROLES caused _is_user_authorized
# to return True for ANY Discord event, on the assumption that the adapter
# pre-filter had already validated role membership.  That allowed slash
# commands and synthetic voice events to bypass role checks.  PR #30742
# removed the shortcut — Discord auth now flows through the same allowlist
# / pairing / allow-all path as every other platform.
# -----------------------------------------------------------------------------


def test_discord_role_config_does_not_bypass_gateway_allowlist(monkeypatch):
    """DISCORD_ALLOWED_ROLES alone must NOT authorize at the gateway layer
    (regression guard for #30742).  Role-based access is enforced by the
    adapter pre-filter on real message events; the gateway layer requires
    an explicit allowlist hit or pairing approval.
    """
    runner = _make_bare_runner()

    monkeypatch.setenv("DISCORD_ALLOWED_ROLES", "1493705176387948674")
    # DISCORD_ALLOWED_USERS deliberately NOT set — verifies the role
    # config alone no longer grants authorization.

    source = _make_discord_human_source(user_id="999888777")
    assert runner._is_user_authorized(source) is False


def test_discord_role_config_does_not_leak_to_other_platforms(monkeypatch):
    """DISCORD_ALLOWED_ROLES must only affect Discord. Setting it should
    not suddenly start authorizing Telegram users whose platform has its
    own empty allowlist.
    """
    runner = _make_bare_runner()

    monkeypatch.setenv("DISCORD_ALLOWED_ROLES", "1493705176387948674")
    # Telegram has its own empty allowlist and no allow-all flag.

    telegram_user = SessionSource(
        platform=Platform.TELEGRAM,
        chat_id="123",
        chat_type="channel",
        user_id="999888777",
    )
    assert runner._is_user_authorized(telegram_user) is False


@pytest.mark.parametrize("grant", [
    "allow_bots", "human", "role", "pairing", "chat", "allow_all", "global", "upstream", "relay",
])
def test_discord_bot_restriction_precedes_every_grant(monkeypatch, grant):
    runner = _make_bare_runner()
    source = _make_discord_bot_source()
    extra = {"allow_bots": "all" if grant == "allow_bots" else "none"}
    adapter = SimpleNamespace(config=SimpleNamespace(extra=extra), authorization_is_upstream=grant == "upstream")
    runner.adapters = {Platform.DISCORD: adapter}
    source.role_authorized = grant == "role"
    runner.pairing_store.is_approved = lambda *_: grant == "pairing"
    if grant == "chat":
        extra["group_allowed_chats"] = [source.chat_id]
    if grant == "relay":
        source.delivered_via_upstream_relay = True
        runner.adapters[Platform.RELAY] = SimpleNamespace()
    env = {
        "human": ("DISCORD_ALLOWED_USERS", source.user_id),
        "allow_all": ("DISCORD_ALLOW_ALL_USERS", "true"),
        "global": ("GATEWAY_ALLOW_ALL_USERS", "true"),
    }
    if grant in env:
        monkeypatch.setenv(*env[grant])

    # Exercise each grant in isolation, including the legacy empty-list case.
    assert runner._is_user_authorized(source)
    extra["bot_allow_from"] = []
    assert runner._is_user_authorized(source)
    extra["bot_allow_from"] = ["111", "*"]
    assert not runner._is_user_authorized(source)
    if grant == "human":
        assert runner._is_user_authorized(_make_discord_human_source(source.user_id))


def test_discord_bot_list_never_grants_access_by_itself():
    runner = _make_bare_runner()
    extra = {"bot_allow_from": [42], "allow_bots": "none"}
    runner.adapters = {Platform.DISCORD: SimpleNamespace(config=SimpleNamespace(extra=extra))}
    assert not runner._is_user_authorized(_make_discord_bot_source("42"))
    extra["allow_bots"] = "mentions"
    assert runner._is_user_authorized(_make_discord_bot_source("42"))
    assert not runner._is_user_authorized(_make_discord_bot_source(None))


def test_relay_only_gateway_checks_the_underlying_discord_bot_list():
    from gateway.config import GatewayConfig, PlatformConfig
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.inbound_admission import mark_configured_bot
    from gateway.relay.ws_transport import _event_from_wire

    runner = _make_bare_runner()
    runner.config = GatewayConfig(platforms={Platform.DISCORD: PlatformConfig(extra={"bot_allow_from": ["42"]})})
    relay = object.__new__(RelayAdapter)
    relay.config = PlatformConfig(extra={"discord": {"bot_users": ["42", "43"]}})
    runner.adapters = {Platform.RELAY: relay}
    for sender, expected in (("42", True), ("43", False), ("44", True)):
        event = _event_from_wire({"text": "hello", "source": {
            "platform": "discord", "chat_id": "123", "user_id": sender,
        }})
        mark_configured_bot(relay, event.source)
        assert runner._is_user_authorized(event.source) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("reconcile_first", [False, True])
async def test_relay_only_bot_revocation_precedes_prompt_handling(tmp_path, monkeypatch, reconcile_first):
    from unittest.mock import AsyncMock

    from gateway.config import load_gateway_config
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CapabilityDescriptor
    from gateway.relay.ws_transport import _event_from_wire

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    relay_yaml = "platforms:\n  relay:\n    enabled: true\n    extra:\n      discord:\n        bot_users: ['42', '43']\n"
    path.write_text("platforms: {relay: {enabled: true}}" if reconcile_first else relay_yaml)
    runner = _make_bare_runner()
    runner.config = load_gateway_config()
    descriptor = CapabilityDescriptor(1, "discord", "Discord", 2000, False, True, True, "plain", "chars")
    relay = RelayAdapter(runner.config.platforms[Platform.RELAY], descriptor)
    runner.adapters = {Platform.RELAY: relay}
    relay.gateway_runner = runner
    relay._consume_prompt_response = AsyncMock(return_value=True)

    async def deliver(sender, expected):
        event = _event_from_wire({"text": "hello", "source": {
            "platform": "discord", "chat_id": "123", "user_id": sender, "profile": "routed",
        }})
        relay._consume_prompt_response.reset_mock()
        await relay._on_inbound(event)
        assert runner._is_user_authorized(event.source) is expected
        assert relay._consume_prompt_response.await_count == int(expected)

    if not reconcile_first:
        await deliver("42", True)
    path.write_text(relay_yaml + "discord:\n  bot_allow_from: ['43']\n")
    if reconcile_first:
        # Hot start publishes the new relay config only. Discord is still inactive.
        relay.config = runner.config.platforms[Platform.RELAY] = load_gateway_config().platforms[Platform.RELAY]
    await deliver("42", False)
    await deliver("43", True)
    path.write_text(relay_yaml + "discord:\n  bot_allow_from: ['42', '44']\n")
    await deliver("43", False)
    await deliver("42", True)
