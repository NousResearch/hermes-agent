"""The profile serving a Discord turn can turn the channel backfill off for its own turns.

``discord.history_backfill`` and ``history_backfill_limit`` are the bot's; under ``profile_routes``
the routed profile's own values can only narrow them (``false`` = no backfill, the smaller limit
wins), and a routed profile whose config.yaml does not parse gets none. Real config loader, real
``GatewayRunner`` routing through ``build_source``, real adapter intake (``_handle_message``).
"""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from tests.gateway import test_discord_free_response as base

OWNER = "202965502740398090"
MEMBER = "111111111111111111"
CHANNEL = 1501061216548683885


class _RecordingChannel(base.FakeHistoryChannel):
    """A guild channel whose history reads are recorded (``limit`` of each scan)."""

    def __init__(self, history_messages):
        super().__init__(history_messages, channel_id=CHANNEL)
        self.guild = SimpleNamespace(id=1, name="Hermes Server")
        self.scans = []

    def history(self, *, limit, before, after=None, oldest_first=None):
        self.scans.append(limit)
        return super().history(limit=limit, before=before, after=after, oldest_first=oldest_first)


def _write_homes(home: Path, *, launch_discord: str = "", members_yaml: str = "{}\n",
                 work_yaml: str = "{}\n", extra_routes: str = "") -> None:
    """Default profile routes OWNER to itself and everyone else to ``members``; profile ``work``
    exists for a second bot."""
    for name, text in (("members", members_yaml), ("work", work_yaml)):
        (home / "profiles" / name).mkdir(parents=True, exist_ok=True)
        (home / "profiles" / name / "config.yaml").write_text(text, encoding="utf-8")
    (home / "config.yaml").write_text(
        "gateway:\n  multiplex_profiles: true\n  profile_routes:\n"
        f"    - {{name: owner, platform: discord, user_id: \"{OWNER}\", profile: default}}\n"
        f"    - {{name: members, platform: discord, profile: members}}\n{extra_routes}"
        f"discord:\n  require_mention: true\n  auto_thread: false\n{launch_discord}",
        encoding="utf-8",
    )
    (home / ".env").write_text("DISCORD_BOT_TOKEN=test-token\n", encoding="utf-8")


def _second_bot(runner):
    """A second Discord bot owned by profile ``work`` (what ``bot_profile`` routes name)."""
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.adapter import DiscordAdapter

    work = DiscordAdapter(PlatformConfig(enabled=True, token="work-token",
                                         extra={"require_mention": True, "auto_thread": False}))
    work.set_owner_profile("work")
    work._client = SimpleNamespace(user=SimpleNamespace(id=998))
    work._text_batch_delay_seconds = 0
    work.handle_message = AsyncMock()
    work.gateway_runner = runner
    runner._profile_adapters = {"work": {Platform.DISCORD: work}}
    return work


@pytest.fixture
def routed_gateway(monkeypatch):
    """Build the gateway after the test wrote its homes: ``(adapter, runner)``."""
    from agent import secret_scope

    monkeypatch.setattr(base.discord_platform.discord, "DMChannel", base.FakeDMChannel, raising=False)
    monkeypatch.setattr(base.discord_platform.discord, "Thread", base.FakeThread, raising=False)
    for name in ("DISCORD_HISTORY_BACKFILL", "DISCORD_HISTORY_BACKFILL_LIMIT", "DISCORD_REQUIRE_MENTION",
                 "DISCORD_AUTO_THREAD", "DISCORD_ALLOW_BOTS", "DISCORD_FREE_RESPONSE_CHANNELS",
                 "DISCORD_ALLOWED_CHANNELS", "DISCORD_IGNORED_CHANNELS", "DISCORD_BOT_TOKEN"):
        # Recorded, then unset: the YAML->env bridge of the launch load is undone after the test.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", f"{OWNER},{MEMBER}")
    previous = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)

    def build():
        from gateway.config import load_gateway_config
        from gateway.run import GatewayRunner
        from plugins.platforms.discord.adapter import DiscordAdapter

        runner = object.__new__(GatewayRunner)
        runner.config = load_gateway_config()
        runner._primary_profile_name = "default"
        runner._profile_adapters = {}
        adapter = DiscordAdapter(runner.config.platforms[Platform.DISCORD])
        adapter._client = SimpleNamespace(user=SimpleNamespace(id=999))
        adapter._text_batch_delay_seconds = 0
        adapter.handle_message = AsyncMock()
        adapter.gateway_runner = runner
        runner.adapters = {Platform.DISCORD: adapter}
        return adapter, runner

    yield build
    secret_scope.set_multiplex_active(previous)


async def _mention(adapter, user_id: str, message_id: int = 123):
    """``user_id`` mentions the bot in a channel where someone else spoke since the bot's last turn;
    returns ``(event, channel)``."""
    other = SimpleNamespace(id=56, display_name="Ann", name="ann", bot=False)
    channel = _RecordingChannel([
        base.make_history_message(author=other, content="earlier in the channel", msg_id=100),
        base.make_history_message(author=adapter._client.user, content="our prior response", msg_id=90),
    ])
    message = base.make_message(channel=channel, content=f"<@{adapter._client.user.id}> catch me up",
                                mentions=[adapter._client.user])
    message.id = message_id
    message.author = SimpleNamespace(id=int(user_id), display_name="u", name="u", bot=False)
    message.guild = channel.guild
    adapter.handle_message.reset_mock()
    await adapter._handle_message(message)
    adapter.handle_message.assert_awaited_once()
    return adapter.handle_message.await_args.args[0], channel


@pytest.mark.asyncio
@pytest.mark.parametrize("user_id,profile,backfilled", [(MEMBER, "members", False), (OWNER, "default", True)])
async def test_a_profile_with_backfill_off_gets_no_channel_history_for_its_turns(
    routed_gateway, user_id, profile, backfilled,
):
    """The member's turn runs in ``members`` (``history_backfill: false``): no scrollback is read or
    prepended. The owner's turn in the launch profile keeps the bot's backfill."""
    _write_homes(Path(os.environ["HERMES_HOME"]), members_yaml="discord:\n  history_backfill: false\n")
    adapter, _runner = routed_gateway()

    event, channel = await _mention(adapter, user_id)

    assert (event.source.profile or "default") == profile
    if backfilled:
        assert event.channel_context == "[Recent channel messages]\n[Ann] earlier in the channel"
        assert channel.scans == [50]
    else:
        assert event.channel_context is None
        assert channel.scans == []


@pytest.mark.asyncio
async def test_an_unparsable_serving_profile_config_reads_as_no_backfill(routed_gateway):
    """A routed profile whose config.yaml does not parse narrows the backfill to nothing; it does not
    fall back to the bot's setting (nor to a last good copy of that file)."""
    _write_homes(Path(os.environ["HERMES_HOME"]), members_yaml="discord: [history_backfill: false\n")
    adapter, _runner = routed_gateway()

    event, channel = await _mention(adapter, MEMBER)

    assert event.source.profile == "members"
    assert event.channel_context is None
    assert channel.scans == []


@pytest.mark.asyncio
async def test_a_serving_profile_config_broken_after_a_good_read_reads_as_no_backfill(routed_gateway):
    """The process has read the routed profile's config.yaml once (backfill on); broken mid-edit, it
    does not serve that last good copy for the backfill decision."""
    home = Path(os.environ["HERMES_HOME"])
    _write_homes(home, members_yaml="discord:\n  history_backfill: true\n")
    adapter, _runner = routed_gateway()
    event, channel = await _mention(adapter, MEMBER, message_id=123)
    assert event.channel_context == "[Recent channel messages]\n[Ann] earlier in the channel"

    (home / "profiles" / "members" / "config.yaml").write_text(
        "discord: [history_backfill: true\n", encoding="utf-8")
    event, channel = await _mention(adapter, MEMBER, message_id=124)

    assert event.source.profile == "members"
    assert event.channel_context is None
    assert channel.scans == []


@pytest.mark.asyncio
@pytest.mark.parametrize("launch_limit,members_limit,scanned", [(None, 2, 2), (10, 500, 10)],
                         ids=["profile-lowers", "profile-cannot-raise"])
async def test_the_smaller_backfill_limit_applies(routed_gateway, launch_limit, members_limit, scanned):
    """The serving profile's ``history_backfill_limit`` can only lower the bot's limit (the
    ``profile-cannot-raise`` case is an invariant: the base scans the bot's limit too)."""
    launch = "" if launch_limit is None else f"  history_backfill_limit: {launch_limit}\n"
    _write_homes(Path(os.environ["HERMES_HOME"]), launch_discord=launch,
                 members_yaml=f"discord:\n  history_backfill_limit: {members_limit}\n")
    adapter, _runner = routed_gateway()

    event, channel = await _mention(adapter, MEMBER)

    assert event.source.profile == "members"
    assert event.channel_context == "[Recent channel messages]\n[Ann] earlier in the channel"
    assert channel.scans == [scanned]


@pytest.mark.asyncio
@pytest.mark.parametrize("launch_backfill,backfilled", [("true", True), ("false", False)])
async def test_without_profile_keys_the_bot_setting_decides(routed_gateway, launch_backfill, backfilled):
    """Invariant: a routed profile that sets neither key leaves the bot's backfill as it is today."""
    _write_homes(Path(os.environ["HERMES_HOME"]), launch_discord=f"  history_backfill: {launch_backfill}\n",
                 members_yaml="model: {default: some-model}\n")
    adapter, _runner = routed_gateway()

    event, channel = await _mention(adapter, MEMBER)

    assert event.source.profile == "members"
    if backfilled:
        assert event.channel_context == "[Recent channel messages]\n[Ann] earlier in the channel"
        assert channel.scans == [50]
    else:
        assert event.channel_context is None
        assert channel.scans == []


@pytest.mark.asyncio
async def test_a_second_bot_serving_its_own_profile_keeps_its_own_backfill(routed_gateway):
    """Invariant: a second bot's turns in its own profile follow that bot's settings as loaded, as
    today; its config.yaml is not read again for them (here it no longer even parses)."""
    _write_homes(Path(os.environ["HERMES_HOME"]), work_yaml="discord: [history_backfill: false\n")
    _adapter, runner = routed_gateway()
    work = _second_bot(runner)

    event, channel = await _mention(work, MEMBER)

    assert event.source.profile == "work"
    assert event.channel_context == "[Recent channel messages]\n[Ann] earlier in the channel"
    assert channel.scans == [50]


@pytest.mark.asyncio
async def test_a_second_bot_routed_into_the_launch_profile_follows_that_profile(routed_gateway):
    """A ``bot_profile`` route sends the second bot's turns to the launch profile: that profile's
    ``history_backfill: false`` applies to them like any serving profile's."""
    home = Path(os.environ["HERMES_HOME"])
    back = "    - {name: back, platform: discord, bot_profile: work, profile: default}\n"
    _write_homes(home, extra_routes=back)
    _adapter, runner = routed_gateway()
    work = _second_bot(runner)
    # Set after the launch load, so only the serving-profile read sees it (not the env bridge).
    _write_homes(home, extra_routes=back, launch_discord="  history_backfill: false\n")

    event, channel = await _mention(work, MEMBER)

    assert event.source.profile == "default"
    assert event.channel_context is None
    assert channel.scans == []


@pytest.mark.asyncio
@pytest.mark.parametrize("members_yaml", [
    "discord:\n  history_backfill: false\n",
    "discord:\n  enabled: true\n  history_backfill: false\n",
], ids=["block", "enabled-block"])
async def test_a_discord_block_without_a_token_starts_no_adapter_in_that_profile(
    routed_gateway, monkeypatch, members_yaml,
):
    """Invariant: the ``discord:`` block that turns backfill off in a served profile is no bot of its
    own; without a token in that profile's ``.env`` the multiplexer builds no second Discord adapter."""
    home = Path(os.environ["HERMES_HOME"])
    _write_homes(home, members_yaml=members_yaml)
    (home / "profiles" / "members" / ".env").write_text("", encoding="utf-8")
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    _adapter, runner = routed_gateway()
    runner._profile_failed_platforms = {}
    built = []
    monkeypatch.setattr(runner, "_create_adapter", lambda platform, config: built.append(platform))
    monkeypatch.setattr(runner, "_create_adapter_off_loop_deps",
                        AsyncMock(side_effect=lambda platform, config: built.append(platform)))
    members_home = home / "profiles" / "members"
    from gateway.config import load_gateway_config
    from gateway.run import _profile_runtime_scope

    with _profile_runtime_scope(members_home, hydrate_secrets=False):
        members = load_gateway_config()
    discord = members.platforms[Platform.DISCORD]

    assert discord.extra["history_backfill"] is False
    assert Platform.DISCORD not in members.get_connected_platforms()
    assert await runner._prepare_one_profile_platform(
        "members", members_home, Platform.DISCORD, discord, True, {}) is None
    assert built == []
