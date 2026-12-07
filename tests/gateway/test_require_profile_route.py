"""``gateway.require_profile_route``: an unrouted message of a listed platform is refused.

Without the key, a message the default profile's bot receives that no ``profile_routes`` entry
takes runs in the default profile: a deleted or misspelled catch-all route, a gateway running
without multiplexing, or an error resolving the route all land there. With the platform listed,
each of these refuses the message instead (``ProfileRouteRejected``): at ``build_source``, at the
adapter's own drop and at the runner's ingress gate. A secondary profile's own bot keeps its profile.
"""

import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import hermes_yaml as yaml
from gateway.config import GatewayConfig, Platform, load_gateway_config
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.event import MessageEvent
from gateway.profile_routing import ProfileRouteRejected
from gateway.run import GatewayRunner
from gateway.session import SessionSource

OWNER, MEMBER = "111", "222"
OWNER_ROUTE = {"name": "owner", "platform": "discord", "user_id": OWNER, "profile": "default"}
SERVED = [("default", Path("/profiles/default")), ("restricted", Path("/profiles/restricted"))]
REQUIRED = {"multiplex_profiles": True, "require_profile_route": ["discord"], "profile_routes": [OWNER_ROUTE]}


class _Adapter(BasePlatformAdapter):
    pass


_Adapter.__abstractmethods__ = frozenset()  # type: ignore[attr-defined]


def _adapter(platform, runner, owner_profile=None):
    adapter = _Adapter.__new__(_Adapter)
    adapter.platform, adapter.gateway_runner = platform, runner
    adapter.set_owner_profile(owner_profile)
    return adapter


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _runner(home, gateway: dict, top_level: str = "", text: str | None = None):
    """A runner whose config comes from config.yaml (*text* as written, if given) through the real loader."""
    text = top_level + yaml.safe_dump({"gateway": gateway}) if text is None else text
    (home / "config.yaml").write_text(text, encoding="utf-8")
    runner = MagicMock(spec=GatewayRunner)
    runner.config = load_gateway_config()
    for name in ("_profile_name_for_source", "_resolve_profile_home_for_source", "_hm_admit_event", "_canonicalize"):
        setattr(runner, name, getattr(GatewayRunner, name).__get__(runner))
    runner._transport_owner = lambda _source: None
    runner._owning_profile = lambda _adapter, _platform: (True, None)
    runner._primary_profile_name = "default"
    runner._startup_restore_in_progress = False
    runner._hm_pre_gateway_dispatch_hook = AsyncMock(return_value=None)  # an admitted event stops here
    return runner


def _inbound(runner, user_id, platform=Platform.DISCORD, owner_profile=None):
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=SERVED):
        return _adapter(platform, runner, owner_profile).build_source(
            chat_id="333", chat_type="group", guild_id="444", user_id=user_id)


async def _dropped(runner, source) -> bool:
    """The runner's ingress gate drops *source* as a rejected route (nothing reaches dispatch)."""
    with patch("gateway.parked_route_refusal.drop_rejected_route") as drop, \
            patch("hermes_cli.profiles.profiles_to_serve", return_value=SERVED):
        result = await GatewayRunner._handle_message(runner, MessageEvent(text="hi", source=source))
    return result is None and drop.call_count == 1 and not runner._hm_pre_gateway_dispatch_hook.await_count


def _adapter_dropped(adapter, source) -> bool:
    """The adapter's own ingress gate drops *source*: ``handle_message`` and text batching call it
    before any session lookup, so the busy path never sees what it drops."""
    with patch("gateway.parked_route_refusal.drop_rejected_route") as drop:
        dropped = adapter._drop_unresolved(MessageEvent(text="hi", source=source))
    return dropped is True and drop.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("routes", [
    pytest.param([], id="no-routes"),
    pytest.param([OWNER_ROUTE], id="catch-all-missing"),
    pytest.param([OWNER_ROUTE, {"name": "rest", "platform": "Discord", "profile": "restricted"}],
                 id="catch-all-misspelled"),
])
async def test_listed_platform_refuses_what_no_route_takes(home, routes):
    runner = _runner(home, {**REQUIRED, "profile_routes": routes})

    member = _inbound(runner, MEMBER)

    assert member.profile_route_rejected is True  # base: runs in the default profile (profile None)
    assert await _dropped(runner, member)
    if routes:
        owner = _inbound(runner, OWNER)
        assert (owner.profile, owner.profile_route_rejected) == ("default", False)


@pytest.mark.asyncio
async def test_a_source_built_outside_build_source_is_refused_at_the_runner(home):
    runner = _runner(home, REQUIRED)
    # Voice, relay and plugin paths hand the runner a source no adapter routed.
    source = SessionSource(platform=Platform.DISCORD, chat_id="333", chat_type="group", user_id=MEMBER)

    assert await _dropped(runner, source)
    assert source.profile_route_rejected is True


@pytest.mark.asyncio
async def test_without_multiplexing_every_message_of_a_listed_platform_is_refused(home):
    runner = _runner(home, {**REQUIRED, "multiplex_profiles": False})

    for user_id in (OWNER, MEMBER):
        source = _inbound(runner, user_id)
        assert source.profile_route_rejected is True
        assert await _dropped(runner, source)
    # The adapter's own drop agrees, so the busy path cannot steer a refused message into a running turn.
    adapter = _adapter(Platform.DISCORD, runner)
    assert _adapter_dropped(adapter, _inbound(runner, MEMBER))
    assert _adapter_dropped(adapter, SessionSource(platform=Platform.DISCORD, chat_id="333", user_id=MEMBER))
    telegram = _inbound(runner, MEMBER, platform=Platform.TELEGRAM)
    assert (telegram.profile, telegram.profile_route_rejected) == (None, False)


def test_an_error_resolving_the_route_refuses_instead_of_the_bot_profile(home):
    def broken_owner(_source):
        raise RuntimeError("adapter registry unavailable")

    for gateway, refused in ((REQUIRED, True), ({**REQUIRED, "require_profile_route": []}, False)):
        runner = _runner(home, gateway)
        runner._transport_owner = broken_owner
        # A source built outside build_source (no profile yet) still names its receiving adapter.
        source = SessionSource(platform=Platform.DISCORD, chat_id="333", user_id=MEMBER)
        source._transport_adapter_ref = weakref.ref(_adapter(Platform.DISCORD, runner))
        if refused:  # base: falls back to the launch home, i.e. runs in the default profile
            with pytest.raises(ProfileRouteRejected, match="^error$"):
                runner._resolve_profile_home_for_source(source)
        else:  # without the key: the launch-home fallback, as before
            assert runner._resolve_profile_home_for_source(source) == home


@pytest.mark.parametrize("required", [["discord"], ["disco"]], ids=["listed", "name-no-platform-answers-to"])
def test_secondary_bot_keeps_its_own_profile(home, required):
    runner = _runner(home, {**REQUIRED, "require_profile_route": required})

    source = _inbound(runner, MEMBER, owner_profile="team_b")

    assert (source.profile, source.profile_route_rejected) == ("team_b", False)


@pytest.mark.asyncio
async def test_without_the_key_an_unrouted_message_runs_in_the_bot_profile(home):
    for multiplex in (True, False):
        runner = _runner(home, {"multiplex_profiles": multiplex, "profile_routes": [OWNER_ROUTE]})
        member = _inbound(runner, MEMBER)
        assert (member.profile, member.profile_route_rejected) == (None, False)
        assert runner._profile_name_for_source(SessionSource(platform=Platform.DISCORD, chat_id="333")) is None
        assert not _adapter_dropped(_adapter(Platform.DISCORD, runner), member)


@pytest.mark.parametrize(("gateway", "top_level", "telegram_refused"), [
    pytest.param({"require_profile_route": ["discord"]}, "", False, id="nested-list"),
    pytest.param({}, "require_profile_route: Discord\n", False, id="top-level-name"),
    pytest.param({"require_profile_route": '["discord"]'}, "", False, id="config-set-string"),
    pytest.param({"require_profile_route": "discord, telegram"}, "", True, id="comma-string"),
    pytest.param({"require_profile_route": "[discord"}, "", True, id="broken-array-is-every-platform"),
    pytest.param({"require_profile_route": True}, "", True, id="non-list-is-every-platform"),
    pytest.param({"require_profile_route": ["disco"]}, "", True, id="name-no-platform-answers-to-is-every-platform"),
    pytest.param({"require_profile_route": ["discord", "irc"]}, "", False, id="bundled-plugin-platform-not-set-up"),
])
def test_key_is_read_from_config_yaml(home, gateway, top_level, telegram_refused):
    runner = _runner(home, {"multiplex_profiles": True, "profile_routes": [OWNER_ROUTE], **gateway}, top_level)

    for config in (runner.config, GatewayConfig.from_dict(runner.config.to_dict())):
        runner.config = config
        assert _inbound(runner, MEMBER).profile_route_rejected is True
        assert _inbound(runner, MEMBER, platform=Platform.TELEGRAM).profile_route_rejected is telegram_refused
        assert _inbound(runner, OWNER).profile == "default"


def test_a_plugin_platform_that_registers_after_the_start_is_listed_as_itself(home):
    # A plugin can register its platform while the gateway runs (installed or enabled then), and the
    # gateway then starts its adapter without reading the setting again. Until then the name names no
    # platform and the list reads as every platform; once it registers, as written.
    from gateway.platform_registry import PlatformEntry, platform_registry

    runner = _runner(home, {**REQUIRED, "require_profile_route": ["discord", "latechat"]})
    assert _inbound(runner, MEMBER, platform=Platform.TELEGRAM).profile_route_rejected is True

    platform_registry.register(PlatformEntry(name="latechat", label="Late Chat", adapter_factory=lambda cfg: None,
                                             check_fn=lambda: True, source="plugin"))
    try:
        assert _inbound(runner, MEMBER, platform=Platform.TELEGRAM).profile_route_rejected is False
        assert _inbound(runner, MEMBER).profile_route_rejected is True
        assert _inbound(runner, MEMBER, platform=Platform("latechat")).profile_route_rejected is True
    finally:
        platform_registry.unregister("latechat")
        member = Platform._value2member_map_.pop("latechat", None)
        if member is not None:
            Platform._member_map_.pop(member._name_, None)


def test_each_refusal_names_the_name_no_platform_answers_to(home, caplog):
    runner = _runner(home, {**REQUIRED, "require_profile_route": ["discord", "disco"]})

    with caplog.at_level("WARNING", logger="gateway.profile_routing"):
        assert _inbound(runner, MEMBER, platform=Platform.TELEGRAM).profile_route_rejected is True
    assert "Refusing telegram/333: gateway.require_profile_route lists a name no platform answers to " \
           "('disco')" in caplog.text


def test_a_platform_lookup_that_fails_counts_as_no_platform(home, monkeypatch):
    # The lookup runs per message: one that raises must not let the message fall back to the bot's profile.
    from gateway import config as gateway_config

    runner = _runner(home, {**REQUIRED, "require_profile_route": ["discord", "disco"]})

    def broken():
        raise RuntimeError("left-core table unavailable")

    monkeypatch.setattr(gateway_config, "_retired_platform_keys", broken)
    assert _inbound(runner, MEMBER, platform=Platform.TELEGRAM).profile_route_rejected is True


def test_a_config_yaml_the_gateway_cannot_process_keeps_the_refusal(home):
    # A malformed platform block parses as YAML but fails the loader, which then drops the whole
    # YAML layer (routes and multiplexing included) and serves .env + gateway.json.
    runner = _runner(home, REQUIRED, top_level="platforms:\n  telegram:\n    extra: null\n")

    assert runner.config.profile_routes == []  # the fallback this guards against
    assert _inbound(runner, MEMBER).profile_route_rejected is True
    assert _inbound(runner, OWNER).profile_route_rejected is True


SETS_THE_KEY = "gateway:\n  require_profile_route: [discord]\n"
DOES_NOT_PARSE = "model: [unclosed\n"


@pytest.mark.parametrize(("good_copy", "text", "refused"), [
    pytest.param(None, SETS_THE_KEY + DOES_NOT_PARSE, (True, True), id="no-good-copy"),
    pytest.param({"model": {"default": "m"}}, SETS_THE_KEY + DOES_NOT_PARSE, (True, True),
                 id="good-copy-without-the-key"),
    pytest.param({"gateway": REQUIRED}, SETS_THE_KEY + DOES_NOT_PARSE, (True, False), id="good-copy-with-the-key"),
    pytest.param(None, "gateway:\n  require_profile_route:\n    - discord\n" + DOES_NOT_PARSE, (True, True),
                 id="no-good-copy-block-list"),
    pytest.param(None, 'gateway: {note: "see #12", require_profile_route: [discord]}\n' + DOES_NOT_PARSE,
                 (True, True), id="no-good-copy-hash-in-a-quoted-value"),
    pytest.param(None, "gateway:\n  # require_profile_route: [discord]\n" + DOES_NOT_PARSE, (False, False),
                 id="key-only-in-a-comment"),
    pytest.param(None, "model: m  # {require_profile_route: [discord]}\n" + DOES_NOT_PARSE, (False, False),
                 id="key-only-in-a-trailing-comment"),
    pytest.param(None, 'agent:\n  system_prompt: "mind gateway.require_profile_route"\n' + DOES_NOT_PARSE,
                 (False, False), id="named-in-a-value"),
    pytest.param(None, "gateway:\n  require_profile_route: []\n" + DOES_NOT_PARSE, (False, False),
                 id="set-to-none"),
    pytest.param(None, "platforms:\n  telegram:\n    extra: null\ndiscord:\n  require_profile_route: [discord]\n",
                 (False, False), id="parses-key-elsewhere"),
])
def test_a_start_on_a_config_yaml_that_does_not_parse_keeps_the_refusal(home, monkeypatch, good_copy, text, refused):
    # The gateway (re)starts while config.yaml does not parse: the key comes from the file's last good
    # copy. A file that sets the key, with no copy that holds it, refuses every platform (a value Hermes
    # cannot read). A file that only mentions it, sets it to none, or parses: as before.
    from hermes_cli import config_effective

    if good_copy is not None:
        (home / "config.yaml").write_text(yaml.safe_dump(good_copy), encoding="utf-8")
        config_effective.load_user_config_effective()  # a successful read keeps a good copy in backups/
        monkeypatch.setattr(config_effective, "_LAST_GOOD_USER_RAW", {})  # a new process: only that copy
    runner = _runner(home, {}, text=text)

    assert runner.config.profile_routes == []  # the .env + gateway.json fallback
    assert _inbound(runner, MEMBER).profile_route_rejected is refused[0]
    assert _inbound(runner, MEMBER, platform=Platform.TELEGRAM).profile_route_rejected is refused[1]


def test_a_profile_clone_leaves_the_key_behind_with_the_routes(home):
    from hermes_cli.profile_channels import strip_channel_config

    config_path = home / "config.yaml"
    config_path.write_text(yaml.safe_dump({"model": {"default": "m"}, "gateway": REQUIRED}), encoding="utf-8")

    strip_channel_config(config_path, SimpleNamespace(platforms=("discord",)))

    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == {"model": {"default": "m"}}
