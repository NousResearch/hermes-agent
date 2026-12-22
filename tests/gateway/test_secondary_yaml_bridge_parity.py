"""A multiplexed secondary reads its config.yaml settings like the launch profile does.

The launch profile's ``apply_yaml_config_fn`` hooks export settings to ``os.environ`` and its
env-only readers (core authorization, the reply-mode env step, cron's home channel) read them there.
A secondary's hooks may not write the process env (#80099), so before ``gateway.bridged_env``'s
shadow those readers saw nothing: a YAML allowlist, ``allow_all_users`` or root-level
``reply_to_mode`` worked on the launch profile and was dropped on every secondary (#172731).

Real imports, temp ``HERMES_HOME``s, no mocked config layer.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.secret_scope import get_secret, set_multiplex_active
from gateway import bridged_env
from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX
from gateway.config import Platform, load_gateway_config
from gateway.platforms._shared import get_scoped_secret, platform_gate_env
from hermes_cli.plugins import discover_plugins

# Every bundled hook, each key kind (lists, bools, bare YAML ``off``, strings, nested ``extra``).
RICH_CONFIG = """\
require_mention: true
telegram:
  enabled: true
  reply_to_mode: off
  allow_from: ["111", "222"]
  group_allow_from: ["333"]
  group_allowed_chats: ["-100"]
  free_response_chats: ["-200"]
  allow_bots: mentions
  reactions: false
discord:
  enabled: true
  token: discord-token
  reply_to_mode: all
  allowed_users: ["444"]
  allowed_roles: ["mods"]
  allow_all_users: true
  free_response_channels: ["c1", "c2"]
  ignored_channels: ["c3"]
  auto_thread: false
slack:
  enabled: true
  require_mention: false
  free_response_channels: ["C1"]
  ignored_channels: ["C2"]
  allowed_channels: ["C3"]
matrix:
  enabled: true
  allowed_users: ["@a:example.org"]
  free_response_rooms: ["!r:example.org"]
mattermost:
  enabled: true
  require_mention: false
  allowed_channels: ["town-square"]
whatsapp:
  enabled: true
  dm_policy: allowlist
  allowed_users: ["15550001"]
  group_allowed_users: ["15550002"]
signal:
  require_mention: false
buzz:
  enabled: true
  relay_url: wss://relay.example
  home_channel: chan-home
  channels: ["chan-a", "chan-b"]
  allowed_users: ["npub1"]
  allow_all_users: true
  reply_to_mode: off
"""

PREFIXES = ("TELEGRAM_", "DISCORD_", "SLACK_", "MATRIX_", "MATTERMOST_", "WHATSAPP_", "SIGNAL_", "BUZZ_")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """The launch home and two secondaries under it; the process env is restored afterwards."""
    saved = dict(os.environ)
    for key in [k for k in os.environ if k.startswith(PREFIXES + ("GATEWAY_", BRIDGED_ENV_MARKER_PREFIX))]:
        monkeypatch.delenv(key)
    launch = tmp_path / "launch"
    secondaries = [launch / "profiles" / name for name in ("b1", "b2")]
    for home in secondaries:
        home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(bridged_env, "_SKIPPED_BRIDGE", {})
    discover_plugins()
    yield SimpleNamespace(launch=launch, b1=secondaries[0], b2=secondaries[1])
    set_multiplex_active(False)
    os.environ.clear()
    os.environ.update(saved)


def _write(home, text, dotenv=None):
    (home / "config.yaml").write_text(text, encoding="utf-8")
    if dotenv is not None:
        (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in dotenv.items()), encoding="utf-8")


def _scope(home, secrets=None):
    from gateway.run import _profile_runtime_scope
    set_multiplex_active(True)
    return _profile_runtime_scope(home, prepared_secret_scope=dict(secrets or {}))


def _load_secondary(home, secrets=None):
    with _scope(home, secrets):
        return load_gateway_config()


def _launch_bridged() -> dict[str, str]:
    """Every name the launch load's bridge exported (it marks each one it owns)."""
    return {key[len(BRIDGED_ENV_MARKER_PREFIX):]: os.environ[key[len(BRIDGED_ENV_MARKER_PREFIX):]]
            for key in os.environ if key.startswith(BRIDGED_ENV_MARKER_PREFIX) and key != BRIDGED_ENV_MARKER_PREFIX}


# --------------------------------------------------------------------------- the contract


def test_a_secondary_sees_exactly_what_the_launch_profile_bridges(homes):
    """For EVERY name any hook bridges, the secondary's scoped readers return the launch value."""
    _write(homes.launch, RICH_CONFIG)
    load_gateway_config()
    launch = _launch_bridged()
    for key in [k for k in os.environ if k.startswith(PREFIXES + (BRIDGED_ENV_MARKER_PREFIX,))]:
        del os.environ[key]  # nothing the secondary could borrow from the process env
    # Not vacuous: every hook in the config contributed.
    assert {p for p in PREFIXES if any(n.startswith(p) for n in launch)} == set(PREFIXES)
    assert launch["TELEGRAM_REPLY_TO_MODE"] == "off" and launch["BUZZ_REPLY_TO_MODE"] == "off"

    _write(homes.b1, RICH_CONFIG)
    with _scope(homes.b1):
        load_gateway_config()
        secondary = {name: (get_secret(name), get_scoped_secret(name), platform_gate_env(name)) for name in launch}

    assert {name: values[0] for name, values in secondary.items()} == launch
    assert all(values[1] == values[0] and values[2] == values[0].strip() for values in secondary.values())


def test_the_launch_profiles_global_allow_all_grant_stays_launch_only(homes):
    """``allow_all_users`` (GATEWAY_ALLOW_ALL_USERS) is the process's own grant by design: a secondary
    sets it in its own ``.env``. The shadow never carries it."""
    _write(homes.b1, "allow_all_users: true\ntelegram:\n  enabled: true\n")
    with _scope(homes.b1):
        load_gateway_config()
        assert get_secret("GATEWAY_ALLOW_ALL_USERS") is None
        assert platform_gate_env("GATEWAY_ALLOW_ALL_USERS") == ""


def test_the_launch_home_is_never_shadowed(homes):
    """The launch profile's bridge writes ``os.environ`` itself; a shadow of it could outlive a
    retraction its live reload makes there."""
    _write(homes.launch, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    with _scope(homes.launch):
        load_gateway_config()  # a skipped-bridge load of the launch home (the runner's scoped reload)
    assert bridged_env._SKIPPED_BRIDGE == {}


# --------------------------------------------------------------------------- precedence


def test_the_profiles_own_env_beats_its_yaml(homes):
    """As on the launch profile, where ``.env`` / a secret source wins over the bridge (#109032)."""
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n  reply_to_mode: all\n")
    secrets = {"TELEGRAM_ALLOWED_USERS": "777", "TELEGRAM_REPLY_TO_MODE": "off"}
    with _scope(homes.b1, secrets):
        cfg = load_gateway_config()
        assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == "777"
    assert cfg.platforms[Platform.TELEGRAM].reply_to_mode == "off"


def test_the_shadow_never_reaches_unscoped_or_single_profile_reads(homes):
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    _load_secondary(homes.b1)
    set_multiplex_active(False)
    assert os.getenv("TELEGRAM_ALLOWED_USERS") is None
    assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == ""
    assert get_secret("TELEGRAM_ALLOWED_USERS") is None


# --------------------------------------------------------------------------- isolation (A -> B -> A)


def test_each_secondary_reads_only_its_own_yaml(homes):
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    _write(homes.b2, "telegram:\n  enabled: true\n  allow_from: ['222']\n")
    _write(homes.launch, "telegram:\n  enabled: true\n  allow_from: ['999']\n")
    load_gateway_config()  # the launch profile bridges into os.environ
    _load_secondary(homes.b1)
    _load_secondary(homes.b2)

    for home, expected in ((homes.b1, "111"), (homes.b2, "222"), (homes.b1, "111")):
        with _scope(home):
            assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == expected
            assert get_secret("TELEGRAM_ALLOWED_USERS") == expected
    assert os.environ["TELEGRAM_ALLOWED_USERS"] == "999"  # the launch profile's value is untouched


def test_a_secondary_without_the_setting_does_not_borrow_anothers(homes):
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    _write(homes.b2, "telegram:\n  enabled: true\n")
    _load_secondary(homes.b1)
    _load_secondary(homes.b2)
    with _scope(homes.b2):
        assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == ""


# --------------------------------------------------------------------------- reload and failure


def test_removing_a_setting_retracts_it_on_the_next_load(homes):
    """Fail closed: a user taken out of config.yaml is not admitted by a stale shadow."""
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    _load_secondary(homes.b1)
    _write(homes.b1, "telegram:\n  enabled: true\n")
    _load_secondary(homes.b1)
    with _scope(homes.b1):
        assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == ""


def test_an_edit_replaces_the_old_value(homes):
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    _load_secondary(homes.b1)
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['222', '333']\n")
    _load_secondary(homes.b1)
    with _scope(homes.b1):
        assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == "222,333"


def test_a_config_that_fails_to_load_keeps_the_last_good_settings(homes):
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    _load_secondary(homes.b1)
    _write(homes.b1, "telegram: [unclosed\n")
    with _scope(homes.b1):
        with pytest.raises(Exception):
            load_gateway_config(strict=True)
        load_gateway_config()  # the env-only fallback config publishes nothing either
        assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == "111"


def test_a_partial_load_publishes_its_writes_and_retracts_nothing(homes):
    """A hook that raised is not evidence its settings were deleted (``cancel_yaml_env_refresh``)."""
    from gateway.bridged_env import record_skipped_bridge, skipped_bridge_load
    from gateway.platforms._shared import cancel_yaml_env_refresh
    _write(homes.b1, "telegram:\n  enabled: true\n")
    with _scope(homes.b1):
        with skipped_bridge_load():
            record_skipped_bridge("TELEGRAM_ALLOWED_USERS", ["111"])
            record_skipped_bridge("TELEGRAM_REQUIRE_MENTION", "true")
        with skipped_bridge_load():
            record_skipped_bridge("TELEGRAM_REQUIRE_MENTION", "false")
            cancel_yaml_env_refresh()
            assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == "111"  # visible mid-load too
        assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == "111"
        assert platform_gate_env("TELEGRAM_REQUIRE_MENTION") == "false"


def test_a_fallback_write_keeps_the_earlier_value(homes):
    """``yaml_env_setter(fallback=True)`` keeps a name an earlier writer set this load, as on the launch profile."""
    from gateway.bridged_env import record_skipped_bridge, skipped_bridge_load
    with _scope(homes.b1):
        with skipped_bridge_load():
            record_skipped_bridge("SIGNAL_REQUIRE_MENTION", "false")
            record_skipped_bridge("SIGNAL_REQUIRE_MENTION", "true", fallback=True)
        assert get_secret("SIGNAL_REQUIRE_MENTION") == "false"


# --------------------------------------------------------------------------- the readers that were broken

AUTHZ_CASES = [
    # (config.yaml, platform, user, the profile's .env, launch verdict)
    ("discord:\n  enabled: true\n  token: x\n  allow_all_users: true\n", "discord", "555", {}, True),
    ("buzz:\n  enabled: true\n  allow_all_users: true\n", "buzz", "555", {}, True),
    ("telegram:\n  enabled: true\n  allow_from: ['123']\n", "telegram", "123", {"GATEWAY_ALLOWED_USERS": "999"}, True),
    ("telegram:\n  enabled: true\n  allow_from: ['123']\n", "telegram", "555", {}, False),
    ("telegram:\n  enabled: true\n  allow_from: ['123']\n", "telegram", "123", {"TELEGRAM_ALLOWED_USERS": "777"}, False),
    ("slack:\n  enabled: true\n  allow_from: ['U1']\n", "slack", "U1", {}, True),
    ("allow_all_users: true\ntelegram:\n  enabled: true\n", "telegram", "555", {}, None),  # launch-only grant
]


def _authorize(cfg, platform, user):
    from gateway.run import GatewayRunner
    from gateway.session import SessionSource
    plat = Platform(platform)
    runner = object.__new__(GatewayRunner)
    runner.config = cfg
    runner.adapters = {plat: SimpleNamespace(config=cfg.platforms[plat])}
    runner.pairing_store = MagicMock()
    runner.pairing_store.is_approved.return_value = False
    source = SessionSource(platform=plat, user_id=user, chat_id=user, user_name="t", chat_type="dm")
    return runner._is_user_authorized(source), runner._get_unauthorized_dm_behavior(plat)


@pytest.mark.parametrize(("config", "platform", "user", "dotenv", "launch_verdict"), AUTHZ_CASES)
def test_authorization_matches_the_launch_profile(homes, monkeypatch, config, platform, user, dotenv,
                                                launch_verdict):
    """Same config, same ``.env``: the secondary admits and denies exactly whom the launch profile does,
    and answers strangers the same way (ignore vs pairing code)."""
    from hermes_cli import env_loader
    _write(homes.launch, config, dotenv)
    os.environ.update(dotenv)  # what the gateway's startup loads from that .env, with its provenance
    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", set(dotenv))
    launch = _authorize(load_gateway_config(), platform, user)
    for key in [k for k in os.environ if k.startswith(PREFIXES + ("GATEWAY_", BRIDGED_ENV_MARKER_PREFIX))]:
        del os.environ[key]

    _write(homes.b1, config)
    with _scope(homes.b1, dotenv):
        secondary = _authorize(load_gateway_config(), platform, user)

    if launch_verdict is None:  # GATEWAY_ALLOW_ALL_USERS: the launch profile's own grant only
        assert launch[0] is True and secondary[0] is False
    else:
        assert launch[0] is launch_verdict
        assert secondary == launch


@pytest.mark.parametrize("platform", ["telegram", "discord"])
@pytest.mark.parametrize("value", ["off", "'off'", "all"])
def test_root_level_reply_to_mode_reaches_a_secondary(homes, platform, value):
    """#172731: the root-level block's ``reply_to_mode`` only reached the typed field through the env step."""
    _write(homes.b1, f"{platform}:\n  enabled: true\n  reply_to_mode: {value}\n")
    cfg = _load_secondary(homes.b1)
    assert cfg.platforms[Platform(platform)].reply_to_mode == value.strip("'")


@pytest.mark.parametrize("value", ["off", "'off'", "all"])
@pytest.mark.parametrize("profile", ["launch", "b1"])
def test_buzz_reply_to_mode(homes, profile, value):
    """Buzz reads ``BUZZ_REPLY_TO_MODE`` itself; a bare YAML ``off`` is False and used to bridge as
    ``"false"``, which threaded every reply on the launch profile too."""
    from plugins.platforms.buzz.adapter import _reply_to_mode
    home = getattr(homes, profile)
    _write(home, f"buzz:\n  enabled: true\n  reply_to_mode: {value}\n")
    if profile == "launch":
        pc = load_gateway_config().platforms[Platform("buzz")]
        assert _reply_to_mode(pc, pc.extra) == value.strip("'")
        return
    with _scope(home):
        pc = load_gateway_config().platforms[Platform("buzz")]
        assert _reply_to_mode(pc, pc.extra) == value.strip("'")


@pytest.mark.parametrize("profile", ["launch", "b1"])
def test_buzz_home_channel_reaches_cron_delivery(homes, profile):
    from cron.scheduler_delivery import _get_home_target_chat_id
    home = getattr(homes, profile)
    _write(home, "buzz:\n  enabled: true\n  relay_url: wss://relay.example\n  home_channel: chan-home\n")
    if profile == "launch":
        load_gateway_config()
        assert _get_home_target_chat_id("buzz") == "chan-home"
        return
    with _scope(home):
        load_gateway_config()
        assert _get_home_target_chat_id("buzz") == "chan-home"


REPLY_MODE_CONFIGS = [
    "telegram:\n  enabled: true\n  reply_to_mode: off\n",
    "platforms:\n  telegram:\n    reply_to_mode: all\ntelegram:\n  enabled: true\n  reply_to_mode: 'off'\n",
    "platforms:\n  telegram:\n    extra:\n      reply_to_mode: all\ntelegram:\n  enabled: true\n  reply_to_mode: 'off'\n",
    "platforms:\n  telegram:\n    reply_to_mode: all\ntelegram:\n  enabled: true\n  reply_to_mode: sometimes\n",
    "platforms:\n  telegram:\n    reply_to_mode: 'off'\ntelegram:\n  enabled: true\n  reply_to_mode: ' ALL '\n",
    "telegram:\n  enabled: true\n  extra:\n    reply_to_mode: 'off'\n",
    "platforms:\n  discord:\n    enabled: true\n    token: x\n    reply_to_mode: off\n",
    "discord:\n  enabled: true\n  token: x\n  reply_to_mode: true\n",
    "slack:\n  enabled: true\n  reply_to_mode: 'off'\n",  # Slack bridges no reply_to_mode
]


@pytest.mark.parametrize("config", REPLY_MODE_CONFIGS)
def test_reply_to_mode_resolves_like_the_launch_profile(homes, config):
    """Root-over-nested, authored-extra-over-root, and invalid or padded values that the env step
    ignores: whatever the launch profile resolves, the secondary resolves too."""
    _write(homes.launch, config)
    launch = {p: c.reply_to_mode for p, c in load_gateway_config().platforms.items()}
    for key in [k for k in os.environ if k.startswith(PREFIXES + (BRIDGED_ENV_MARKER_PREFIX,))]:
        del os.environ[key]

    _write(homes.b1, config)
    secondary = {p: c.reply_to_mode for p, c in _load_secondary(homes.b1).platforms.items()}

    assert secondary == launch


def test_a_live_config_edit_reaches_the_secondarys_gate(homes):
    """The adapter's live allowlist reload (``refresh_live_gate_extra``) re-records the shadow, so the
    next inbound event is gated by the edited list, with no reconnect: the same as the launch profile."""
    from gateway.platforms._shared import mark_live_gate_baseline, refresh_live_gate_extra
    _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['111']\n")
    with _scope(homes.b1):
        pc = load_gateway_config().platforms[Platform.TELEGRAM]
        adapter = SimpleNamespace(config=pc, platform=Platform.TELEGRAM, name="telegram")
        mark_live_gate_baseline(adapter)
        _write(homes.b1, "telegram:\n  enabled: true\n  allow_from: ['222', '333']\n")  # size differs too
        assert refresh_live_gate_extra(adapter, ("allow_from",)) is True
        assert platform_gate_env("TELEGRAM_ALLOWED_USERS") == "222,333"
