"""``hermes profile create --clone`` leaves messaging channels behind (``hermes_cli.profile_channels``).

Invariant, not snapshot: the clone's credential fingerprint set — computed by the gateway's own
``_adapter_credential_fingerprint`` through the migrate preflight — is DISJOINT from the source's,
while provider/tool keys and general config survive; ``--clone-channels`` restores the copy.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import hermes_yaml as yaml

import hermes_constants
from hermes_cli import gateway_migrate as gm
from hermes_cli.profile_channels import (
    channel_platforms_configured, shared_channel_credentials, strip_channel_config, strip_channel_env_file,
)
from hermes_cli.profiles import create_profile

_SOURCE_ENV = (
    "OPENAI_API_KEY=sk-model-key\n"
    "FIRECRAWL_API_KEY=fc-tool-key\n"
    "# telegram\n"
    "TELEGRAM_BOT_TOKEN=111111:default-telegram-token\n"
    "TELEGRAM_ALLOWED_USERS=12345\n"
    "TELEGRAM_GROUP_ALLOWED_CHATS=-100999\n"
    "DISCORD_BOT_TOKEN=default-discord-token-abcdef\n"
    "DISCORD_ALLOWED_USERS=777\n"
    "WHATSAPP_ENABLED=true\n"
    "API_SERVER_KEY=default-api-server-key-0123456789\n"
)
_SOURCE_CONFIG = {
    "model": {"default": "gpt-5", "provider": "openai"},
    "memory": {"provider": "builtin"},
    "platforms": {"telegram": {"enabled": True, "token": "111111:default-telegram-token"},
                  "discord": {"enabled": True}},
    "telegram": {"reactions": True, "allowed_chats": "-100999"},
    "discord": {"require_mention": False, "dm_role_auth_guild": "42"},
    "gateway": {"multiplex_profiles": True, "profile_routes": [{"profile": "x", "platform": "telegram"}],
                "platform_connect_timeout": 45},
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(hermes_constants, "_default_hermes_root_memo", None)
    for name in ("TELEGRAM_BOT_TOKEN", "DISCORD_BOT_TOKEN", "API_SERVER_KEY", "WHATSAPP_ENABLED",
                 "GATEWAY_MULTIPLEX_PROFILES", "TELEGRAM_ALLOWED_USERS"):
        monkeypatch.delenv(name, raising=False)
    (root / ".env").write_text(_SOURCE_ENV, encoding="utf-8")
    (root / "config.yaml").write_text(yaml.safe_dump(_SOURCE_CONFIG), encoding="utf-8")
    (root / "SOUL.md").write_text("Be helpful.", encoding="utf-8")
    monkeypatch.setattr(gm, "_installed_services", lambda home: [])
    monkeypatch.setattr(gm, "_live_gateway_pid", lambda home: None)
    return root


def _fingerprints(profile_home: Path) -> set:
    """``(platform, fingerprint)`` claims exactly as the migrate preflight / multiplexer see them."""
    with gm._multiplex_read_mode():
        return set(gm._credential_claims(gm._profile_gateway_config(profile_home)))


def test_clone_strips_every_channel_credential_but_keeps_model_and_tool_keys(home):
    source_claims = _fingerprints(home)
    assert {p for p, _ in source_claims} >= {"telegram", "discord"}

    profile_dir = create_profile("bot2", clone_config=True, no_alias=True)

    assert _fingerprints(profile_dir).isdisjoint(source_claims)
    assert shared_channel_credentials(profile_dir, home) == []
    env_text = (profile_dir / ".env").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY=sk-model-key" in env_text and "FIRECRAWL_API_KEY=fc-tool-key" in env_text
    assert "TELEGRAM" not in env_text and "DISCORD" not in env_text
    assert "WHATSAPP_ENABLED" not in env_text and "API_SERVER_KEY" not in env_text
    cfg = yaml.safe_load((profile_dir / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["model"] == _SOURCE_CONFIG["model"] and cfg["memory"] == _SOURCE_CONFIG["memory"]
    assert (profile_dir / "SOUL.md").read_text(encoding="utf-8") == "Be helpful."
    for section in ("platforms", "telegram", "discord"):
        assert section not in cfg
    # The clone must not think it is the host's multiplexer, but unrelated gateway knobs survive.
    assert "multiplex_profiles" not in cfg["gateway"] and "profile_routes" not in cfg["gateway"]
    assert cfg["gateway"]["platform_connect_timeout"] == 45
    # The migrate preflight, which blocked with a duplicate finding per platform, is now clean.
    plan = gm.build_migration_plan()
    assert not plan.blocked, plan.blockers


def test_clone_channels_opt_in_keeps_the_source_channels(home):
    profile_dir = create_profile("twin", clone_config=True, no_alias=True, clone_channels=True)
    assert _fingerprints(profile_dir) == _fingerprints(home)
    assert set(shared_channel_credentials(profile_dir, home)) >= {"telegram", "discord"}
    assert set(channel_platforms_configured(profile_dir)) >= {"telegram", "discord", "whatsapp", "api_server"}
    assert gm.build_migration_plan().blocked


def test_clone_all_drops_pairing_and_platform_state(home):
    (home / "platforms" / "pairing").mkdir(parents=True)
    (home / "platforms" / "pairing" / "telegram_approved.json").write_text("{}", encoding="utf-8")
    (home / "discord_threads.json").write_text("{}", encoding="utf-8")
    (home / "memories").mkdir()
    (home / "memories" / "MEMORY.md").write_text("remember", encoding="utf-8")

    profile_dir = create_profile("full", clone_all=True, no_alias=True)

    assert not (profile_dir / "platforms").exists() and not (profile_dir / "discord_threads.json").exists()
    assert (profile_dir / "memories" / "MEMORY.md").read_text(encoding="utf-8") == "remember"
    assert _fingerprints(profile_dir) == set()


def test_strip_channel_config_can_deliberately_remove_most_top_level_keys(tmp_path):
    """Channel stripping is an intentional full-state prune, not an incomplete-payload accident."""
    config_path = tmp_path / "config.yaml"
    original = {
        "model": {"default": "gpt-5"},
        "platforms": {"telegram": {"enabled": True}},
        "telegram": {"reactions": True},
        "discord": {"require_mention": False},
        "gateway": {"multiplex_profiles": True, "profile_routes": [{"profile": "x"}]},
    }
    config_path.write_text(yaml.safe_dump(original), encoding="utf-8")

    removed = strip_channel_config(
        config_path, SimpleNamespace(platforms=("telegram", "discord")))

    assert set(removed) >= {
        "platforms", "telegram", "discord", "gateway.multiplex_profiles", "gateway.profile_routes"}
    assert yaml.safe_load(config_path.read_text(encoding="utf-8")) == {
        "model": {"default": "gpt-5"}}


def test_strip_env_file_keeps_comments_and_unknown_keys_verbatim(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# header\nexport OPENAI_API_KEY=abc\n\nTELEGRAM_BOT_TOKEN=1:x\nMY_CUSTOM_THING=1\n", encoding="utf-8")
    removed = strip_channel_env_file(env)
    assert removed == {"telegram": ["TELEGRAM_BOT_TOKEN"]}
    assert env.read_text(encoding="utf-8") == "# header\nexport OPENAI_API_KEY=abc\n\nMY_CUSTOM_THING=1\n"


# --- post-merge review of #109502 (gaoanze888): clone safety + ownership-based inventory ---------


_LINKED_KEEPERS = {".env": "OPENAI_API_KEY=sk-model-key", "config.yaml": "gpt-5", "SOUL.md": "Be helpful."}


@pytest.mark.require_symlinks
@pytest.mark.parametrize("name", sorted(_LINKED_KEEPERS))
@pytest.mark.parametrize("layout", ["default-outside", "named-outside", "named-linked-dir", "default-skipped-dir",
                                    "default-absolute"])
def test_clone_all_copies_a_linked_root_file_as_the_source_resolves_it(home, tmp_path, layout, name):
    """GNU Stow links ``config.yaml -> ../dotfiles/hermes/config.yaml``, relative to the source profile's
    directory (#142943). Resolved from the staged copy, which sits elsewhere, it named another path and the
    clone silently ran on defaults; so did a link into a folder the clone skips, or one in a named profile
    whose own folder is a link (``..`` is physical). Named sources otherwise worked only by staging depth."""
    src = home / "profiles" / "src" if layout.startswith("named") else home
    real = tmp_path / "elsewhere" / "src" if layout == "named-linked-dir" else src
    real.mkdir(parents=True, exist_ok=True)
    if real != src:
        src.parent.mkdir(parents=True, exist_ok=True)
        src.symlink_to(real)  # profiles kept on another disk
    target = (home / "bin" if layout == "default-skipped-dir" else tmp_path / "dotfiles" / "hermes") / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((home / name).read_bytes())
    (real / name).unlink(missing_ok=True)
    (real / name).symlink_to(target if layout == "default-absolute" else os.path.relpath(target, real))
    original = target.read_bytes()

    profile_dir = create_profile("full", clone_from="src" if layout.startswith("named") else "default",
                                 clone_all=True, no_alias=True)

    cloned = profile_dir / name
    assert cloned.is_file() and not cloned.is_symlink()
    assert _LINKED_KEEPERS[name] in cloned.read_text(encoding="utf-8")
    assert (real / name).is_symlink() and target.read_bytes() == original  # never written through


@pytest.mark.require_symlinks
def test_clone_all_drops_a_root_file_link_that_dangles_in_the_source(home, tmp_path):
    """A source link to a missing file is still dropped and the clone seeded like a fresh profile; the
    seeding never writes through the link (that would create the missing target)."""
    from hermes_cli.profiles import _PLACEHOLDER_ENV
    missing = tmp_path / "dotfiles" / "hermes" / ".env"
    missing.parent.mkdir(parents=True)
    (home / ".env").unlink()
    (home / ".env").symlink_to(os.path.relpath(missing, home))

    profile_dir = create_profile("full", clone_all=True, no_alias=True)

    assert not (profile_dir / ".env").is_symlink() and not missing.exists()
    assert (profile_dir / ".env").read_text(encoding="utf-8") == _PLACEHOLDER_ENV


@pytest.mark.require_symlinks
@pytest.mark.platforms("posix")
@pytest.mark.parametrize("linked", [False, True], ids=["regular", "stow-linked"])
def test_clone_all_env_is_private_when_source_mode_is_loose(home, tmp_path, linked):
    """--clone-all copies .env owner-only even if the source (or its Stow link target) is 0644."""
    target = tmp_path / "dotfiles" / "hermes" / ".env" if linked else home / ".env"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("OPENAI_API_KEY=sk-model-key\n", encoding="utf-8")
    target.chmod(0o644)
    if linked:
        (home / ".env").unlink()
        (home / ".env").symlink_to(os.path.relpath(target, home))

    cloned = create_profile("full", clone_all=True, no_alias=True) / ".env"

    assert cloned.read_text(encoding="utf-8") == target.read_text(encoding="utf-8")
    assert cloned.stat().st_mode & 0o777 == 0o600
    assert target.stat().st_mode & 0o777 == 0o644


def test_clone_all_never_writes_through_a_symlinked_source_env(home, tmp_path):
    """A source whose ``.env`` is a symlink (shared secrets file) must keep its bot token: the clone
    materializes the link before stripping instead of editing the target through it."""
    shared = tmp_path / "shared-secrets.env"
    shared.write_text(_SOURCE_ENV, encoding="utf-8")
    (home / ".env").unlink()
    (home / ".env").symlink_to(shared)

    profile_dir = create_profile("full", clone_all=True, no_alias=True)

    assert shared.read_text(encoding="utf-8") == _SOURCE_ENV
    assert not (profile_dir / ".env").is_symlink()
    assert "TELEGRAM_BOT_TOKEN" not in (profile_dir / ".env").read_text(encoding="utf-8")


def test_clone_is_published_atomically_after_stripping(home, monkeypatch):
    """The multiplexer enumerates ``profiles/`` while a clone is built; the final directory must not
    exist (and no listable profile may appear) until the channel strip has run."""
    from hermes_cli import profile_channels, profiles
    seen = {}
    real_strip = profile_channels.strip_channel_settings

    def _observing_strip(profile_dir, **kw):
        seen["final_exists"] = (home / "profiles" / "bot2").exists()
        seen["served"] = [n for n, _ in profiles.profiles_to_serve(multiplex=True)]
        seen["work_dir_hidden"] = profile_dir.name.startswith(".")
        return real_strip(profile_dir, **kw)

    monkeypatch.setattr(profile_channels, "strip_channel_settings", _observing_strip)
    profile_dir = create_profile("bot2", clone_config=True, no_alias=True)

    assert seen == {"final_exists": False, "served": ["default"], "work_dir_hidden": True}
    assert profile_dir.is_dir() and [n for n, _ in profiles.profiles_to_serve(multiplex=True)] == ["default", "bot2"]
    assert not [p for p in (home / "profiles").iterdir() if p.name.startswith(".")]


def test_clone_channels_refusal_lives_in_create_profile(home, monkeypatch):
    """REST/TUI call ``create_profile`` directly: the live-multiplexer refusal must fire there, not
    only in the CLI, and ``--clone-channels`` without a clone source is an error, not a no-op."""
    from hermes_cli import gateway_multiplex_served as served_mod
    monkeypatch.setattr(served_mod, "recorded_served_profiles", lambda root=None: ["default", "other"])
    with pytest.raises(ValueError, match="already serves"):
        create_profile("twin", clone_config=True, no_alias=True, clone_channels=True)
    assert not (home / "profiles" / "twin").exists()
    with pytest.raises(ValueError, match="only applies to a clone"):
        create_profile("plain", no_alias=True, clone_channels=True)
    # Without --clone-channels the same clone succeeds (the refusal is about the copy, not the clone).
    assert create_profile("twin", clone_config=True, no_alias=True).is_dir()


_SHARED_ENV = (
    "OPENAI_API_KEY=sk\n"
    "GATEWAY_ALLOW_ALL_USERS=true\nGATEWAY_ALLOWED_USERS=1,2\n"
    "GATEWAY_RELAY_ID=gw-1\nGATEWAY_RELAY_SECRET=s\nGATEWAY_RELAY_DELIVERY_KEY=k\n"
    "WECOM_DM_POLICY=open\nSMS_WEBHOOK_PORT=8700\n"
    "TWILIO_ACCOUNT_SID=AC1\nTWILIO_AUTH_TOKEN=tw\nTWILIO_PHONE_NUMBER=+1\n"
    "EMAIL_ADDRESS=a@b\nEMAIL_PASSWORD=p\nEMAIL_SMTP_HOST=smtp\nEMAIL_IMAP_HOST=imap\nEMAIL_ALLOWED_USERS=x@y\n"
)


def test_ownership_inventory_strips_policy_relay_and_aliases_but_keeps_tool_credentials(home):
    """Gateway-wide policy, relay identity and alias-prefixed keys are channel settings. TWILIO/EMAIL
    credentials are shared with tools: they leave with the channel only when the source's gateway would
    run that adapter (email here — complete creds, not disabled); an explicitly disabled channel means
    the key is a tool credential and stays. Its policy keys (allowlists, ports) go regardless."""
    (home / ".env").write_text(_SHARED_ENV, encoding="utf-8")
    (home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"default": "gpt-5", "provider": "openai"},
                        "platforms": {"sms": {"enabled": False}}}),
        encoding="utf-8")

    profile_dir = create_profile("bot3", clone_config=True, no_alias=True)

    keys = {line.split("=", 1)[0] for line in (profile_dir / ".env").read_text(encoding="utf-8").splitlines()
            if "=" in line and not line.startswith("#")}
    assert keys == {"OPENAI_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_PHONE_NUMBER"}


@pytest.mark.parametrize(("config", "stripped"), [
    ({"gateway": {"homeassistant": {"enabled": True, "token": "ha-short-token"}}}, True),
    ({}, True),  # HASS_TOKEN in .env alone enabled core's adapter
    ({"platforms": {"homeassistant": {"enabled": False}}}, False),  # tool-only: HASS_* is a tool key
])
def test_left_core_platform_keeps_channel_ownership_while_its_plugin_is_absent(home, config, stripped):
    """Home Assistant left core; with its plugin not installed yet (migration pending, declined,
    failed) a channel-less clone still leaves the source's HA identity behind, like core did."""
    (home / ".env").write_text("OPENAI_API_KEY=sk\nHASS_TOKEN=ha-token\nHASS_URL=http://ha.local\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"default": "gpt-5", "provider": "openai"}, **config}), encoding="utf-8")
    assert not (home / "plugins" / "homeassistant").exists()

    profile_dir = create_profile(f"ha{len(config)}{int(stripped)}", clone_config=True, no_alias=True)

    keys = {line.split("=", 1)[0] for line in (profile_dir / ".env").read_text(encoding="utf-8").splitlines()
            if "=" in line and not line.startswith("#")}
    assert keys == ({"OPENAI_API_KEY"} if stripped else {"OPENAI_API_KEY", "HASS_TOKEN", "HASS_URL"})
    assert "ha-short-token" not in (profile_dir / "config.yaml").read_text(encoding="utf-8")


_SHARED_PLUGIN_MANIFEST = "name: sharedplat\nkind: platform\nversion: 1.0.0\nrequires_env:\n  - name: SHP_TOKEN\n    password: true\n"
_SHARED_PLUGIN_INIT = (
    "from gateway.platform_registry import PlatformEntry\n"
    "def register(ctx):\n"
    "    ctx.register_platform(name='sharedplat', label='Shared', adapter_factory=lambda cfg: None,\n"
    "                          check_fn=lambda: True, required_env=['SHP_TOKEN'], shared_env_prefixes=('SHP_',))\n"
)


@pytest.mark.parametrize(("enabled", "stripped"), [(False, False), (True, True)])
def test_plugin_platform_shared_env_prefixes_follow_the_ownership_rule(home, enabled, stripped):
    """A plugin platform's ``shared_env_prefixes`` (Home Assistant's ``HASS_``) get the shared-with-tools
    rule: the keys leave with the channel only when the source runs that adapter."""
    plugin = home / "plugins" / "sharedplat"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(_SHARED_PLUGIN_MANIFEST, encoding="utf-8")
    (plugin / "__init__.py").write_text(_SHARED_PLUGIN_INIT, encoding="utf-8")
    (home / ".env").write_text("OPENAI_API_KEY=sk\nSHP_TOKEN=tool-token\nSHP_URL=http://x\n", encoding="utf-8")
    (home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"default": "gpt-5", "provider": "openai"}, "plugins": {"enabled": ["sharedplat"]},
                        "platforms": {"sharedplat": {"enabled": enabled}}}),
        encoding="utf-8")

    profile_dir = create_profile(f"shp{int(enabled)}", clone_config=True, no_alias=True)

    keys = {line.split("=", 1)[0] for line in (profile_dir / ".env").read_text(encoding="utf-8").splitlines()
            if "=" in line and not line.startswith("#")}
    assert keys == ({"OPENAI_API_KEY"} if stripped else {"OPENAI_API_KEY", "SHP_TOKEN", "SHP_URL"})


def test_clone_all_drops_directory_shaped_channel_state(home):
    (home / "google_chat_user_tokens").mkdir()
    (home / "google_chat_user_tokens" / "u@x.json").write_text("{}", encoding="utf-8")
    profile_dir = create_profile("full", clone_all=True, no_alias=True)
    assert not (profile_dir / "google_chat_user_tokens").exists()


# --- #144711: a credential every profile may share (push relay install key) is not a bot collision ---

def _push_plugin(home: Path, exclusive) -> None:
    plugin = home / "plugins" / "pushlane"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: pushlane\nkind: platform\nversion: 1.0.0\n", encoding="utf-8")
    declared = "" if exclusive is None else f", credential_exclusive={exclusive}"
    (plugin / "__init__.py").write_text(
        "def register(ctx):\n"
        "    ctx.register_platform(name='pushlane', label='Push', adapter_factory=lambda cfg: None,\n"
        f"                          check_fn=lambda: True, required_env=['PUSHLANE_INSTALL_KEY']{declared})\n",
        encoding="utf-8")


@pytest.mark.parametrize(("exclusive", "warns"), [(False, False), (None, True)])
def test_profile_list_and_clone_refuse_only_a_credential_the_platform_declares_single_owner(
        home, monkeypatch, exclusive, warns):
    """``hermes profile list`` and the live-multiplexer ``--clone-channels`` refusal name a shared
    credential only for a platform whose credential has one owner; a platform declaring
    ``credential_exclusive=False`` (one adapter per profile, nothing parked) is not named, and an
    undeclared platform still is."""
    from gateway.platform_registry import platform_registry
    from hermes_cli import gateway_multiplex_served as served_mod
    from hermes_cli.profile_channels import clone_channels_refusal
    from hermes_cli.profiles import get_profile_dir
    _push_plugin(home, exclusive)
    env_text = "PUSHLANE_INSTALL_KEY=same-install-key\n"
    (home / ".env").write_text(env_text, encoding="utf-8")
    (home / "config.yaml").write_text(
        yaml.safe_dump({"model": {"default": "gpt-5", "provider": "openai"}, "plugins": {"enabled": ["pushlane"]}}),
        encoding="utf-8")
    profile_dir = get_profile_dir("prenco")
    profile_dir.mkdir(parents=True)
    (profile_dir / ".env").write_text(env_text, encoding="utf-8")

    monkeypatch.setattr(served_mod, "recorded_served_profiles", lambda root=None: ["default", "prenco"])

    shared = shared_channel_credentials(profile_dir, home)
    refusal = clone_channels_refusal(home, "default")

    assert platform_registry.is_registered("pushlane")  # the plugin loaded: the verdict is not a refusal
    assert shared == (["pushlane"] if warns else [])
    assert (refusal is not None) is warns


@pytest.mark.parametrize("exclusive", [False, True])
def test_multiplexer_and_migrate_preflight_follow_the_same_exclusivity_declaration(home, exclusive):
    """The gateway's credential claim on an adapter the registry built (what parks a second profile's
    adapter) and the migrate / doctor / gateway-status duplicate finding both follow
    ``credential_exclusive``, so the profile-list warning ("the gateway parks the duplicate and migrate
    refuses") stays true for every platform it names."""
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platform_registry import PlatformEntry, platform_registry
    from gateway.run import GatewayRunner
    platform_registry.register(PlatformEntry(
        name="pushlane", label="Push", adapter_factory=lambda cfg: SimpleNamespace(token=cfg.token),
        check_fn=lambda: True, credential_exclusive=exclusive))
    try:
        platform = Platform("pushlane")
        pconfig = PlatformConfig(enabled=True, token="same-install-key")
        cfg = GatewayConfig(platforms={platform: pconfig})
        claim = GatewayRunner._adapter_credential_claim(platform, platform_registry.create_adapter("pushlane", pconfig))
        findings = gm.duplicate_credential_lines([("default", cfg), ("prenco", cfg)])
    finally:
        platform_registry.unregister("pushlane")
    assert (claim is not None) is exclusive
    assert len(findings) == (1 if exclusive else 0)


def test_a_shareable_first_holder_does_not_hide_two_exclusive_holders(home):
    """Three profiles hold one credential; the first declares ``credential_exclusive=False`` in its own
    plugin scope and takes no claim, so the next two still collide and the duplicate is reported
    between them, as the multiplexer parks the third."""
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from hermes_cli.profiles import get_profile_dir
    homes = {"default": home, "alpha": get_profile_dir("alpha"), "beta": get_profile_dir("beta")}
    for name, profile_home in homes.items():
        profile_home.mkdir(parents=True, exist_ok=True)
        _push_plugin(profile_home, False if name == "default" else None)
        (profile_home / "config.yaml").write_text(
            yaml.safe_dump({"model": {"default": "gpt-5", "provider": "openai"},
                            "plugins": {"enabled": ["pushlane"]}}), encoding="utf-8")
    platform = Platform("pushlane")
    cfg = GatewayConfig(platforms={platform: PlatformConfig(enabled=True, token="same-install-key")})

    findings = gm.duplicate_credential_lines([(name, cfg) for name in homes], homes)

    assert len(findings) == 1 and "Profiles 'alpha' and 'beta'" in findings[0]


def test_clone_drops_inherited_room_link_url_but_preserves_other_gateway_keys(home, monkeypatch):
    """Cloning a profile with gateway.room_link_url must drop it across --clone, --clone-channels,
    and --clone-all so a multiplexed named profile inherits the root listener's /p/<profile> mirror
    instead of advertising the bare URL and failing with 401 invalid_room_grant (#168557)."""
    from agent import secret_scope
    import gateway.hosted_room_peer as hrp

    (home / "config.yaml").write_text(
        yaml.safe_dump({
            "model": {"default": "gpt-5", "provider": "openai"},
            "gateway": {"room_link_url": "https://mac.ts.net:8643", "timeout": 120},
        }),
        encoding="utf-8",
    )

    cloned = create_profile("macbot", clone_config=True, no_alias=True)
    cloned_cfg = yaml.safe_load((cloned / "config.yaml").read_text(encoding="utf-8"))
    assert cloned_cfg["gateway"] == {"timeout": 120}

    # Source keeps its own room_link_url untouched.
    source_cfg = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert source_cfg["gateway"]["room_link_url"] == "https://mac.ts.net:8643"

    # --clone-all sibling path drops gateway.room_link_url as well.
    cloned_all = create_profile("macbotall", clone_all=True, no_alias=True)
    cloned_all_cfg = yaml.safe_load((cloned_all / "config.yaml").read_text(encoding="utf-8"))
    assert cloned_all_cfg["gateway"] == {"timeout": 120}

    # Real RoomLink endpoint resolution must advertise /p/<profile> for cloned named profiles.
    monkeypatch.setattr(secret_scope, "is_multiplex_active", lambda: True)
    hrp._room_link_url_from_config.cache_clear()
    try:
        assert hrp.served_room_link_endpoint("default")["url"] == "https://mac.ts.net:8643"
        assert hrp.served_room_link_endpoint("macbot")["url"] == "https://mac.ts.net:8643/p/macbot"
        assert hrp.served_room_link_endpoint("macbotall")["url"] == "https://mac.ts.net:8643/p/macbotall"
    finally:
        hrp._room_link_url_from_config.cache_clear()

    # Empty gateway section is removed cleanly when room_link_url was its only entry (--clone-channels included).
    (home / "config.yaml").write_text(
        yaml.safe_dump({
            "model": {"default": "gpt-5", "provider": "openai"},
            "gateway": {"room_link_url": "https://mac.ts.net:8643"},
        }),
        encoding="utf-8",
    )
    cloned_only = create_profile("macbot2", clone_config=True, no_alias=True, clone_channels=True)
    cloned_only_cfg = yaml.safe_load((cloned_only / "config.yaml").read_text(encoding="utf-8"))
    assert "gateway" not in cloned_only_cfg
    hrp._room_link_url_from_config.cache_clear()
    try:
        assert hrp.served_room_link_endpoint("macbot2")["url"] == "https://mac.ts.net:8643/p/macbot2"
    finally:
        hrp._room_link_url_from_config.cache_clear()
