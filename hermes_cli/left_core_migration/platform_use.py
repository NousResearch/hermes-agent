"""Gateway-platform predicates ("does this home use the platform"), :func:`platform_in_use` that builds
them from a row's credentials, and the notices a platform row prints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from hermes_cli._startup_fast import project_root_str
from hermes_cli.left_core_migration.homes import (
    _block_on, _home_env, _layered_config, _merged_platform_block, _platform_config, _plugins_listed, _read_config,
    _toolset_listed, platform_configured_on, plugin_present,
)


def homeassistant_in_use(home: Path, *, process_env: bool = False) -> bool:
    """What made core run Home Assistant for *home*: ``HASS_TOKEN`` in its ``.env`` (it enabled both
    the gateway platform and the tools), the platform on in its gateway config
    (:func:`platform_configured_on`), or the ``homeassistant`` / ``hermes-homeassistant`` toolset selected for
    another platform or in the top-level ``toolsets`` list. *process_env* (the active home at startup only)
    also counts a ``HASS_TOKEN`` the process received from its environment (systemd unit, Docker, shell export)."""
    from agent.secret_scope import load_env_file
    if (load_env_file(home / ".env").get("HASS_TOKEN") or "").strip():
        return True
    if process_env:
        try:
            from agent.secret_scope import get_secret
            if (get_secret("HASS_TOKEN", "") or "").strip():
                return True
        except Exception:
            pass
    if platform_configured_on(home, "homeassistant"):
        return True
    return _toolset_listed(
        _read_config(home), frozenset({"homeassistant", "hermes-homeassistant"}), own_platform="homeassistant")


# A credential field: (block key, env name, legacy env names...). A credential set is a tuple of fields that
# must ALL be present; a platform with several connection modes passes one set per mode.
CredField = tuple[str, ...]


def platform_in_use(platform: str, *, plugin_keys: tuple[str, ...] = (),
                    cred_sets: tuple[tuple[CredField, ...], ...] = (),
                    toolsets: tuple[str, ...] = ()) -> Callable[..., bool]:
    """The ``in_use`` predicate for a bundled platform leaving core: what made core run *platform* for a home.

    The adapter: unless the merged gateway config block says ``enabled: false`` (core never re-enabled an
    explicitly disabled platform), the platform on there (:func:`platform_configured_on`) or one of
    *cred_sets* passing as core's ``_is_connected`` read it, per field: the block's key (``extra`` or top
    level), else any of the field's env names (read through :func:`_home_env`; the process env too for the
    launch home with *process_env*). The tools: a toolset in *toolsets* selected for another platform or in
    the top-level ``toolsets`` list; the platform's own ``platform_toolsets`` row is not use (it scoped the
    platform's own sessions, which need the platform on). Nothing counts when ``plugins.disabled`` names one
    of *plugin_keys* (``platforms/<x>``, core's manifest name): core's loader never ran the adapter there."""
    names = frozenset(toolsets)

    def tools_selected(home: Path) -> bool:
        return bool(names) and _toolset_listed(_read_config(home), names, own_platform=platform)

    def in_use(home: Path, *, process_env: bool = False) -> bool:
        if plugin_keys and _plugins_listed(home, plugin_keys)[1]:
            return False
        block = _merged_platform_block(home, platform)
        if block is not None and "enabled" in block and not _platform_config(block).enabled:
            return tools_selected(home)
        if _block_on(block):
            return True
        extra = _platform_config(block).extra if block is not None else {}

        def present(field: CredField) -> bool:
            key, *env_names = field
            return bool(str(extra.get(key) or "").strip()) or any(
                _home_env(home, env_name, process_env=process_env) for env_name in env_names)
        if any(all(present(field) for field in fields) for fields in cred_sets):
            return True
        return tools_selected(home)
    return in_use


# Yuanbao: a bare ``yuanbao`` in plugins.disabled did not stop core's adapter, so it is still use (the notice
# says it now turns the plugin off).
yuanbao_in_use = platform_in_use(
    "yuanbao", plugin_keys=("platforms/yuanbao", "yuanbao-platform"),
    cred_sets=((("app_id", "YUANBAO_APP_ID", "YUANBAO_APP_KEY"), ("app_secret", "YUANBAO_APP_SECRET")),),
    toolsets=("yuanbao", "hermes-yuanbao"))

# Weixin, read the way core's gateway ran it (hermes-weixin carried only core tools, so no toolset counts):
# the adapter was created for the platform when enabled, and connected when it had an account and a token.
# Enabled: ``enabled: true`` in a block, either of WEIXIN_TOKEN / WEIXIN_ACCOUNT_ID in env (the EnvCred row
# took ANY of them), or account_id + token in the block's extra (the enable pass's is_connected probe saw
# only extra and env); an ``enabled`` key in config.yaml vetoed the env/probe enables, gateway.json's did not.
# Token at connect: the block's token, extra, env, else the QR login's weixin/accounts/<account_id>.json.
# Send-only: with the platform off or absent, core's send_message (cron delivery included) still sent with
# WEIXIN_TOKEN + WEIXIN_ACCOUNT_ID from env; the plugin serves that home the same way, adapter still off.
_WEIXIN_PLUGIN_KEYS = ("platforms/weixin", "weixin-platform")


def _weixin_saved_token(home: Path, account: str) -> str:
    import json
    if not account or "/" in account or "\\" in account or account.startswith("."):
        return ""
    try:
        saved = json.loads((home / "weixin" / "accounts" / f"{account}.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ""
    return str(saved.get("token") or "").strip() if isinstance(saved, dict) else ""


def weixin_in_use(home: Path, *, process_env: bool = False) -> bool:
    if _plugins_listed(home, _WEIXIN_PLUGIN_KEYS)[1]:
        return False
    block = _merged_platform_block(home, "weixin") or {}
    platform = _platform_config(block)
    extra = platform.extra

    def env(name: str) -> str:
        return _home_env(home, name, process_env=process_env)
    if env("WEIXIN_TOKEN") and env("WEIXIN_ACCOUNT_ID"):
        return True
    root = _read_config(home).get("weixin")
    explicit = bool(extra.get("_enabled_explicit")) or (isinstance(root, dict) and "enabled" in root)
    account = str(extra.get("account_id") or "").strip() or env("WEIXIN_ACCOUNT_ID")
    token = str(platform.token or extra.get("token") or "").strip() or env("WEIXIN_TOKEN")
    enabled = platform.enabled or (not explicit and (
        bool(env("WEIXIN_TOKEN") or env("WEIXIN_ACCOUNT_ID")) or bool(account and str(extra.get("token") or "").strip())))
    return enabled and bool(account) and bool(token or _weixin_saved_token(home, account))


def _weixin_notice(home: Path, *, process_env: bool = False) -> str:
    # Core's adapter ignored a bare ``weixin`` in plugins.disabled; the catalog plugin does not. The install's
    # enable purges the entry from the user's list, so this fires only when it survived (a managed overlay pin).
    if plugin_present("weixin", home) and _plugins_listed(home, ("weixin",))[1]:
        return "plugins.disabled lists 'weixin', which now turns Weixin off; remove it to keep using Weixin."
    return ""


# QQ Bot: core's is_connected took app_id + client_secret from the block's extra, else QQ_APP_ID + QQ_CLIENT_SECRET.
# ``hermes-qqbot`` carried only core tools; selected for another platform it is still use, as hermes-homeassistant
# was: it resolves again once the plugin registers the platform.
qqbot_in_use = platform_in_use(
    "qqbot", plugin_keys=("platforms/qqbot", "qqbot-platform"),
    cred_sets=((("app_id", "QQ_APP_ID"), ("client_secret", "QQ_CLIENT_SECRET")),),
    toolsets=("hermes-qqbot",))


# DingTalk: core's ``_is_connected`` / env gate needed Client ID + Client Secret (block ``extra`` or env). Its
# ``hermes-dingtalk`` bundle carried only core tools; a platform that selected it keeps resolving it once the
# plugin registers the platform. A bare ``dingtalk`` in plugins.disabled did not stop core's adapter. The
# bundled plugin's standalone sender (cron / cross-platform delivery) also ran on the robot webhook alone.
_DINGTALK_PLUGIN_KEYS = ("platforms/dingtalk", "dingtalk-platform")
_dingtalk_stream_or_tools_in_use = platform_in_use(
    "dingtalk", plugin_keys=_DINGTALK_PLUGIN_KEYS,
    cred_sets=((("client_id", "DINGTALK_CLIENT_ID"), ("client_secret", "DINGTALK_CLIENT_SECRET")),),
    toolsets=("hermes-dingtalk",))


def dingtalk_in_use(home: Path, *, process_env: bool = False) -> bool:
    if _dingtalk_stream_or_tools_in_use(home, process_env=process_env):
        return True
    if _plugins_listed(home, _DINGTALK_PLUGIN_KEYS)[1]:
        return False
    # The standalone sender works without Stream Mode credentials, even when Stream Mode is disabled.
    block = _merged_platform_block(home, "dingtalk")
    extra = _platform_config(block).extra if block is not None else {}
    return bool(str(extra.get("webhook_url") or "").strip()
                or _home_env(home, "DINGTALK_WEBHOOK_URL", process_env=process_env))


# WeCom: one plugin, two platforms. Bot mode enabled on ``extra.bot_id`` alone (the registry pass's
# ``is_connected``) or on WECOM_BOT_ID + WECOM_SECRET (its env row); callback mode on ``extra.corp_id`` /
# ``extra.apps`` alone or on WECOM_CALLBACK_CORP_ID + WECOM_CALLBACK_CORP_SECRET. A bare ``wecom`` in
# plugins.disabled did not stop core's adapter (its manifest was ``wecom-platform``), so it is still use.
_WECOM_PLUGIN_KEYS = ("platforms/wecom", "wecom-platform")
wecom_in_use = platform_in_use(
    "wecom", plugin_keys=_WECOM_PLUGIN_KEYS,
    cred_sets=((("bot_id",),), (("bot_id", "WECOM_BOT_ID"), ("secret", "WECOM_SECRET"))))
wecom_callback_in_use = platform_in_use(
    "wecom_callback", plugin_keys=_WECOM_PLUGIN_KEYS,
    cred_sets=((("corp_id",),), (("apps",),),
               (("corp_id", "WECOM_CALLBACK_CORP_ID"), ("corp_secret", "WECOM_CALLBACK_CORP_SECRET"))))


_WECOM_NOTICE = ("WeCom is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not "
                 "maintained going forward. Fixes from the community are welcome.")


def _wecom_notice(home: Path, *, process_env: bool = False) -> str:
    # As for Yuanbao: the automatic install keeps a bare ``wecom`` in plugins.disabled (which core's adapter
    # ignored), and its kept-off notice (_install_locked) names the enable command.
    return _WECOM_NOTICE


# ``gateway.config.Platform`` members in neither table above. Named, not imported: gateway.config imports
# hermes_cli.config, which loads this module (the left-core test asserts every member is covered).
_GATEWAY_ONLY_PLATFORMS = ("msgraph_webhook", "relay")


def _core_platforms_except(platform: str, *others: str) -> tuple[str, ...]:
    """Every platform name core knows, minus *platform*: the ``hermes_cli.platforms`` table, the shipped
    ``plugins/platforms/<name>`` dirs (the dir is the registered name), the gateway-only ``Platform``
    members, the ``acp`` surface and *others*
    (platforms rows moved out, :func:`_derive_off_platforms`). Covers a platform added later too."""
    from hermes_cli.platforms import PLATFORMS
    try:
        bundled = {p.name for p in (Path(project_root_str()) / "plugins" / "platforms").iterdir()
                   if (p / "plugin.yaml").is_file()}
    except OSError:
        bundled = set()
    return tuple(sorted({*PLATFORMS, *bundled, *_GATEWAY_ONLY_PLATFORMS, "acp", *others} - {platform}))


_DINGTALK_NOTICE = ("DingTalk is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not "
                    "maintained going forward. Fixes from the community are welcome.")


def _dingtalk_notice(home: Path, *, process_env: bool = False) -> str:
    # As for Yuanbao: the automatic install keeps a bare ``dingtalk`` in plugins.disabled (which core's adapter
    # ignored), and its kept-off notice (_install_locked) names the enable command.
    return _DINGTALK_NOTICE


_YUANBAO_NOTICE = ("Yuanbao is now a Hermes Labs plugin: built by Nous Research, not supported, and likely not "
                   "maintained going forward. Fixes from the community are welcome.")


def _yuanbao_notice(home: Path, *, process_env: bool = False) -> str:
    # Core's adapter ignored a bare ``yuanbao`` in plugins.disabled; the catalog plugin does not, and the
    # automatic install keeps the entry: its kept-off notice (_install_locked) names the enable command.
    return _YUANBAO_NOTICE


def _qqbot_notice(home: Path, *, process_env: bool = False) -> str:
    """An official plugin like the other official rows: no placement sentence, only what changed for *home*.
    A bare ``qqbot`` in plugins.disabled (core's adapter ignored it) is said by the kept-off sentence."""
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    # The bundled adapter was exempt from host isolation; a catalog platform adapter cannot run in the host.
    if isolation_mode(_layered_config(home)) == ISOLATION_HOST:  # an administrator's pin counts
        return ("This profile sets plugins.isolation: host, where platform adapters cannot load: QQ Bot "
                "stays off until the profile loads plugins in-process.")
    return ""


# Feishu: core ran the adapter on FEISHU_APP_ID + FEISHU_APP_SECRET in env (its EnvCred row), or on a
# ``platforms.feishu`` block whose extra carried ``app_id`` (its ``is_connected``). The feishu_doc /
# feishu_drive tools are use wherever they were selected outside Feishu's own row.
# The non-secret FEISHU_* names core's blocklist held (its manifest's optional_env + the enable pair).
FEISHU_PRIVATE_ENV = ("FEISHU_APP_ID", "FEISHU_DOMAIN", "FEISHU_ALLOWED_USERS", "FEISHU_ALLOW_ALL_USERS",
                      "FEISHU_HOME_CHANNEL", "FEISHU_HOME_CHANNEL_NAME")

feishu_in_use = platform_in_use(
    "feishu", plugin_keys=("platforms/feishu", "feishu-platform"),
    cred_sets=((("", "FEISHU_APP_ID"), ("", "FEISHU_APP_SECRET")), (("app_id",),)),
    toolsets=("feishu_doc", "feishu_drive", "hermes-feishu"))


def _feishu_notice(home: Path, *, process_env: bool = False) -> str:
    """An official plugin like the other official rows: no placement sentence, only what changed for *home*."""
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    notes = []
    # Core's adapter ignored a bare ``feishu`` in plugins.disabled; the catalog plugin does not (see _yuanbao_notice).
    if plugin_present("feishu", home) and _plugins_listed(home, ("feishu",))[1]:
        notes.append(f"plugins.disabled lists 'feishu', which now turns Feishu off: "
                     f"`{_enable_command('feishu', home)}` turns it on.")
    # The bundled adapter was exempt from host isolation; a catalog platform adapter cannot run in the host.
    if isolation_mode(_read_config(home)) == ISOLATION_HOST:
        notes.append("This profile sets plugins.isolation: host, where platform adapters cannot load: Feishu "
                     "stays off until the profile loads plugins in-process.")
    return " ".join(notes)


def _feishu_override_notice(home: Path, *, process_env: bool = False) -> str:
    """The community ``hermes-tag`` plugin overrides Feishu by importing core's bundled adapter, gone here."""
    if not plugin_present("hermes-tag", home):
        return ""
    return ("The community 'hermes-tag' plugin in this profile extends the Feishu adapter Hermes core no longer "
            "ships, so its Feishu override cannot load. The replacement is the official 'feishu' plugin, which uses the "
            "same FEISHU_* settings. Update hermes-tag once it supports the feishu plugin, or remove it "
            "(`hermes plugins remove hermes-tag`).")
