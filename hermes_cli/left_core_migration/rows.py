"""The table: :class:`LeftCoreFeature` (one feature that left core: its catalog plugin, its "this home uses
it" predicate, what it reserves) and :data:`LEFT_CORE`, its rows. The other modules read it as
``table.LEFT_CORE`` (this module imported as ``table``), so a test that patches ``rows.LEFT_CORE`` reaches
every reader.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from hermes_cli.left_core_migration.homes import _isolation_notice, adapter_isolation_notice
from hermes_cli.left_core_migration.platform_use import (
    FEISHU_PRIVATE_ENV, _core_platforms_except, _feishu_override_notice, _weixin_notice,
    dingtalk_in_use, feishu_in_use, homeassistant_in_use, labs_notice, platform_in_use, qqbot_in_use,
    wecom_callback_in_use, wecom_in_use, weixin_in_use, yuanbao_in_use,
)
from hermes_cli.left_core_migration.feature_use import (
    agent_imports_in_use, camofox_in_use, google_meet_in_use, langfuse_in_use, singularity_in_use, spotify_in_use,
    teams_pipeline_in_use,
)
from hermes_cli.left_core_migration.provider_use import (
    _COPILOT_ACP, _COPILOT_API, _GOOGLE_PROVIDERS, copilot_in_use, copilot_relogin_notice, google_in_use,
    routes_at_hosts,
)


# ``terminal.*`` keys a left-core plugin still reads -> the ``.env`` copy core's ``hermes config set`` also
# wrote. Not in DEFAULT_CONFIG (a seeded default would hide the plugin's env fallback), so ``config
# set/get`` recognise them here, and ``config unset`` removes that copy too: the plugin falls back to it,
# and the old value would return instead of the default.
LEFT_CORE_TERMINAL_KEYS = {"terminal.singularity_image": "TERMINAL_SINGULARITY_IMAGE"}


def _no_notice(home: Path, *, process_env: bool = False) -> str:
    return ""


@dataclass(frozen=True)
class LeftCoreFeature:
    plugin: str                               # catalog entry name == installed plugin name
    label: str                                # user-facing feature name
    in_use: Callable[..., bool]               # (home, *, process_env=False) -> bool, read-only
    unchanged: str                            # what migrated users keep, shown on success
    # Credentials core stripped from every child process while it shipped the feature. Core keeps
    # stripping them (terminal_backends/local_env_policy.py): with the plugin absent (migration
    # pending, declined or failed) no manifest declares them, and they would reach every child.
    secret_env: tuple[str, ...] = ()
    # Non-secret settings core kept out of children by default (provider blocklist, Tier 2).
    private_env: tuple[str, ...] = ()
    # Toolsets the plugin registers. Core resolved them like any built-in toolset (on only where the
    # platform's saved list or default composite carried them); a plugin toolset is on for every
    # platform whose known_plugin_toolsets does not name it, so :func:`_record_migration` records
    # them there wherever core had them off.
    toolsets: tuple[str, ...] = ()
    # Platforms whose core default composite (``hermes-<platform>``) never carried those toolsets.
    off_platforms: tuple[str, ...] = ()
    # Core carried the toolsets in *platform*'s own ``hermes-<platform>`` bundle only (and ``hermes-gateway``):
    # *off_platforms* is derived, every other platform core knows plus every platform a LEFT_CORE row moved
    # out (:func:`_derive_off_platforms`), so the order two platform moves land in cannot leave one stale.
    own_platform_only: bool = False
    # Core-era toolsets the plugin's toolsets replace while core keeps the name for something else
    # (core's ``browser`` is browser_exec now; Camofox's tools live in the plugin's ``camofox``). The
    # one-time scope conversion treats them as the plugin's toolsets for "did core carry it" and turns
    # them off in the home: a saved platform list naming one names the plugin's toolsets instead, and
    # ``agent.disabled_toolsets`` takes them for platforms on a default composite.
    replaces_toolsets: tuple[str, ...] = ()
    # Core-era toolset names that resolved to the plugin's tools (core's ``hermes-yuanbao`` bundle: the
    # core tools plus the yb_* tools; ``hermes-gateway``, which included it). ``agent.disabled_toolsets``
    # naming one disabled those tools; neither name reaches them now, so the one-time scope conversion disables
    # the plugin's toolsets there too. Unlike *replaces_toolsets*, nothing else is turned off.
    legacy_toolsets: tuple[str, ...] = ()
    # The toolsets were not in core's CONFIGURABLE_TOOLSETS, so ``_recover_platform_native_toolsets`` re-added
    # them to *platform*'s own saved list whatever it named: they stay on there.
    native_on_own_platform: bool = False
    # Gateway platform the plugin ships: a running gateway serves it only after a restart.
    platform: str = ""
    # Channel ownership core declared for that platform, kept while the plugin is absent (migration
    # pending, declined, failed) so a channel-less profile clone still strips the source's identity
    # (hermes_cli/profile_channels.py): the env whose presence enabled the adapter, and the env
    # prefixes it shared with the feature's tools (stripped only when the source runs the adapter).
    enable_env: tuple[str, ...] = ()
    channel_env_prefixes: tuple[str, ...] = ()
    # Top-level command the plugin registers in place of core's ``hermes auth <cli>`` login
    # (``hermes <cli> login|status|logout``); :func:`moved_command_hint` points the old spelling at it.
    cli: str = ""
    # Top-level command the plugin registers: core's own command kept under its name (``hermes
    # import-agent``), or in place of core's nested ``old_command`` (``hermes mcp serve`` -> ``hermes
    # mcp-serve``); :func:`moved_command_hint` points the old spelling at it.
    command: str = ""
    old_command: str = ""
    # Other top-level commands core shipped that the same plugin now registers (``hermes claw``, the
    # OpenClaw migration's spelling before ``hermes import-agent openclaw``); hinted like *command*.
    old_cli: tuple[str, ...] = ()
    # Key of the bundled plugin core shipped (``observability/langfuse``). It stays an alias of the
    # catalog plugin in ``plugins.enabled`` / ``plugins.disabled`` (the loader's gate, an
    # administrator's pinned list) and for every `hermes plugins <verb>` (:func:`legacy_plugin_alias`).
    plugin_key: str = ""
    # Other names that bundled plugin was listed under (its manifest ``name:``, ``yuanbao-platform``): the
    # same alias as *plugin_key*, so core's old disable keeps holding for the catalog plugin.
    plugin_names: tuple[str, ...] = ()
    # ``terminal.backend`` value the plugin registers: unknown-backend errors name the install command.
    terminal_backend: str = ""
    # Config schema version that shipped without the feature, for a row whose conversion changes what a
    # home runs (``replaces_toolsets``): only a home from before it ran the core feature, so the row fires
    # only while the home's config is below it or when that version's config step found the feature in
    # use (:func:`record_core_use`). A newer home that sets the plugin up itself keeps core's toolsets.
    left_at: int = 0
    # A Hermes Labs plugin (needs *left_at*): its code is downloaded automatically only for a home that proves
    # it ran the core feature, a config.yaml stamped below *left_at* or whose step there found it in use. A
    # missing or unstamped config.yaml is no proof (a new home whose setup wrote only .env looks the same): there
    # only the gateway's own record from core's time is (:func:`homes.core_ran_platform`). Without one that home,
    # like every newer one, is told the install command.
    labs: bool = False
    # Provider ids and aliases the plugin's model-provider profiles register. A name nothing resolves to
    # gets :func:`provider_install_hint` appended to its "unknown provider" error, runtime resolution
    # installs the plugin first for a home that uses it (:func:`recover_for_provider`), and those names
    # never resolve through another rung (the models.dev catalog) while the plugin is not loaded.
    providers: tuple[str, ...] = ()
    # Env names the plugin's providers read that core kept profile-managed: scrubbed when inherited but
    # absent from the profile's .env (env_loader._PROFILE_MANAGED_ENV_KEYS) and routed to .env by `hermes
    # config set` (config._EXTRA_ENV_KEYS). Read statically: env_loader runs before provider discovery.
    profile_env: tuple[str, ...] = ()
    # The subset of those names that choose an executable or its argv: the generic env writers refuse them
    # on every home (:func:`launch_env_names`), as core did. A loaded plugin's profile declares them itself;
    # a home whose plugin is absent, disabled, failed to load or quarantined would otherwise accept a value
    # that runs as the provider's binary once the plugin loads.
    launch_env: tuple[str, ...] = ()
    # Hosts the plugin's providers serve (a host covers its subdomains). Core attached their wire quirks by
    # host for any provider name, so a home with a route at one (a ``custom`` endpoint included) uses the
    # feature (:func:`feature_in_use`), and a request rejected there names the install
    # (:func:`host_install_hint`).
    hosts: tuple[str, ...] = ()
    # (home, *, process_env=False) -> str: one more sentence for every migration outcome in *home* (a
    # credential source core read that the plugin does not, and the command that replaces it), "" = none.
    notice: Callable[..., str] = _no_notice
    # Same shape: said once per home, when the row's one-time toolset-scope conversion runs, whatever the install
    # outcome (a plugin the default installer placed earlier gets no outcome line to carry *notice*).
    converted_notice: Callable[..., str] = _no_notice


def _labs_platform(platform: str, label: str, *, left_at: int, cred_sets: tuple, **fields) -> LeftCoreFeature:
    """The row of a bundled gateway platform that left core for a Hermes Labs plugin of the same name at config
    version *left_at*. Core ran it for a home whose block is on or that has one of *cred_sets*
    (:func:`platform_in_use`), and its ``hermes-<platform>`` toolset carried only core tools."""
    keys = (f"platforms/{platform}", f"{platform}-platform")
    return LeftCoreFeature(
        plugin=platform, label=label, platform=platform, plugin_key=keys[0], plugin_names=keys[1:],
        in_use=platform_in_use(platform, plugin_keys=keys, cred_sets=cred_sets, toolsets=(f"hermes-{platform}",)),
        notice=labs_notice(label), left_at=left_at, labs=True, **fields)


LEFT_CORE: tuple[LeftCoreFeature, ...] = (
    LeftCoreFeature(
        plugin="homeassistant", label="Home Assistant", in_use=homeassistant_in_use,
        unchanged="HASS_TOKEN/HASS_URL, platforms.homeassistant and the ha_* tool names are unchanged",
        secret_env=("HASS_TOKEN",), private_env=("HASS_URL",),
        toolsets=("homeassistant",), off_platforms=("acp", "webhook"), platform="homeassistant",
        enable_env=("HASS_TOKEN",), channel_env_prefixes=("HASS_",),
    ),
    LeftCoreFeature(
        plugin="spotify", label="Spotify", in_use=spotify_in_use,
        unchanged="your Spotify login, the spotify toolset and the spotify_* tools are unchanged; "
                  "`hermes auth spotify` is now `hermes spotify login`",
        cli="spotify",
    ),
    LeftCoreFeature(
        plugin="langfuse", label="Langfuse", in_use=langfuse_in_use,
        unchanged="your Langfuse keys and HERMES_LANGFUSE_* settings are unchanged; the plugin is now "
                  "`langfuse` (was observability/langfuse)",
        secret_env=("HERMES_LANGFUSE_SECRET_KEY",),
        private_env=("HERMES_LANGFUSE_PUBLIC_KEY", "HERMES_LANGFUSE_BASE_URL"),
        plugin_key="observability/langfuse",
    ),
    LeftCoreFeature(
        # HERMES_MEET_REALTIME_KEY stays on local_env_policy's static secret list, as core had it.
        plugin="google-meet", label="Google Meet", in_use=google_meet_in_use, plugin_key="google_meet",
        unchanged="the meet_* tools, `hermes meet`, HERMES_MEET_* settings and your meeting files are unchanged; "
                  "the plugin is now `google-meet` (was google_meet)",
        command="meet", notice=_isolation_notice("the meet_* tools work but `hermes meet` is not available"),
    ),
    LeftCoreFeature(
        # MSGRAPH_CLIENT_SECRET / MSGRAPH_WEBHOOK_CLIENT_STATE stay on local_env_policy's static secret list.
        plugin="teams-pipeline", label="Teams meeting pipeline", in_use=teams_pipeline_in_use,
        plugin_key="teams_pipeline",
        unchanged="`hermes teams-pipeline`, MSGRAPH_* settings, platforms.teams.extra.meeting_pipeline and "
                  "teams_pipeline_store.json are unchanged; the plugin is now `teams-pipeline` (was teams_pipeline)",
        command="teams-pipeline",
        notice=_isolation_notice("the plugin cannot attach to the msgraph_webhook platform (platform handlers "
                                 "run only in-process), so Teams meeting notifications are not processed and "
                                 "`hermes teams-pipeline` is not available"),
    ),
    LeftCoreFeature(
        # MCP clients that launch `hermes mcp serve` are configured outside Hermes, so no home shows the
        # feature in use: nothing installs automatically, and the old spelling prints where it went.
        plugin="mcp-serve", label="Hermes as an MCP server", in_use=lambda home, **_: False,
        unchanged="the conversation tools keep their names; MCP clients change their args to [\"mcp-serve\"]",
        command="mcp-serve", old_command="hermes mcp serve",
    ),
    LeftCoreFeature(
        # CAMOFOX_URL is an address, not a credential: core kept it out of children only through its
        # `category: tool` OPTIONAL_ENV_VARS entry (the Tier 2 provider blocklist), as HASS_URL. The
        # bearer token is a credential.
        plugin="camofox", label="Camofox browser backend", in_use=camofox_in_use,
        unchanged="CAMOFOX_URL, the browser.camofox settings and the browser_navigate/browser_click/... tool "
                  "names are unchanged; they are the `camofox` toolset now, and core's `browser` toolset "
                  "(browser_exec) is turned off in this profile",
        secret_env=("CAMOFOX_API_KEY",), private_env=("CAMOFOX_URL",),
        toolsets=("camofox",), off_platforms=("webhook",), replaces_toolsets=("browser",), left_at=52,
    ),
    LeftCoreFeature(
        plugin="singularity", label="Singularity/Apptainer terminal backend", in_use=singularity_in_use,
        unchanged="terminal.backend: singularity, terminal.singularity_image (TERMINAL_SINGULARITY_IMAGE) "
                  "and the container_* limits are unchanged",
        terminal_backend="singularity",
    ),
    LeftCoreFeature(
        plugin="agent-importers", label="`hermes import-agent`", in_use=agent_imports_in_use,
        unchanged="`hermes import-agent`, its flags and your import-sync.json sync sources are unchanged",
        command="import-agent", old_cli=("claw",),
    ),
    LeftCoreFeature(
        # Core kept COPILOT_GITHUB_TOKEN and the two base-URL overrides out of children as provider env
        # (Tier 2: credentialed CLIs still get them); GH_TOKEN/GITHUB_TOKEN stay on core's static lists.
        plugin="github-copilot", label="GitHub Copilot", in_use=copilot_in_use,
        unchanged="your COPILOT_GITHUB_TOKEN / GH_TOKEN / GITHUB_TOKEN and `hermes auth add copilot` logins, model "
                  "names and copilot-acp settings are unchanged",
        private_env=("COPILOT_GITHUB_TOKEN", "COPILOT_API_BASE_URL", "COPILOT_ACP_BASE_URL"),
        providers=_COPILOT_API + _COPILOT_ACP, hosts=("githubcopilot.com", "models.github.ai"),
        profile_env=("HERMES_COPILOT_ACP_COMMAND", "HERMES_COPILOT_ACP_ARGS", "COPILOT_CLI_PATH",
                     "COPILOT_ACP_BASE_URL"),
        launch_env=("HERMES_COPILOT_ACP_COMMAND", "HERMES_COPILOT_ACP_ARGS", "COPILOT_CLI_PATH"),
        notice=copilot_relogin_notice,
    ),
    LeftCoreFeature(
        # Core keeps GOOGLE_API_KEY / GEMINI_API_KEY / GEMINI_BASE_URL in the Tier 2 provider blocklist;
        # Google AI Ultra OAuth tokens and DPoP key material stay stripped at Tier 1 even before the plugin loads.
        # ``hosts`` is intentionally omitted because ``google_in_use`` distinguishes native Gemini/Vertex Express
        # routes from OpenAI-compat ``/openai`` endpoints.
        plugin="google", label="Google (Gemini & Google AI Ultra)", in_use=google_in_use,
        plugin_key="model-providers/google",
        unchanged="your GOOGLE_API_KEY / GEMINI_API_KEY, Google AI Ultra sign-in and Gemini model settings are unchanged",
        secret_env=(
            "HERMES_GOOGLE_OAUTH_ACCESS_TOKEN",
            "HERMES_GOOGLE_OAUTH_REFRESH_TOKEN",
            "HERMES_GOOGLE_DPOP_PRIVATE_JWK",
        ),
        private_env=("GOOGLE_API_KEY", "GEMINI_API_KEY", "GEMINI_BASE_URL"),
        providers=_GOOGLE_PROVIDERS,
    ),
    LeftCoreFeature(
        # YUANBAO_APP_KEY (the legacy App ID name) stays on local_env_policy's own short list, as core had it.
        plugin="yuanbao", label="Yuanbao", in_use=yuanbao_in_use, plugin_key="platforms/yuanbao",
        plugin_names=("yuanbao-platform",),
        unchanged="YUANBAO_* settings, platforms.yuanbao, YUANBAO_HOME_CHANNEL and the yb_* tool names are unchanged",
        secret_env=("YUANBAO_APP_SECRET",),
        private_env=("YUANBAO_APP_ID", "YUANBAO_BOT_ID", "YUANBAO_WS_URL", "YUANBAO_API_DOMAIN", "YUANBAO_ROUTE_ENV",
                     "YUANBAO_DM_POLICY", "YUANBAO_DM_ALLOW_FROM", "YUANBAO_GROUP_POLICY", "YUANBAO_GROUP_ALLOW_FROM",
                     "YUANBAO_ALLOWED_USERS", "YUANBAO_ALLOW_ALL_USERS", "YUANBAO_HOME_CHANNEL",
                     "YUANBAO_HOME_CHANNEL_NAME"),
        toolsets=("yuanbao",), own_platform_only=True,
        legacy_toolsets=("hermes-yuanbao", "hermes-gateway"),
        platform="yuanbao", enable_env=("YUANBAO_APP_ID", "YUANBAO_APP_SECRET"), notice=labs_notice("Yuanbao"),
    ),
    LeftCoreFeature(
        # The strip set is core's: CLIENT_SECRET as a secret, the rest as provider env (Tier 2), as on main.
        plugin="dingtalk", label="DingTalk", in_use=dingtalk_in_use, plugin_key="platforms/dingtalk",
        plugin_names=("dingtalk-platform",),
        unchanged="DINGTALK_* settings, platforms.dingtalk and DINGTALK_HOME_CHANNEL are unchanged",
        secret_env=("DINGTALK_CLIENT_SECRET",),
        private_env=("DINGTALK_CLIENT_ID", "DINGTALK_ALLOWED_USERS", "DINGTALK_HOME_CHANNEL",
                     "DINGTALK_HOME_CHANNEL_NAME", "DINGTALK_WEBHOOK_URL"),
        platform="dingtalk", enable_env=("DINGTALK_CLIENT_ID", "DINGTALK_CLIENT_SECRET"), notice=labs_notice("DingTalk"),
        left_at=55, labs=True,  # a home that cannot prove it ran core's DingTalk is told the install command
    ),
    # One plugin ships both WeCom platforms, so two rows share ``plugin``: whichever a home uses installs
    # it once (the install and v55 use markers are per plugin). ``hermes-wecom`` / ``hermes-wecom-callback`` carried
    # only core tools, so there is no toolset scope to keep.
    LeftCoreFeature(
        plugin="wecom", label="WeCom", in_use=wecom_in_use, plugin_key="platforms/wecom",
        plugin_names=("wecom-platform",),
        unchanged="WECOM_* settings, platforms.wecom and WECOM_HOME_CHANNEL are unchanged",
        secret_env=("WECOM_SECRET",),
        private_env=("WECOM_BOT_ID", "WECOM_WEBSOCKET_URL", "WECOM_ALLOWED_USERS", "WECOM_HOME_CHANNEL"),
        platform="wecom", enable_env=("WECOM_BOT_ID", "WECOM_SECRET"), notice=labs_notice("WeCom"),
        left_at=55, labs=True,  # as DingTalk: a home that cannot prove it ran core's WeCom is told the command
    ),
    LeftCoreFeature(
        plugin="wecom", label="WeCom callback", in_use=wecom_callback_in_use, plugin_key="platforms/wecom",
        plugin_names=("wecom-platform",),
        unchanged="WECOM_CALLBACK_* settings and platforms.wecom_callback are unchanged",
        secret_env=("WECOM_CALLBACK_CORP_SECRET", "WECOM_CALLBACK_TOKEN", "WECOM_CALLBACK_ENCODING_AES_KEY"),
        private_env=("WECOM_CALLBACK_CORP_ID", "WECOM_CALLBACK_AGENT_ID"),
        platform="wecom_callback", enable_env=("WECOM_CALLBACK_CORP_ID", "WECOM_CALLBACK_CORP_SECRET"),
        notice=labs_notice("WeCom"), left_at=55, labs=True,
    ),
    # Raft: core ran the adapter on RAFT_PROFILE alone. Nothing secret: the Raft CLI holds its own login, and
    # core never stripped RAFT_PROFILE from children.
    _labs_platform(
        "raft", "Raft", left_at=66, cred_sets=((("bridge_token", "RAFT_PROFILE"),), (("enabled",),)),
        unchanged="RAFT_PROFILE and platforms.raft are unchanged", enable_env=("RAFT_PROFILE",),
    ),
    LeftCoreFeature(
        plugin="weixin", label="Weixin", in_use=weixin_in_use, plugin_key="platforms/weixin",
        plugin_names=("weixin-platform",),
        unchanged="WEIXIN_* settings, platforms.weixin, WEIXIN_HOME_CHANNEL, the QR-login account files and "
                  "`hermes gateway setup` are unchanged",
        secret_env=("WEIXIN_TOKEN",),
        private_env=("WEIXIN_ACCOUNT_ID", "WEIXIN_ALLOWED_USERS", "WEIXIN_ALLOW_ALL_USERS", "WEIXIN_BASE_URL",
                     "WEIXIN_CDN_BASE_URL", "WEIXIN_DM_POLICY", "WEIXIN_GROUP_ALLOWED_USERS", "WEIXIN_GROUP_POLICY",
                     "WEIXIN_HOME_CHANNEL", "WEIXIN_HOME_CHANNEL_NAME", "WEIXIN_SPLIT_MULTILINE_MESSAGES"),
        platform="weixin", enable_env=("WEIXIN_ACCOUNT_ID", "WEIXIN_TOKEN"), notice=_weixin_notice,
    ),
    # SimpleX: the daemon URL alone ran the adapter and the standalone sender. No credential: the daemon holds
    # the SimpleX profile. The strip set is core's (its manifest's names).
    _labs_platform(
        "simplex", "SimpleX Chat", left_at=66, cred_sets=((("ws_url", "SIMPLEX_WS_URL"),),),
        unchanged="SIMPLEX_* settings, platforms.simplex and SIMPLEX_HOME_CHANNEL are unchanged",
        private_env=("SIMPLEX_WS_URL", "SIMPLEX_ALLOWED_USERS", "SIMPLEX_ALLOW_ALL_USERS", "SIMPLEX_AUTO_ACCEPT",
                     "SIMPLEX_GROUP_ALLOWED", "SIMPLEX_HOME_CHANNEL", "SIMPLEX_HOME_CHANNEL_NAME",
                     "HERMES_SIMPLEX_TEXT_BATCH_DELAY"),
        enable_env=("SIMPLEX_WS_URL",),
    ),
    # IRC: server and channel ran both the adapter and the standalone sender (the nickname has a default). The strip
    # set is core's (its manifest's names).
    _labs_platform(
        "irc", "IRC", left_at=68, cred_sets=((("server", "IRC_SERVER"), ("channel", "IRC_CHANNEL")),),
        unchanged="IRC_* settings, platforms.irc and IRC_HOME_CHANNEL are unchanged",
        secret_env=("IRC_SERVER_PASSWORD", "IRC_NICKSERV_PASSWORD"),
        private_env=("IRC_SERVER", "IRC_CHANNEL", "IRC_NICKNAME", "IRC_PORT", "IRC_USE_TLS", "IRC_ALLOWED_USERS",
                     "IRC_ALLOW_ALL_USERS", "IRC_HOME_CHANNEL"),
        enable_env=("IRC_SERVER", "IRC_CHANNEL"),
    ),
    LeftCoreFeature(
        # QQ_STT_API_KEY stays on local_env_policy's own short list, as core had it. QQ_* channel ownership
        # stays profile_channels' ``qqbot`` alias prefix: no tool shares it.
        plugin="qqbot", label="QQ Bot", in_use=qqbot_in_use, plugin_key="platforms/qqbot",
        plugin_names=("qqbot-platform",),
        unchanged="QQ_*/QQBOT_* settings, platforms.qqbot and QQBOT_HOME_CHANNEL are unchanged",
        secret_env=("QQ_CLIENT_SECRET",),
        private_env=("QQ_APP_ID", "QQ_ALLOWED_USERS", "QQ_GROUP_ALLOWED_USERS", "QQ_ALLOW_ALL_USERS",
                     "QQBOT_HOME_CHANNEL", "QQBOT_HOME_CHANNEL_NAME", "QQBOT_HOME_CHANNEL_THREAD_ID",
                     "QQ_MARKDOWN_SUPPORT", "QQ_SANDBOX", "QQ_PORTAL_HOST", "QQ_STT_BASE_URL", "QQ_STT_MODEL"),
        platform="qqbot", enable_env=("QQ_APP_ID", "QQ_CLIENT_SECRET"),
    ),
    # SMS: core's sender worked on these three. The webhook adapter also needs SMS_WEBHOOK_URL, but a home that only
    # sends (cron ``deliver=sms``, ``hermes send``) used it too. TWILIO_* is shared with the telephony skill: a
    # profile clone strips it with the channel only when the source runs the adapter. The strip set is core's.
    _labs_platform(
        "sms", "SMS (Twilio)", left_at=66,
        cred_sets=((("", "TWILIO_ACCOUNT_SID"), ("api_key", "TWILIO_AUTH_TOKEN"), ("", "TWILIO_PHONE_NUMBER")),),
        unchanged="TWILIO_* and SMS_* settings, platforms.sms and SMS_HOME_CHANNEL are unchanged",
        secret_env=("TWILIO_AUTH_TOKEN",),
        private_env=("TWILIO_ACCOUNT_SID", "TWILIO_PHONE_NUMBER", "SMS_ALLOWED_USERS", "SMS_HOME_CHANNEL"),
        enable_env=("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN"), channel_env_prefixes=("TWILIO_",),
    ),
    LeftCoreFeature(
        # FEISHU_ENCRYPT_KEY / FEISHU_VERIFICATION_TOKEN stay on local_env_policy's own short list, as core had them.
        plugin="feishu", label="Feishu / Lark", in_use=feishu_in_use, plugin_key="platforms/feishu",
        plugin_names=("feishu-platform",),
        unchanged=("FEISHU_* settings, platforms.feishu, FEISHU_HOME_CHANNEL and the feishu_doc_read / "
                   "feishu_drive_* tool names are unchanged"),
        secret_env=("FEISHU_APP_SECRET", "FEISHU_ENCRYPT_KEY", "FEISHU_VERIFICATION_TOKEN"),
        private_env=FEISHU_PRIVATE_ENV,
        toolsets=("feishu_doc", "feishu_drive"), own_platform_only=True,
        legacy_toolsets=("hermes-feishu", "hermes-gateway"), native_on_own_platform=True,
        platform="feishu", enable_env=("FEISHU_APP_ID", "FEISHU_APP_SECRET"),
        converted_notice=_feishu_override_notice,
    ),
)


def _derive_off_platforms(rows: tuple[LeftCoreFeature, ...]) -> tuple[LeftCoreFeature, ...]:
    """*rows* with each ``own_platform_only`` row's ``off_platforms`` filled in: every platform core knows and
    every platform a row in *rows* moved out of core, minus the row's own. A third-party plugin platform core
    never knew stays uncovered."""
    moved = tuple(row.platform for row in rows if row.platform)
    return tuple(replace(row, off_platforms=_core_platforms_except(row.platform, *moved))
                 if row.own_platform_only else row for row in rows)


LEFT_CORE = _derive_off_platforms(LEFT_CORE)


def legacy_bundle_toolsets(name: str) -> tuple[str, ...]:
    """The plugin toolsets core's ``hermes-<platform>`` bundle *name* carried for a platform that left core
    with tools (``hermes-feishu`` -> feishu_doc, feishu_drive); () for any other name."""
    return next((f.toolsets for f in LEFT_CORE
                 if f.platform and f.toolsets and f"hermes-{f.platform}" == name and name in f.legacy_toolsets), ())


def feature_notice(feature: LeftCoreFeature, home: Path, *, process_env: bool = False) -> str:
    """What every outcome for *home* adds: for a platform, that host isolation keeps it off
    (:func:`~homes.adapter_isolation_notice`), then the row's own :attr:`~LeftCoreFeature.notice`."""
    off = adapter_isolation_notice(home, feature.label) if feature.platform else ""
    return " ".join(part for part in (off, feature.notice(home, process_env=process_env)) if part)


def feature_in_use(feature: LeftCoreFeature, home: Path, *, process_env: bool = False) -> bool:
    """*home* uses *feature*: its :attr:`~LeftCoreFeature.in_use` predicate, or a configured route at one of
    its :attr:`~LeftCoreFeature.hosts` (:func:`routes_at_hosts`)."""
    return feature.in_use(home, process_env=process_env) or bool(feature.hosts and routes_at_hosts(home, feature.hosts))
