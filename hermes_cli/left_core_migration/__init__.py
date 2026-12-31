"""Move a home onto the catalog plugin of a feature that left core.

A feature (gateway platform, toolset, bundled plugin) that moves from core into a standalone catalog
plugin keeps its names, config keys and env vars, so migrating is only "install the plugin". Each row of
:data:`LEFT_CORE` names the catalog plugin and a read-only predicate "does this home use it". The
contract is the one memory providers established (``memory_provider_migration``, whose helpers this
reuses; memory is not a row because its plugin name comes from ``memory.provider``, not a table):

* ``hermes update`` installs the plugin for every profile home sharing the venv that uses the feature.
* Agent start and gateway start retry once per process for the active home (Desktop users update
  through the app and never run ``hermes update``), honouring ``security.allow_lazy_installs``, and
  again in that process when the home's ``.env`` or config.yaml changed since (credentials added to a
  served profile after boot).
* After a failed attempt (catalog miss or unreachable, failed install) agent starts skip the row for
  an hour, doubling with each further failure up to a week, so an offline
  machine pays the network round trip once, not on every ``hermes chat``, and a home whose install
  cannot succeed stops failing every hour. ``hermes update`` and a gateway start (the user starting or
  restarting the gateway to serve the platform) always retry.
* A home gets the plugin automatically at most once, by this migrator or the default-plugin installer
  (``_left_core_installed`` / ``_default_plugins_installed`` in its config.yaml): ``hermes plugins remove``
  afterwards is the user's choice and sticks.
* Installs hold the default-plugin installer's machine lock (``default_plugins.installer_lock``) and
  re-check the home after taking it, so a gateway start beside the detached default-plugin child installs
  a plugin once and never reports the other installer's tree as a failure.

Installs go through the normal catalog install path at the reviewed pin (kill list, dependency
constraints, enable). Unattended dependency consent covers only these rows: the feature shipped in
core, so its users already accepted its dependencies. Agent/gateway start always installs with it
(nothing can answer a prompt there); ``hermes update`` in a terminal still asks. Every outcome
reaches the user (terminal, Desktop, chat); an outcome no terminal shows waits in the home for its next
turn someone sees (:func:`claim_kept_notices`).

Modules:

* ``homes``: read-only reads of one home (config, platform blocks, ``.env``, plugin lists and trees).
* ``platform_use``: gateway-platform "this home uses it" predicates and their notices.
* ``feature_use``: predicates for bundled plugins, the Singularity backend, agent imports and Camofox.
* ``provider_use``: inference-provider and host predicates over every route a home configures.
* ``rows``: :class:`LeftCoreFeature` and the :data:`LEFT_CORE` table.
* ``hints``: install hints and reserved names other modules print or check.
* ``locks``: installer-lock wait budgets and :func:`installs_held`.
* ``notices``: kept and deferred outcome notices.
* ``migrate``: installing the plugins: ``hermes update`` migration and the start/first-use recovery.
"""

from __future__ import annotations

from hermes_cli.left_core_migration.homes import left_core_unfinished, platform_configured_on, plugin_present
from hermes_cli.left_core_migration.platform_use import (
    CredField, FEISHU_PRIVATE_ENV, dingtalk_in_use, feishu_in_use, homeassistant_in_use, platform_in_use,
    qqbot_in_use, wecom_callback_in_use, wecom_in_use, weixin_in_use, yuanbao_in_use,
)
from hermes_cli.left_core_migration.feature_use import (
    agent_imports_in_use, camofox_in_use, google_meet_in_use, langfuse_in_use, singularity_in_use, spotify_in_use,
    teams_pipeline_in_use, teams_pipeline_selected,
)
from hermes_cli.left_core_migration.provider_use import (
    copilot_in_use, copilot_relogin_notice, google_in_use, providers_selected, routes_at_hosts,
)
from hermes_cli.left_core_migration.rows import (
    LEFT_CORE, LEFT_CORE_TERMINAL_KEYS, LeftCoreFeature, feature_in_use, legacy_bundle_toolsets,
)
from hermes_cli.left_core_migration.hints import (
    host_install_hint, launch_env_names, legacy_plugin_alias, legacy_plugin_keys, moved_command_hint,
    moved_plugin_hint, platform_home_env_var, platform_install_command, platform_install_hint, profile_env_names,
    provider_install_hint, provider_left_core, retired_platform_keys, terminal_backend_install_hint,
)
from hermes_cli.left_core_migration.locks import gateway_start_lock_budget, installs_held, startup_lock_wait
from hermes_cli.left_core_migration.notices import (
    claim_kept_notices,
    defer_startup_notice,
    drop_kept_notices,
    keep_startup_notice,
)
from hermes_cli.left_core_migration.migrate import (
    migrate_all_homes, migrate_home, record_core_use, recover_at_startup, recover_for_command, recover_for_platform,
    recover_for_provider, serve_notices_on_stderr, settings_fingerprint,
)

__all__ = [
    "FEISHU_PRIVATE_ENV",
    "LEFT_CORE",
    "LEFT_CORE_TERMINAL_KEYS",
    "CredField",
    "LeftCoreFeature",
    "agent_imports_in_use",
    "camofox_in_use",
    "claim_kept_notices",
    "copilot_in_use",
    "copilot_relogin_notice",
    "defer_startup_notice",
    "dingtalk_in_use",
    "drop_kept_notices",
    "feature_in_use",
    "feishu_in_use",
    "gateway_start_lock_budget",
    "google_in_use",
    "google_meet_in_use",
    "homeassistant_in_use",
    "host_install_hint",
    "installs_held",
    "keep_startup_notice",
    "langfuse_in_use",
    "launch_env_names",
    "left_core_unfinished",
    "legacy_bundle_toolsets",
    "legacy_plugin_alias",
    "legacy_plugin_keys",
    "migrate_all_homes",
    "migrate_home",
    "moved_command_hint",
    "moved_plugin_hint",
    "platform_configured_on",
    "platform_home_env_var",
    "platform_in_use",
    "platform_install_command",
    "platform_install_hint",
    "plugin_present",
    "profile_env_names",
    "provider_install_hint",
    "provider_left_core",
    "providers_selected",
    "qqbot_in_use",
    "record_core_use",
    "recover_at_startup",
    "recover_for_command",
    "recover_for_platform",
    "recover_for_provider",
    "retired_platform_keys",
    "routes_at_hosts",
    "serve_notices_on_stderr",
    "settings_fingerprint",
    "singularity_in_use",
    "spotify_in_use",
    "startup_lock_wait",
    "teams_pipeline_in_use",
    "teams_pipeline_selected",
    "terminal_backend_install_hint",
    "wecom_callback_in_use",
    "wecom_in_use",
    "weixin_in_use",
    "yuanbao_in_use",
]
