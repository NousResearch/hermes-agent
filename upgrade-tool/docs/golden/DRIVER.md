# Actual settle calls

The release plan is checked against check_passes.py. Floor has no incoming target plan; it uses the next startup plan without notepad. Calls are direct tagged entry positions, including failed attempts. A successful opener can be a no-op. Partial probes are NOT EXERCISED for the full operation. No successful row certifies all underlying branches. Fresh roots have no fixture profile. Per-process logs include call order and root/profile selection.

Offline boundaries: no platform clients, outbound send, plugin installation, consent, model, jobs dispatch or GUI. Channel discovery uses an inert Telegram adapter (session fallback); scoped channel clock 2026-01-01 prevents an otherwise unconditional timestamp rewrite. No adapters on fresh. Session DB health heartbeat suppressed, not gateway intent. Plugin catalogue fetch returns unavailable. Relay validation disabled. 1.0.1+ startup uses the real recovery mixin with plugin/relay registration, provisioning, rewiring, hook discovery, checkpoint PID recovery and stuck-loop actions disabled. Socket audit rejects nonloopback Python connects/sendto/resolution.

Witness limits: root/profile driver calls are independent fixture invocations, not a single real multiplexer's opens. `delivery-ledger` rows therefore do not establish per-profile ledger placement under multiplex. Direct historical `worker-retag` and `api-compaction` helper calls are SQL witnesses only: they do not witness the default spawn or successful primary API publication. `reset-reopen` has no selected reset parent in these fixtures; an actual startup stale-route reopen, if selected by the tagged loader, belongs to `route-load`. No fixture induces the live profile-scoped `session.resume` miss required by `resume-import`; a legacy resume file is not the input.

Pilot warning: prior to the explicit catalogue stub, isolated development trials invoked default_entries() with a live catalogue fallback. This was an incorrect network-capable call; bubblewrap network was unshared. These trials are excluded. Earlier unstable trials rewrote gateway_state.json with PID and timestamps; details under pilots/unstable. A duplicate-key 0.21.5 diagonal is retained separately under negative-duplicate because real 0.21.6 refuses the YAML.

## 0.20.0 (v2026.8.3)

26/36 exercised; 0 failed; 10 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.3:hermes_cli/config.py:867|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.3:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.3:hermes_cli/profiles.py:1229|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.3:hermes_cli/config.py:2150|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.3:hermes_cli/env_loader.py:355|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.3:hermes_cli/config.py:840|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.3:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.3:tools/checkpoint_manager.py:373|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.3:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.3:hermes_cli/auth.py:1172|
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.3:agent/credential_pool.py:2960|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.3:gateway/pairing.py:421; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.3:gateway/pairing.py:366|
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.3:agent/proxy_sources/iron_proxy.py:365|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.3:hermes_state.py:1906; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.3:hermes_state_search.py:270; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.3:hermes_state_search.py:82|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.3:hermes_cli/kanban_db.py:2149; `hermes_cli.kanban_db:init_db` v2026.8.3:hermes_cli/kanban_db.py:2296|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.3:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.3:cron/executions.py:32; `cron.executions:_transaction` v2026.8.3:cron/executions.py:65|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.3:gateway/platforms/api_server.py:780|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.3:agent/verification_evidence.py:63; `agent.verification_evidence:_ensure_schema` v2026.8.3:agent/verification_evidence.py:101|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.3:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.3:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.3:hermes_cli/observability/shared_metrics.py:46|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.3:gateway/session.py:1214; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.3:gateway/session.py:1297; `hermes_state:SessionDB.close` v2026.8.3:hermes_state.py:2716|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.3:hermes_state.py:8468|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.3:gateway/delivery_ledger.py:236|
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.3:cron/jobs.py:1013|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.3:cron/jobs.py:2155|
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.3:cron/suggestions.py:76|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.3:hermes_state.py:8433|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.3:hermes_state.py:3606|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.3:agent/prompt_builder.py:1584|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.3:gateway/channel_directory.py:142|

## 0.20.1 (v2026.8.13)

27/37 exercised; 0 failed; 10 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.13:hermes_cli/config.py:869|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.13:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.13:hermes_cli/profiles.py:1269|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.13:hermes_cli/config.py:2217|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.13:hermes_cli/env_loader.py:363|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.13:hermes_cli/config.py:842|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.13:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.13:tools/checkpoint_manager.py:373|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.13:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.13:hermes_cli/auth.py:1253|
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.13:agent/credential_pool.py:3115|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.13:gateway/pairing.py:421; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.13:gateway/pairing.py:366|
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.13:agent/proxy_sources/iron_proxy.py:365|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.13:hermes_state.py:2797; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.13:hermes_state_search.py:345; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.13:hermes_state_search.py:96|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.13:hermes_cli/kanban_db.py:2307; `hermes_cli.kanban_db:init_db` v2026.8.13:hermes_cli/kanban_db.py:2464|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.13:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.13:cron/executions.py:32; `cron.executions:_transaction` v2026.8.13:cron/executions.py:65|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.8.13:cron/notepad.py:46; `cron.notepad:_transaction` v2026.8.13:cron/notepad.py:63|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.13:gateway/platforms/api_server.py:829|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.13:agent/verification_evidence.py:63; `agent.verification_evidence:_ensure_schema` v2026.8.13:agent/verification_evidence.py:101|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.13:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.13:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.13:hermes_cli/observability/shared_metrics.py:50|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.13:gateway/session.py:1246; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.13:gateway/session.py:1337; `hermes_state:SessionDB.close` v2026.8.13:hermes_state.py:3916|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.13:hermes_state.py:10717|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.13:gateway/delivery_ledger.py:236|
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.13:cron/jobs.py:1078|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.13:cron/jobs.py:2620|
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.13:cron/suggestions.py:76|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.13:hermes_state.py:10682|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.13:hermes_state.py:5280|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.13:agent/prompt_builder.py:1717|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.13:gateway/channel_directory.py:142|

## 0.20.2 (v2026.8.16)

27/38 exercised; 0 failed; 11 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.16:hermes_cli/config.py:869|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.16:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.16:hermes_cli/profiles.py:1269|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.16:hermes_cli/config.py:2255|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.16:hermes_cli/env_loader.py:363|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.16:hermes_cli/config.py:842|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.16:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.16:tools/checkpoint_manager.py:373|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.16:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.16:hermes_cli/auth.py:1280|
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.16:agent/credential_pool.py:3132|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.16:gateway/pairing.py:421; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.16:gateway/pairing.py:366|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.16:agent/proxy_sources/iron_proxy.py:365|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.16:hermes_state.py:3191; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.16:hermes_state_search.py:345; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.16:hermes_state_search.py:96|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.16:hermes_cli/kanban_db.py:2327; `hermes_cli.kanban_db:init_db` v2026.8.16:hermes_cli/kanban_db.py:2501|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.16:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.16:cron/executions.py:36; `cron.executions:_transaction` v2026.8.16:cron/executions.py:69|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.8.16:cron/notepad.py:46; `cron.notepad:_transaction` v2026.8.16:cron/notepad.py:63|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.16:gateway/platforms/api_server.py:829|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.16:agent/verification_evidence.py:67; `agent.verification_evidence:_ensure_schema` v2026.8.16:agent/verification_evidence.py:105|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.16:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.16:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.16:hermes_cli/observability/shared_metrics.py:50|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.16:gateway/session.py:1246; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.16:gateway/session.py:1337; `hermes_state:SessionDB.close` v2026.8.16:hermes_state.py:4318|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.16:hermes_state.py:12154|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.16:gateway/delivery_ledger.py:252|
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.16:cron/jobs.py:1160|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.16:cron/jobs.py:2816|
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.16:cron/suggestions.py:76|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.16:hermes_state.py:12101|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.16:hermes_state.py:5954|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.16:agent/prompt_builder.py:1742|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.16:gateway/channel_directory.py:142|

## 0.20.3 (v2026.8.16.2)

27/39 exercised; 0 failed; 12 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.16.2:hermes_cli/config.py:869|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.16.2:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.16.2:hermes_cli/profiles.py:1269|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.16.2:hermes_cli/config.py:2255|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.16.2:hermes_cli/env_loader.py:363|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.16.2:hermes_cli/config.py:842|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.16.2:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.16.2:tools/checkpoint_manager.py:427|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.16.2:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.16.2:hermes_cli/auth.py:1280|
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.16.2:agent/credential_pool.py:3132|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.16.2:gateway/pairing.py:421; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.16.2:gateway/pairing.py:366|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.16.2:agent/proxy_sources/iron_proxy.py:365|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.16.2:hermes_state.py:3222; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.16.2:hermes_state_search.py:345; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.16.2:hermes_state_search.py:96|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.16.2:hermes_cli/kanban_db.py:2327; `hermes_cli.kanban_db:init_db` v2026.8.16.2:hermes_cli/kanban_db.py:2501|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.16.2:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.16.2:cron/executions.py:36; `cron.executions:_transaction` v2026.8.16.2:cron/executions.py:69|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.8.16.2:cron/notepad.py:46; `cron.notepad:_transaction` v2026.8.16.2:cron/notepad.py:63|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.16.2:gateway/platforms/api_server.py:829|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.16.2:agent/verification_evidence.py:67; `agent.verification_evidence:_ensure_schema` v2026.8.16.2:agent/verification_evidence.py:105|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.16.2:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.16.2:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.16.2:hermes_cli/observability/shared_metrics.py:50|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.16.2:gateway/session.py:1246; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.16.2:gateway/session.py:1337; `hermes_state:SessionDB.close` v2026.8.16.2:hermes_state.py:4387|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.16.2:hermes_state.py:12231|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.16.2:gateway/delivery_ledger.py:252|
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.16.2:cron/jobs.py:1289|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.16.2:cron/jobs.py:3019|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.16.2:cron/suggestions.py:76|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.16.2:hermes_state.py:12178|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.16.2:hermes_state.py:6013|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.16.2:agent/prompt_builder.py:1745|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.16.2:gateway/channel_directory.py:142|

## 0.20.4 (v2026.8.18)

31/43 exercised; 0 failed; 12 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.18:hermes_cli/config.py:877|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.18:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.18:hermes_cli/profiles.py:1269|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.18:hermes_cli/config.py:2263|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.18:hermes_cli/env_loader.py:363|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.18:hermes_cli/config.py:850|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.18:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.18:tools/checkpoint_manager.py:427|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.18:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.18:hermes_cli/auth.py:1280|
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.18:agent/credential_pool.py:3132|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.18:gateway/pairing.py:421; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.18:gateway/pairing.py:366|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.18:agent/proxy_sources/iron_proxy.py:365|
|install-identity|EXERCISED|root|`hermes_cli.web_server:_read_or_create_install_id` v2026.8.18:hermes_cli/web_server.py:3337|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.18:hermes_state.py:3222; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.18:hermes_state_search.py:345; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.18:hermes_state_search.py:96|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.18:hermes_cli/kanban_db.py:2327; `hermes_cli.kanban_db:init_db` v2026.8.18:hermes_cli/kanban_db.py:2501|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.18:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.18:cron/executions.py:36; `cron.executions:_transaction` v2026.8.18:cron/executions.py:69|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.8.18:cron/notepad.py:46; `cron.notepad:_transaction` v2026.8.18:cron/notepad.py:63|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.18:gateway/platforms/api_server.py:829|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.18:agent/verification_evidence.py:67; `agent.verification_evidence:_ensure_schema` v2026.8.18:agent/verification_evidence.py:105|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.18:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.18:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.18:hermes_cli/observability/shared_metrics.py:50|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.18:gateway/session.py:1253; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.18:gateway/session.py:1444; `gateway.session:SessionStore.close_all_db_handles` v2026.8.18:gateway/session.py:1381|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.18:hermes_state.py:12231|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.18:gateway/delivery_ledger.py:252|
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.18:cron/jobs.py:1289|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.18:cron/jobs.py:3019|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.18:cron/suggestions.py:76|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.18:hermes_state.py:12178|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.18:hermes_state.py:6013|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.18:agent/prompt_builder.py:1763|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.18:gateway/channel_directory.py:142|

## 0.20.5 (v2026.8.19)

31/43 exercised; 0 failed; 12 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.19:hermes_cli/config.py:899|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.19:tools/skills_sync.py:151|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.19:hermes_cli/profiles.py:1313|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.19:hermes_cli/config.py:2295|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.19:hermes_cli/env_loader.py:363|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.19:hermes_cli/config.py:872|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.19:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.19:tools/checkpoint_manager.py:427|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.19:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.19:hermes_cli/auth.py:1290|
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.19:agent/credential_pool.py:3132|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.19:gateway/pairing.py:421; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.19:gateway/pairing.py:366|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.19:agent/proxy_sources/iron_proxy.py:365|
|install-identity|EXERCISED|root|`hermes_cli.web_server:_read_or_create_install_id` v2026.8.19:hermes_cli/web_server.py:3338|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.19:hermes_state.py:3222; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.19:hermes_state_search.py:345; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.19:hermes_state_search.py:96|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.19:hermes_cli/kanban_db.py:2327; `hermes_cli.kanban_db:init_db` v2026.8.19:hermes_cli/kanban_db.py:2501|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.19:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.19:cron/executions.py:36; `cron.executions:_transaction` v2026.8.19:cron/executions.py:69|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.8.19:cron/notepad.py:46; `cron.notepad:_transaction` v2026.8.19:cron/notepad.py:63|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.19:gateway/platforms/api_server.py:837|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.19:agent/verification_evidence.py:67; `agent.verification_evidence:_ensure_schema` v2026.8.19:agent/verification_evidence.py:105|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.19:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.19:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.19:hermes_cli/observability/shared_metrics.py:50|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.19:gateway/session.py:1253; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.19:gateway/session.py:1444; `gateway.session:SessionStore.close_all_db_handles` v2026.8.19:gateway/session.py:1381|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.19:hermes_state.py:12259|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.19:gateway/delivery_ledger.py:252|
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.19:cron/jobs.py:1289|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.19:cron/jobs.py:3079|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.19:cron/suggestions.py:76|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.19:hermes_state.py:12206|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.19:hermes_state.py:6013|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.19:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.19:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.19:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.19:agent/prompt_builder.py:1828|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.19:gateway/channel_directory.py:142|

## 0.20.6 (v2026.8.27)

32/46 exercised; 0 failed; 14 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.27:hermes_cli/config.py:943|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.27:tools/skills_sync.py:160|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.27:hermes_cli/profiles.py:1358|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.27:hermes_cli/config.py:2340|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.27:hermes_cli/env_loader.py:363|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.27:hermes_cli/config.py:916|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.27:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.27:tools/checkpoint_manager.py:427|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.27:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.27:hermes_cli/auth.py:1348|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.27:agent/credential_pool.py:3195|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.27:gateway/pairing.py:451; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.27:gateway/pairing.py:396|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.27:agent/proxy_sources/iron_proxy.py:365|
|install-identity|EXERCISED|root|`hermes_cli.web_server:_read_or_create_install_id` v2026.8.27:hermes_cli/web_server.py:3529|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.27:hermes_state.py:4174; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.27:hermes_state_search.py:346; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.27:hermes_state_search.py:97|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.27:hermes_cli/kanban_db.py:2327; `hermes_cli.kanban_db:init_db` v2026.8.27:hermes_cli/kanban_db.py:2501|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.27:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.27:cron/executions.py:36; `cron.executions:_transaction` v2026.8.27:cron/executions.py:69; `cron.incidents:_initialize_schema` v2026.8.27:cron/incidents.py:81; `cron.incidents:_transaction` v2026.8.27:cron/incidents.py:113|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.8.27:cron/notepad.py:46; `cron.notepad:_transaction` v2026.8.27:cron/notepad.py:63|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.27:gateway/platforms/api_server.py:957|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.27:agent/verification_evidence.py:67; `agent.verification_evidence:_ensure_schema` v2026.8.27:agent/verification_evidence.py:105|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.27:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.27:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.27:hermes_cli/observability/shared_metrics.py:50|
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state:SessionDB.backfill_null_session_profiles` v2026.8.27:hermes_state.py:9388|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.27:gateway/session.py:1253; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.27:gateway/session.py:1454; `gateway.session:SessionStore.close_all_db_handles` v2026.8.27:gateway/session.py:1392|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.27:hermes_state.py:13859|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.27:gateway/delivery_ledger.py:309|
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.27:cron/jobs.py:1356|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.27:cron/jobs.py:3314|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.27:cron/suggestions.py:76|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.27:hermes_state.py:13806|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.27:hermes_state.py:7069|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.27:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.27:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.27:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.27:agent/prompt_builder.py:1739|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.27:gateway/channel_directory.py:142|

## 0.21.0 (v2026.8.31)

38/53 exercised; 0 failed; 15 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.8.31:hermes_cli/config.py:943|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.8.31:tools/skills_sync.py:160|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.8.31:hermes_cli/profiles.py:1419|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.8.31:hermes_cli/config.py:2532|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.8.31:hermes_cli/env_loader.py:363|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.8.31:hermes_cli/config.py:916|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.8.31:tools/skills_sync_client.py:954|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.8.31:tools/checkpoint_manager.py:427|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.8.31:hermes_cli/container_boot.py:214|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.8.31:hermes_cli/auth.py:1368|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.8.31:agent/credential_pool.py:3503|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.8.31:gateway/pairing.py:451; `gateway.pairing:_migrate_split_pairing_dirs` v2026.8.31:gateway/pairing.py:396|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.8.31:agent/proxy_sources/iron_proxy.py:365|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v2026.8.31:hermes_cli/install_identity.py:74|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.8.31:hermes_state.py:4807; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.8.31:hermes_state_search.py:348; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.8.31:hermes_state_search.py:99|
|board-open|EXERCISED|root|`hermes_cli.kanban_db:connect` v2026.8.31:hermes_cli/kanban_db.py:2338; `hermes_cli.kanban_db:init_db` v2026.8.31:hermes_cli/kanban_db.py:2512|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.8.31:hermes_cli/projects_db.py:155|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.8.31:cron/executions.py:38; `cron.executions:_transaction` v2026.8.31:cron/executions.py:71; `cron.incidents:_initialize_schema` v2026.8.31:cron/incidents.py:83; `cron.incidents:_transaction` v2026.8.31:cron/incidents.py:115|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.8.31:cron/notepad.py:48; `cron.notepad:_transaction` v2026.8.31:cron/notepad.py:65|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.8.31:gateway/platforms/api_server.py:962|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v2026.8.31:gateway/platforms/api_server_run_idempotency.py:34|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.8.31:agent/verification_evidence.py:67; `agent.verification_evidence:_ensure_schema` v2026.8.31:agent/verification_evidence.py:105|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.8.31:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.8.31:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.8.31:hermes_cli/observability/shared_metrics.py:50|
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state:SessionDB.backfill_null_session_profiles` v2026.8.31:hermes_state.py:10350|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.8.31:gateway/session.py:1253; `gateway.session:SessionStore._ensure_loaded_locked` v2026.8.31:gateway/session.py:1454; `gateway.session:SessionStore.close_all_db_handles` v2026.8.31:gateway/session.py:1392|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state:SessionDB.apply_telegram_topic_migration` v2026.8.31:hermes_state.py:14915|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.8.31:gateway/delivery_ledger.py:309|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v2026.8.31:gateway/hosted_rooms.py:1114|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v2026.8.31:gateway/hosted_room_driver.py:353|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v2026.8.31:gateway/hosted_room_replicas.py:62|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v2026.8.31:gateway/hosted_room_policy_checkpoint.py:43|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v2026.8.31:gateway/hosted_room_policy_checkpoint.py:440|
|room-adopt|NOT EXERCISED|no legacy membership||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.8.31:cron/jobs.py:1648|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.8.31:cron/jobs.py:3656|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.8.31:cron/suggestions.py:78|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.8.31:hermes_state.py:14862|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state:SessionDB.backfill_repo_roots` v2026.8.31:hermes_state.py:7868|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.31:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.31:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.8.31:plugins/hermes-achievements/dashboard/plugin_api.py:164|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.8.31:agent/prompt_builder.py:1763|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.8.31:gateway/channel_directory.py:142|

## 0.21.1 (v2026.9.7)

38/56 exercised; 0 failed; 18 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.9.7:hermes_cli/config.py:647|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.9.7:tools/skills_sync.py:112|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.9.7:hermes_cli/profiles.py:918|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.9.7:hermes_cli/config.py:1308|
|protected-model|NOT EXERCISED|no update snapshot||
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.9.7:hermes_cli/env_loader.py:240|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.9.7:hermes_cli/config.py:624|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.9.7:tools/skills_sync_client.py:269|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.9.7:tools/checkpoint_manager.py:357|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.9.7:hermes_cli/container_boot.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.9.7:hermes_cli/auth.py:621|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.9.7:agent/credential_pool.py:2712|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.9.7:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v2026.9.7:gateway/pairing.py:285|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.9.7:agent/proxy_sources/iron_proxy.py:162|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v2026.9.7:hermes_cli/install_identity.py:77|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.9.7:hermes_state.py:420; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.9.7:hermes_state_search.py:191; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.9.7:hermes_state_search.py:186|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v2026.9.7:hermes_cli/kanban_db_connect.py:667; `hermes_cli.kanban_db_connect:init_db` v2026.9.7:hermes_cli/kanban_db_connect.py:753|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.9.7:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.9.7:cron/executions.py:40; `cron.executions:_transaction` v2026.9.7:cron/executions.py:84; `cron.incidents:_initialize_schema` v2026.9.7:cron/incidents.py:59; `cron.incidents:_transaction` v2026.9.7:cron/incidents.py:86|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_transaction` v2026.9.7:cron/delivery_queue.py:80|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.9.7:cron/notepad.py:41; `cron.notepad:_transaction` v2026.9.7:cron/notepad.py:54|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.9.7:gateway/platforms/api_server.py:661|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v2026.9.7:gateway/platforms/api_server_run_idempotency.py:63|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.9.7:agent/verification_evidence.py:114; `agent.verification_evidence:_ensure_schema` v2026.9.7:agent/verification_evidence.py:151|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.9.7:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.9.7:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.9.7:hermes_cli/observability/shared_metrics.py:176|
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v2026.9.7:hermes_state_sessions.py:776|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.9.7:gateway/session.py:745; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v2026.9.7:gateway/session_persistence.py:258; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v2026.9.7:gateway/session_persistence.py:194|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v2026.9.7:hermes_state_telegram.py:110|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.9.7:gateway/delivery_ledger.py:328|
|room-open|NOT EXERCISED|hosted feature not configured||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v2026.9.7:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v2026.9.7:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v2026.9.7:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v2026.9.7:gateway/hosted_room_policy_checkpoint.py:279|
|room-adopt|NOT EXERCISED|no legacy membership||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.9.7:cron/jobs.py:1237|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.9.7:cron/jobs.py:2609|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.9.7:cron/suggestions.py:64|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.9.7:hermes_state.py:1249|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v2026.9.7:hermes_state_sessions.py:540|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.7:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.7:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.7:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|model-files|NOT EXERCISED|local runtime disabled; root only||
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.9.7:agent/prompt_builder.py:1195|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.9.7:gateway/channel_directory.py:131|

## 0.21.2 (v2026.9.11)

40/60 exercised; 0 failed; 20 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.9.11:hermes_cli/config.py:620|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.9.11:tools/skills_sync.py:112|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.9.11:hermes_cli/profiles.py:925|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v2026.9.11:hermes_cli/config_backups.py:72; `hermes_cli.config_backups:backups_dir` v2026.9.11:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.9.11:hermes_cli/config.py:1282|
|protected-model|NOT EXERCISED|no update snapshot||
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.9.11:hermes_cli/env_loader.py:256|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.9.11:hermes_cli/config.py:597|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.9.11:tools/skills_sync_client.py:269|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.9.11:tools/checkpoint_manager.py:357|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.9.11:hermes_cli/container_boot.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.9.11:hermes_cli/auth.py:651|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.9.11:agent/credential_pool.py:2715|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.9.11:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v2026.9.11:gateway/pairing.py:285|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.9.11:agent/proxy_sources/iron_proxy.py:162|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v2026.9.11:hermes_cli/install_identity.py:77|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.9.11:hermes_state.py:430; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.9.11:hermes_state_search.py:193; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.9.11:hermes_state_search.py:188|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v2026.9.11:hermes_cli/kanban_db_connect.py:667; `hermes_cli.kanban_db_connect:init_db` v2026.9.11:hermes_cli/kanban_db_connect.py:753|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.9.11:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.9.11:cron/executions.py:40; `cron.executions:_transaction` v2026.9.11:cron/executions.py:85; `cron.incidents:_initialize_schema` v2026.9.11:cron/incidents.py:59; `cron.incidents:_transaction` v2026.9.11:cron/incidents.py:86|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_transaction` v2026.9.11:cron/delivery_queue.py:80|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.9.11:cron/notepad.py:41; `cron.notepad:_transaction` v2026.9.11:cron/notepad.py:54|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.9.11:gateway/platforms/api_server.py:682|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v2026.9.11:gateway/platforms/api_server_run_idempotency.py:63|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.9.11:agent/verification_evidence.py:122; `agent.verification_evidence:_ensure_schema` v2026.9.11:agent/verification_evidence.py:159|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.9.11:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.9.11:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.9.11:hermes_cli/observability/shared_metrics.py:176|
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v2026.9.11:hermes_state_sessions.py:779|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.9.11:gateway/session.py:745; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v2026.9.11:gateway/session_persistence.py:258; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v2026.9.11:gateway/session_persistence.py:194|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v2026.9.11:hermes_state_telegram.py:110|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.9.11:gateway/delivery_ledger.py:328|
|room-open|NOT EXERCISED|hosted feature not configured||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v2026.9.11:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v2026.9.11:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v2026.9.11:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v2026.9.11:gateway/hosted_room_policy_checkpoint.py:279|
|room-adopt|NOT EXERCISED|no legacy membership||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.9.11:cron/jobs.py:1237|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.9.11:cron/jobs.py:2662|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.9.11:cron/suggestions.py:64|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.9.11:hermes_state.py:1423|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v2026.9.11:hermes_state_sessions.py:543|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v2026.9.11:hermes_state_messages.py:710|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.11:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.11:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.11:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|model-files|NOT EXERCISED|local runtime disabled; root only||
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.9.11:agent/prompt_builder.py:1204|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.9.11:gateway/channel_directory.py:131|

## 0.21.3 (v2026.9.14)

40/61 exercised; 0 failed; 21 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.9.14:hermes_cli/config.py:634|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.9.14:tools/skills_sync.py:112|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.9.14:hermes_cli/profiles.py:996|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v2026.9.14:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v2026.9.14:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.9.14:hermes_cli/config.py:1296|
|protected-model|NOT EXERCISED|no update snapshot||
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.9.14:hermes_cli/env_loader.py:250|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.9.14:hermes_cli/config.py:611|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.9.14:tools/skills_sync_client.py:269|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.9.14:tools/checkpoint_manager.py:366|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.9.14:hermes_cli/container_boot.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.9.14:hermes_cli/auth.py:650|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.9.14:agent/credential_pool.py:2686|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.9.14:gateway/pairing.py:326; `gateway.pairing:_migrate_split_pairing_dirs` v2026.9.14:gateway/pairing.py:284|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.9.14:agent/proxy_sources/iron_proxy.py:164|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v2026.9.14:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.9.14:hermes_state.py:486; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.9.14:hermes_state_search.py:201; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.9.14:hermes_state_search.py:196|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v2026.9.14:hermes_cli/kanban_db_connect.py:667; `hermes_cli.kanban_db_connect:init_db` v2026.9.14:hermes_cli/kanban_db_connect.py:753|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.9.14:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.9.14:cron/executions.py:47; `cron.executions:_transaction` v2026.9.14:cron/executions.py:91; `cron.incidents:_initialize_schema` v2026.9.14:cron/incidents.py:66; `cron.incidents:_transaction` v2026.9.14:cron/incidents.py:92|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v2026.9.14:cron/delivery_queue.py:79; `cron.delivery_queue:_transaction` v2026.9.14:cron/delivery_queue.py:127|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.9.14:cron/notepad.py:48; `cron.notepad:_transaction` v2026.9.14:cron/notepad.py:60|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.9.14:gateway/platforms/api_server.py:682|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v2026.9.14:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.9.14:agent/verification_evidence.py:121; `agent.verification_evidence:_ensure_schema` v2026.9.14:agent/verification_evidence.py:133|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.9.14:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.9.14:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.9.14:hermes_cli/observability/shared_metrics.py:176|
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v2026.9.14:hermes_state_sessions.py:780|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.9.14:gateway/session.py:758; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v2026.9.14:gateway/session_persistence.py:265; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v2026.9.14:gateway/session_persistence.py:201|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v2026.9.14:hermes_state_telegram.py:110|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.9.14:gateway/delivery_ledger.py:309|
|room-open|NOT EXERCISED|hosted feature not configured||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v2026.9.14:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v2026.9.14:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v2026.9.14:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v2026.9.14:gateway/hosted_room_policy_checkpoint.py:282|
|room-adopt|NOT EXERCISED|no legacy membership||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.9.14:cron/jobs.py:1272|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.9.14:cron/jobs.py:2788|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.9.14:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.9.14:hermes_state.py:1500|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v2026.9.14:hermes_state_sessions.py:543|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v2026.9.14:hermes_state_messages.py:719|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.14:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.14:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.14:plugins/hermes-achievements/dashboard/plugin_api.py:158|
|model-files|NOT EXERCISED|local runtime disabled; root only||
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.9.14:agent/prompt_builder.py:1207|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.9.14:gateway/channel_directory.py:131|

## 0.21.4 (v2026.9.21)

42/64 exercised; 1 failed; 21 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.9.21:hermes_cli/config.py:619|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.9.21:tools/skills_sync.py:112|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.9.21:hermes_cli/profiles.py:1280|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v2026.9.21:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v2026.9.21:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.9.21:hermes_cli/config.py:1332|
|protected-model|NOT EXERCISED|no update snapshot||
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v2026.9.21:hermes_cli/relay_plugin_migrate.py:160|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.9.21:hermes_cli/env_loader.py:320|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.9.21:hermes_cli/config.py:577|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.9.21:tools/skills_sync_client.py:269|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.9.21:tools/checkpoint_manager.py:387|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.9.21:hermes_cli/container_boot.py:152|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.9.21:hermes_cli/auth.py:661|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.9.21:agent/credential_pool.py:2985|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.9.21:gateway/pairing.py:327; `gateway.pairing:_migrate_split_pairing_dirs` v2026.9.21:gateway/pairing.py:285|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.9.21:agent/proxy_sources/iron_proxy.py:164|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v2026.9.21:hermes_cli/install_identity.py:61|
|state-open|FAILED|11 failure(s); 74 completed calls including retries|`hermes_state:SessionDB.__init__` v2026.9.21:hermes_state.py:537; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.9.21:hermes_state_search.py:210; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.9.21:hermes_state_search.py:205|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v2026.9.21:hermes_cli/kanban_db_connect.py:668; `hermes_cli.kanban_db_connect:init_db` v2026.9.21:hermes_cli/kanban_db_connect.py:755|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.9.21:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.9.21:cron/executions.py:52; `cron.executions:_transaction` v2026.9.21:cron/executions.py:96; `cron.incidents:_initialize_schema` v2026.9.21:cron/incidents.py:70; `cron.incidents:_transaction` v2026.9.21:cron/incidents.py:101|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v2026.9.21:cron/delivery_queue.py:87; `cron.delivery_queue:_transaction` v2026.9.21:cron/delivery_queue.py:152|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.9.21:cron/notepad.py:48; `cron.notepad:_transaction` v2026.9.21:cron/notepad.py:60|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.9.21:gateway/platforms/api_server.py:709|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v2026.9.21:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.9.21:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v2026.9.21:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.9.21:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.9.21:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.9.21:hermes_cli/observability/shared_metrics.py:176|
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v2026.9.21:hermes_state_sessions.py:817|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.9.21:gateway/session.py:768; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v2026.9.21:gateway/session_persistence.py:265; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v2026.9.21:gateway/session_persistence.py:201|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v2026.9.21:hermes_state_telegram.py:126|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.9.21:gateway/delivery_ledger.py:340|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v2026.9.21:gateway/hosted_rooms.py:440|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v2026.9.21:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v2026.9.21:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v2026.9.21:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v2026.9.21:gateway/hosted_room_policy_checkpoint.py:282|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.9.21:cron/jobs.py:1309|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.9.21:cron/jobs.py:2763|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.9.21:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.9.21:hermes_state.py:1576|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v2026.9.21:hermes_state_sessions.py:836|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v2026.9.21:hermes_state_sessions.py:580|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v2026.9.21:hermes_state_messages.py:828|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.21:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.21:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.21:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|model-files|NOT EXERCISED|local runtime disabled; root only||
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.9.21:agent/prompt_builder.py:1252|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.9.21:gateway/channel_directory.py:131|

## 0.21.5 (v2026.9.24)

44/67 exercised; 0 failed; 23 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v2026.9.24:hermes_cli/config.py:540|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v2026.9.24:tools/skills_sync.py:112|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v2026.9.24:hermes_cli/profiles.py:1423|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v2026.9.24:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v2026.9.24:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v2026.9.24:hermes_cli/config.py:1308|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v2026.9.24:hermes_cli/gateway_multiplex_mode.py:208|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v2026.9.24:hermes_cli/relay_plugin_migrate.py:160|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v2026.9.24:hermes_cli/env_loader.py:320|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v2026.9.24:hermes_cli/config.py:498|
|skill-sync|EXERCISED|profile, root|`tools.skills_sync_client:read_sync_state` v2026.9.24:tools/skills_sync_client.py:269|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v2026.9.24:tools/checkpoint_manager.py:387|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v2026.9.24:hermes_cli/container_boot.py:151|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v2026.9.24:hermes_cli/gateway_multiplex_mode.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v2026.9.24:hermes_cli/auth.py:661|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v2026.9.24:agent/credential_pool.py:2985|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v2026.9.24:gateway/pairing.py:325; `gateway.pairing:_migrate_split_pairing_dirs` v2026.9.24:gateway/pairing.py:283|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v2026.9.24:agent/proxy_sources/iron_proxy.py:164|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v2026.9.24:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v2026.9.24:hermes_state.py:547; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v2026.9.24:hermes_state_search.py:210; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v2026.9.24:hermes_state_search.py:205|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v2026.9.24:hermes_cli/kanban_db_connect.py:668; `hermes_cli.kanban_db_connect:init_db` v2026.9.24:hermes_cli/kanban_db_connect.py:755|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v2026.9.24:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v2026.9.24:cron/executions.py:52; `cron.executions:_transaction` v2026.9.24:cron/executions.py:96; `cron.incidents:_initialize_schema` v2026.9.24:cron/incidents.py:70; `cron.incidents:_transaction` v2026.9.24:cron/incidents.py:101|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v2026.9.24:cron/delivery_queue.py:87; `cron.delivery_queue:_transaction` v2026.9.24:cron/delivery_queue.py:152|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v2026.9.24:cron/notepad.py:48; `cron.notepad:_transaction` v2026.9.24:cron/notepad.py:60|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v2026.9.24:gateway/platforms/api_server.py:710|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v2026.9.24:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v2026.9.24:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v2026.9.24:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v2026.9.24:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v2026.9.24:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v2026.9.24:hermes_cli/observability/shared_metrics.py:176|
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v2026.9.24:hermes_state_sessions.py:831|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v2026.9.24:gateway/session.py:777; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v2026.9.24:gateway/session_persistence.py:265; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v2026.9.24:gateway/session_persistence.py:201|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v2026.9.24:hermes_state_telegram.py:126|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v2026.9.24:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v2026.9.24:gateway/hosted_rooms.py:440|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v2026.9.24:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v2026.9.24:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v2026.9.24:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v2026.9.24:gateway/hosted_room_policy_checkpoint.py:282|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v2026.9.24:cron/jobs.py:1335|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v2026.9.24:cron/jobs.py:2789|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v2026.9.24:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v2026.9.24:hermes_state.py:1614|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v2026.9.24:hermes_state_sessions.py:850|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v2026.9.24:hermes_state_sessions.py:580|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v2026.9.24:hermes_state_messages.py:910|
|setup-adopt|NOT EXERCISED|lookup only; no setup profile|`hermes_cli.setup_profile:find_setup_profile` v2026.9.24:hermes_cli/setup_profile.py:52|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.24:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.24:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v2026.9.24:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|model-files|NOT EXERCISED|local runtime disabled; root only||
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v2026.9.24:agent/prompt_builder.py:1262|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v2026.9.24:gateway/channel_directory.py:131|

## 0.21.6 (v0.21.6)

43/70 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.21.6:hermes_cli/config.py:573|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.21.6:hermes_cli/left_core_migration.py:255|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.21.6:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.21.6:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.21.6:hermes_cli/profiles.py:1565|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.21.6:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v0.21.6:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.21.6:hermes_cli/config.py:1294|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.21.6:hermes_cli/gateway_multiplex_mode.py:208|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.21.6:hermes_cli/relay_plugin_migrate.py:149|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.21.6:hermes_cli/env_loader.py:385|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.21.6:hermes_cli/config.py:531|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.21.6:tools/checkpoint_manager.py:460|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.21.6:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.21.6:hermes_cli/gateway_multiplex_mode.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.21.6:hermes_cli/auth.py:743|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.21.6:agent/credential_pool.py:3066|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.21.6:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.21.6:gateway/pairing.py:292|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.21.6:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.21.6:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.21.6:hermes_state.py:580; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.21.6:hermes_state_search.py:235; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.21.6:hermes_state_search.py:230|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.21.6:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.21.6:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.21.6:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.21.6:cron/executions.py:56; `cron.executions:_transaction` v0.21.6:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.21.6:cron/incidents.py:75; `cron.incidents:_transaction` v0.21.6:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.21.6:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.21.6:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.21.6:cron/notepad.py:48; `cron.notepad:_transaction` v0.21.6:cron/notepad.py:60|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v0.21.6:gateway/platforms/api_server.py:699|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.21.6:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.21.6:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.21.6:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.21.6:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.21.6:plugins/platforms/discord/recovery.py:35|
|holographic-open|NOT EXERCISED|memory plugin not enabled||
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.21.6:hermes_cli/observability/shared_metrics.py:188|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v0.21.6:hermes_state_sessions.py:911|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.21.6:gateway/session.py:790; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.21.6:gateway/session_persistence.py:265; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.21.6:gateway/session_persistence.py:201|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.21.6:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.21.6:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.21.6:gateway/hosted_rooms.py:440|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.21.6:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.21.6:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.21.6:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.21.6:gateway/hosted_room_policy_checkpoint.py:282|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.21.6:cron/jobs.py:1356|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.21.6:cron/jobs.py:2882|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.21.6:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v0.21.6:hermes_state.py:1650|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.21.6:hermes_state_sessions.py:930|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.21.6:hermes_state_sessions.py:664|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.21.6:hermes_state_messages.py:1258|
|returning-user|NOT EXERCISED|lookup only; no onboarding|`hermes_cli.setup_profile:read_state` v0.21.6:hermes_cli/setup_profile.py:146|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.21.6:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.21.6:agent/prompt_builder.py:1362|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.21.6:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.21.7 (v0.21.7)

43/69 exercised; 0 failed; 26 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.21.7:hermes_cli/config.py:573|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.21.7:hermes_cli/left_core_migration.py:277|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.21.7:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.21.7:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.21.7:hermes_cli/profiles.py:1567|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.21.7:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v0.21.7:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.21.7:hermes_cli/config.py:1294|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.21.7:hermes_cli/gateway_multiplex_mode.py:208|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.21.7:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.21.7:hermes_cli/env_loader.py:384|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.21.7:hermes_cli/config.py:531|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.21.7:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.21.7:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.21.7:hermes_cli/gateway_multiplex_mode.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.21.7:hermes_cli/auth.py:739|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.21.7:agent/credential_pool.py:3065|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.21.7:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.21.7:gateway/pairing.py:292|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.21.7:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.21.7:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.21.7:hermes_state.py:580; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.21.7:hermes_state_search.py:235; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.21.7:hermes_state_search.py:230|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.21.7:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.21.7:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.21.7:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.21.7:cron/executions.py:56; `cron.executions:_transaction` v0.21.7:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.21.7:cron/incidents.py:75; `cron.incidents:_transaction` v0.21.7:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.21.7:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.21.7:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.21.7:cron/notepad.py:48; `cron.notepad:_transaction` v0.21.7:cron/notepad.py:60|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v0.21.7:gateway/platforms/api_server.py:699|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.21.7:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.21.7:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.21.7:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.21.7:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.21.7:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.21.7:hermes_cli/observability/shared_metrics.py:188|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v0.21.7:hermes_state_sessions.py:911|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.21.7:gateway/session.py:790; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.21.7:gateway/session_persistence.py:265; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.21.7:gateway/session_persistence.py:201|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.21.7:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.21.7:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.21.7:gateway/hosted_rooms.py:440|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.21.7:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.21.7:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.21.7:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.21.7:gateway/hosted_room_policy_checkpoint.py:282|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.21.7:cron/jobs.py:1356|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.21.7:cron/jobs.py:2877|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.21.7:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v0.21.7:hermes_state.py:1650|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.21.7:hermes_state_sessions.py:930|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.21.7:hermes_state_sessions.py:664|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.21.7:hermes_state_messages.py:1257|
|returning-user|NOT EXERCISED|lookup only; no onboarding|`hermes_cli.setup_profile:read_state` v0.21.7:hermes_cli/setup_profile.py:146|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.21.7:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.21.7:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.21.7:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.21.7:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.21.7:agent/prompt_builder.py:1361|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.21.7:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.0 (v0.22.0)

43/69 exercised; 0 failed; 26 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.0:hermes_cli/config.py:568|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.0:hermes_cli/left_core_migration.py:344|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.0:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.0:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.0:hermes_cli/profiles.py:1563|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.0:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v0.22.0:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.0:hermes_cli/config.py:1289|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.0:hermes_cli/gateway_multiplex_mode.py:208|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.0:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.0:hermes_cli/env_loader.py:384|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.0:hermes_cli/config.py:526|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.0:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.0:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.0:hermes_cli/gateway_multiplex_mode.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.0:hermes_cli/auth.py:739|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.0:agent/credential_pool.py:3064|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.0:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.0:gateway/pairing.py:292|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.0:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.0:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.0:hermes_state.py:579; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.0:hermes_state_search.py:235; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.0:hermes_state_search.py:230|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.0:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.22.0:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.0:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.0:cron/executions.py:56; `cron.executions:_transaction` v0.22.0:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.22.0:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.0:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.0:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.0:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.0:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.0:cron/notepad.py:60|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v0.22.0:gateway/platforms/api_server.py:699|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.0:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.0:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.22.0:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.0:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.0:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.0:hermes_cli/observability/shared_metrics.py:189|
|metrics-compact|NOT EXERCISED|no export consent||
|welcome-guest|NOT EXERCISED|no guest grant||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v0.22.0:hermes_state_sessions.py:940|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.0:gateway/session.py:790; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.0:gateway/session_persistence.py:265; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.0:gateway/session_persistence.py:201|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.0:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.0:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.0:gateway/hosted_rooms.py:440|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.0:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.0:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.0:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.0:gateway/hosted_room_policy_checkpoint.py:282|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.0:cron/jobs.py:1356|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.0:cron/jobs.py:2877|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.0:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v0.22.0:hermes_state.py:1649|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.0:hermes_state_sessions.py:959|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.0:hermes_state_sessions.py:664|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.0:hermes_state_messages.py:1257|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.0:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.0:agent/prompt_builder.py:1352|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.0:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.2 (v0.22.2)

43/69 exercised; 0 failed; 26 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.2:hermes_cli/config.py:568|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.2:hermes_cli/left_core_migration.py:344|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.2:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.2:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.2:hermes_cli/profiles.py:1548|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.2:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v0.22.2:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.2:hermes_cli/config.py:1289|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.2:hermes_cli/gateway_multiplex_mode.py:208|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.2:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.2:hermes_cli/env_loader.py:384|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.2:hermes_cli/config.py:526|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.2:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.2:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.2:hermes_cli/gateway_multiplex_mode.py:124|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.2:hermes_cli/auth.py:739|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.2:agent/credential_pool.py:3064|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.2:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.2:gateway/pairing.py:292|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.2:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.2:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.2:hermes_state.py:579; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.2:hermes_state_search.py:235; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.2:hermes_state_search.py:230|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.2:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.22.2:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.2:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.2:cron/executions.py:56; `cron.executions:_transaction` v0.22.2:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.22.2:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.2:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.2:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.2:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.2:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.2:cron/notepad.py:60|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server:ResponseStore.__init__` v0.22.2:gateway/platforms/api_server.py:699|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.2:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.2:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.22.2:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.2:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.2:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.2:hermes_cli/observability/shared_metrics.py:189|
|metrics-compact|NOT EXERCISED|no export consent||
|welcome-guest|NOT EXERCISED|no guest grant||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_null_session_profiles` v0.22.2:hermes_state_sessions.py:940|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.2:gateway/session.py:790; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.2:gateway/session_persistence.py:265; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.2:gateway/session_persistence.py:201|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.2:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.2:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.2:gateway/hosted_rooms.py:440|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.2:gateway/hosted_room_driver.py:216|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.2:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.2:gateway/hosted_room_policy_checkpoint.py:106|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.2:gateway/hosted_room_policy_checkpoint.py:282|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.2:cron/jobs.py:1356|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.2:cron/jobs.py:2877|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.2:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|worker-retag|EXERCISED|profile, root|`hermes_state:SessionDB.retag_kanban_worker_sessions` v0.22.2:hermes_state.py:1649|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.2:hermes_state_sessions.py:959|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.2:hermes_state_sessions.py:664|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.2:hermes_state_messages.py:1257|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.2:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.2:agent/prompt_builder.py:1356|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.2:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.1 (v0.22.1)

45/72 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.1:hermes_cli/config.py:568|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.1:hermes_cli/left_core_migration.py:344|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.1:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.1:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.1:hermes_cli/profiles.py:1539|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.1:hermes_cli/config_backups.py:92; `hermes_cli.config_backups:backups_dir` v0.22.1:hermes_cli/config_backups.py:31|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.1:hermes_cli/config.py:1289|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.1:hermes_cli/gateway_multiplex_mode.py:225|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.1:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.1:hermes_cli/env_loader.py:388|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.1:hermes_cli/config.py:526|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.1:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.1:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.1:hermes_cli/gateway_multiplex_mode.py:141|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.1:hermes_cli/auth.py:739|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.1:agent/credential_pool.py:3041|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.1:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.1:gateway/pairing.py:292|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.1:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.1:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.1:hermes_state.py:579; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.1:hermes_state_search.py:235; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.1:hermes_state_search.py:230|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.1:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.22.1:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.1:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.1:cron/executions.py:56; `cron.executions:_transaction` v0.22.1:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.22.1:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.1:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.1:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.1:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.1:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.1:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.22.1:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.22.1:gateway/platforms/api_server_response_store.py:39|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.1:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.1:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.22.1:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.1:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.1:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.1:hermes_cli/observability/shared_metrics.py:189|
|metrics-compact|NOT EXERCISED|no export consent||
|welcome-guest|NOT EXERCISED|no guest grant||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.22.1:gateway/session_authority.py:1034|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.1:gateway/session.py:791; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.1:gateway/session_persistence.py:275; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.1:gateway/session_persistence.py:211|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.1:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.1:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.1:gateway/hosted_rooms.py:446|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.1:gateway/hosted_room_driver.py:243|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.1:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.1:gateway/hosted_room_policy_checkpoint.py:111|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.1:gateway/hosted_room_policy_checkpoint.py:277|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.22.1:gateway/hosted_room_attachments.py:302; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.22.1:gateway/hosted_room_attachments.py:354|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.22.1:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.1:cron/jobs.py:1352|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.1:cron/jobs.py:2858|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.1:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.1:hermes_state_sessions.py:890|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.1:hermes_state_sessions.py:613|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.1:hermes_state_messages.py:1274|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.1:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.1:agent/prompt_builder.py:1356|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.1:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.3 (v0.22.3)

45/72 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.3:hermes_cli/config.py:568|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.3:hermes_cli/left_core_migration.py:344|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.3:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.3:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.3:hermes_cli/profiles.py:1539|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.3:hermes_cli/config_backups.py:93; `hermes_cli.config_backups:backups_dir` v0.22.3:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.3:hermes_cli/config.py:1289|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.3:hermes_cli/gateway_multiplex_mode.py:230|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.3:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.3:hermes_cli/env_loader.py:388|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.3:hermes_cli/config.py:526|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.3:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.3:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.3:hermes_cli/gateway_multiplex_mode.py:146|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.3:hermes_cli/auth.py:739|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.3:agent/credential_pool.py:3023|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.3:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.3:gateway/pairing.py:282|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.3:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.3:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.3:hermes_state.py:582; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.3:hermes_state_search.py:236; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.3:hermes_state_search.py:231|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.3:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.22.3:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.3:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.3:cron/executions.py:56; `cron.executions:_transaction` v0.22.3:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.22.3:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.3:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.3:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.3:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.3:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.3:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.22.3:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.22.3:gateway/platforms/api_server_response_store.py:39|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.3:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.3:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.22.3:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.3:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.3:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.3:hermes_cli/observability/shared_metrics.py:189|
|metrics-compact|NOT EXERCISED|no export consent||
|welcome-guest|NOT EXERCISED|no guest grant||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.22.3:gateway/session_authority.py:1333|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.3:gateway/session.py:791; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.3:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.3:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.3:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.3:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.3:gateway/hosted_rooms.py:446|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.3:gateway/hosted_room_driver.py:243|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.3:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.3:gateway/hosted_room_policy_checkpoint.py:111|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.3:gateway/hosted_room_policy_checkpoint.py:277|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.22.3:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.22.3:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.22.3:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.3:cron/jobs.py:1352|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.3:cron/jobs.py:2858|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.3:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.3:hermes_state_sessions.py:905|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.3:hermes_state_sessions.py:619|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.3:hermes_state_messages.py:1209|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.3:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.3:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.3:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.3:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.3:agent/prompt_builder.py:1245|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.3:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.4 (v0.22.4)

45/72 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.4:hermes_cli/config.py:568|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.4:hermes_cli/left_core_migration.py:344|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.4:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.4:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.4:hermes_cli/profiles.py:1539|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.4:hermes_cli/config_backups.py:93; `hermes_cli.config_backups:backups_dir` v0.22.4:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.4:hermes_cli/config.py:1289|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.4:hermes_cli/gateway_multiplex_mode.py:230|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.4:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.4:hermes_cli/env_loader.py:388|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.4:hermes_cli/config.py:526|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.4:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.4:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.4:hermes_cli/gateway_multiplex_mode.py:146|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.4:hermes_cli/auth.py:739|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.4:agent/credential_pool.py:3023|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.4:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.4:gateway/pairing.py:282|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.4:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.4:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.4:hermes_state.py:582; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.4:hermes_state_search.py:236; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.4:hermes_state_search.py:231|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.4:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.22.4:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.4:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.4:cron/executions.py:56; `cron.executions:_transaction` v0.22.4:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.22.4:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.4:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.4:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.4:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.4:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.4:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.22.4:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.22.4:gateway/platforms/api_server_response_store.py:39|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.4:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.4:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.22.4:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.4:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.4:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.4:hermes_cli/observability/shared_metrics.py:189|
|metrics-compact|NOT EXERCISED|no export consent||
|welcome-guest|NOT EXERCISED|no guest grant||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.22.4:gateway/session_authority.py:1333|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.4:gateway/session.py:791; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.4:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.4:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.4:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.4:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.4:gateway/hosted_rooms.py:446|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.4:gateway/hosted_room_driver.py:243|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.4:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.4:gateway/hosted_room_policy_checkpoint.py:111|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.4:gateway/hosted_room_policy_checkpoint.py:277|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.22.4:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.22.4:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.22.4:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.4:cron/jobs.py:1352|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.4:cron/jobs.py:2858|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.4:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.4:hermes_state_sessions.py:905|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.4:hermes_state_sessions.py:619|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.4:hermes_state_messages.py:1209|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.4:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.4:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.4:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.4:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.4:agent/prompt_builder.py:1245|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.4:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.5 (v0.22.5)

45/71 exercised; 0 failed; 26 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.5:hermes_cli/config.py:568|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.5:hermes_cli/left_core_migration.py:435|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.5:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.5:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.5:hermes_cli/profiles.py:1538|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.5:hermes_cli/config_backups.py:93; `hermes_cli.config_backups:backups_dir` v0.22.5:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.5:hermes_cli/config.py:1289|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.5:hermes_cli/gateway_multiplex_mode.py:230|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.5:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.5:hermes_cli/env_loader.py:432|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.5:hermes_cli/config.py:526|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.5:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.5:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.5:hermes_cli/gateway_multiplex_mode.py:146|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.5:hermes_cli/auth.py:740|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.5:agent/credential_pool.py:3023|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.5:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.5:gateway/pairing.py:282|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.5:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.5:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.5:hermes_state.py:582; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.5:hermes_state_search.py:236; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.5:hermes_state_search.py:231|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.5:hermes_cli/kanban_db_connect.py:716; `hermes_cli.kanban_db_connect:init_db` v0.22.5:hermes_cli/kanban_db_connect.py:804|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.5:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.5:cron/executions.py:56; `cron.executions:_transaction` v0.22.5:cron/executions.py:101; `cron.incidents:_initialize_schema` v0.22.5:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.5:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.5:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.5:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.5:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.5:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.22.5:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.22.5:gateway/platforms/api_server_response_store.py:39|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.5:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.5:agent/verification_evidence.py:130; `agent.verification_evidence:_ensure_schema` v0.22.5:agent/verification_evidence.py:142|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.5:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.5:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.5:hermes_cli/observability/shared_metrics.py:189|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.22.5:gateway/session_authority.py:1337|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.5:gateway/session.py:791; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.5:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.5:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.5:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.5:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.5:gateway/hosted_rooms.py:446|
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.5:gateway/hosted_room_driver.py:243|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.5:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.5:gateway/hosted_room_policy_checkpoint.py:111|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.5:gateway/hosted_room_policy_checkpoint.py:277|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.22.5:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.22.5:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.22.5:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.5:cron/jobs.py:1352|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.5:cron/jobs.py:2858|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.5:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.5:hermes_state_sessions.py:905|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.5:hermes_state_sessions.py:619|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.5:hermes_state_messages.py:1209|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.5:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.5:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.5:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.5:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.5:agent/prompt_builder.py:1244|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.5:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.6 (v0.22.6)

45/72 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.6:hermes_cli/config.py:569|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.6:hermes_cli/left_core_migration.py:939|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.6:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.6:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.6:hermes_cli/profiles.py:1481|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.6:hermes_cli/config_backups.py:100; `hermes_cli.config_backups:backups_dir` v0.22.6:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.6:hermes_cli/config.py:1175|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.6:hermes_cli/gateway_multiplex_mode.py:232|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.6:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.6:hermes_cli/env_loader.py:552|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.6:hermes_cli/config.py:527|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.6:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.6:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.6:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.6:hermes_cli/auth.py:726|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.6:agent/credential_pool.py:2977|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.6:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.6:gateway/pairing.py:282|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.6:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.6:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.6:hermes_state.py:584; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.6:hermes_state_search.py:330; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.6:hermes_state_search.py:325|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.6:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.22.6:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.6:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.6:cron/executions.py:62; `cron.executions:_transaction` v0.22.6:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.22.6:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.6:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.6:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.6:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.6:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.6:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.22.6:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.22.6:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.6:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.6:agent/verification_evidence.py:135; `agent.verification_evidence:_ensure_schema` v0.22.6:agent/verification_evidence.py:147|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.6:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.6:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.6:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.22.6:gateway/session_authority.py:1465|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.6:gateway/session.py:798; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.6:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.6:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.6:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.6:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.6:gateway/hosted_rooms.py:446|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.6:gateway/hosted_room_driver.py:243|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.6:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.6:gateway/hosted_room_policy_checkpoint.py:116|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.6:gateway/hosted_room_policy_checkpoint.py:300|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.22.6:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.22.6:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.22.6:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.6:cron/jobs.py:1377|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.6:cron/jobs.py:2868|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.6:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.6:hermes_state_sessions.py:907|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.6:hermes_state_sessions.py:621|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.6:hermes_state_messages.py:1235|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.6:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.6:agent/prompt_builder.py:1233|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.6:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.22.7 (v0.22.7)

45/72 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.22.7:hermes_cli/config.py:569|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.22.7:hermes_cli/left_core_migration.py:939|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.22.7:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.22.7:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.22.7:hermes_cli/profiles.py:1481|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.22.7:hermes_cli/config_backups.py:100; `hermes_cli.config_backups:backups_dir` v0.22.7:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.22.7:hermes_cli/config.py:1175|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.22.7:hermes_cli/gateway_multiplex_mode.py:232|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.22.7:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.22.7:hermes_cli/env_loader.py:552|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.22.7:hermes_cli/config.py:527|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.22.7:tools/checkpoint_manager.py:461|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.22.7:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.22.7:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.22.7:hermes_cli/auth.py:726|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.22.7:agent/credential_pool.py:2977|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.22.7:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.22.7:gateway/pairing.py:282|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.22.7:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.22.7:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.22.7:hermes_state.py:584; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.22.7:hermes_state_search.py:330; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.22.7:hermes_state_search.py:325|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.22.7:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.22.7:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.22.7:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.22.7:cron/executions.py:62; `cron.executions:_transaction` v0.22.7:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.22.7:cron/incidents.py:75; `cron.incidents:_transaction` v0.22.7:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.22.7:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.22.7:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.22.7:cron/notepad.py:48; `cron.notepad:_transaction` v0.22.7:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.22.7:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.22.7:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.22.7:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.22.7:agent/verification_evidence.py:135; `agent.verification_evidence:_ensure_schema` v0.22.7:agent/verification_evidence.py:147|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.22.7:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.22.7:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.22.7:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.22.7:gateway/session_authority.py:1466|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.22.7:gateway/session.py:798; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.22.7:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.22.7:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.22.7:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.22.7:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.22.7:gateway/hosted_rooms.py:452|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.22.7:gateway/hosted_room_driver.py:248|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.22.7:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.22.7:gateway/hosted_room_policy_checkpoint.py:116|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.22.7:gateway/hosted_room_policy_checkpoint.py:302|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.22.7:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.22.7:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.22.7:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.22.7:cron/jobs.py:1377|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.22.7:cron/jobs.py:2868|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.22.7:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.22.7:hermes_state_sessions.py:907|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.22.7:hermes_state_sessions.py:621|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.22.7:hermes_state_messages.py:1235|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.22.7:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.7:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.7:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.22.7:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.22.7:agent/prompt_builder.py:1233|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.22.7:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.23.0 (v0.23.0)

45/72 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.23.0:hermes_cli/config.py:569|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.23.0:hermes_cli/left_core_migration.py:939|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.23.0:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.23.0:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.23.0:hermes_cli/profiles.py:1483|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.23.0:hermes_cli/config_backups.py:100; `hermes_cli.config_backups:backups_dir` v0.23.0:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.23.0:hermes_cli/config.py:1175|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.23.0:hermes_cli/gateway_multiplex_mode.py:232|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.23.0:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.23.0:hermes_cli/env_loader.py:552|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.23.0:hermes_cli/config.py:527|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.23.0:tools/checkpoint_manager.py:543|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.23.0:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.23.0:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.23.0:hermes_cli/auth.py:726|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.23.0:agent/credential_pool.py:2977|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.23.0:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.23.0:gateway/pairing.py:282|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.23.0:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.23.0:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.23.0:hermes_state.py:584; `hermes_state_search:SessionSearchMixin.fts_cjk_rebuild_status` v0.23.0:hermes_state_search.py:330; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.23.0:hermes_state_search.py:325|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.23.0:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.23.0:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.23.0:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.23.0:cron/executions.py:62; `cron.executions:_transaction` v0.23.0:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.23.0:cron/incidents.py:75; `cron.incidents:_transaction` v0.23.0:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.23.0:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.23.0:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.23.0:cron/notepad.py:48; `cron.notepad:_transaction` v0.23.0:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.23.0:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.23.0:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.23.0:gateway/platforms/api_server_run_idempotency.py:65|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.23.0:agent/verification_evidence.py:135; `agent.verification_evidence:_ensure_schema` v0.23.0:agent/verification_evidence.py:147|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.23.0:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.23.0:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.23.0:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.23.0:gateway/session_authority.py:1404|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.23.0:gateway/session.py:798; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.23.0:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.23.0:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.23.0:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.23.0:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.23.0:gateway/hosted_rooms.py:453|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.23.0:gateway/hosted_room_driver.py:248|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.23.0:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.23.0:gateway/hosted_room_policy_checkpoint.py:118|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.23.0:gateway/hosted_room_policy_checkpoint.py:332|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.23.0:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.23.0:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.23.0:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.23.0:cron/jobs.py:1377|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.23.0:cron/jobs.py:2868|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.23.0:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.23.0:hermes_state_sessions.py:907|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.23.0:hermes_state_sessions.py:621|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.23.0:hermes_state_messages.py:1235|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.23.0:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.23.0:agent/prompt_builder.py:1233|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.23.0:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.23.1 (v0.23.1)

46/73 exercised; 0 failed; 27 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.23.1:hermes_cli/config.py:569|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.23.1:hermes_cli/left_core_migration.py:1083|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.23.1:hermes_cli/plugins_cmd_git.py:37|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.23.1:tools/skills_sync.py:113|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.23.1:hermes_cli/profiles.py:1491|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.23.1:hermes_cli/config_backups.py:100; `hermes_cli.config_backups:backups_dir` v0.23.1:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.23.1:hermes_cli/config.py:1175|
|protected-model|NOT EXERCISED|no update snapshot||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.23.1:hermes_cli/gateway_multiplex_mode.py:232|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.23.1:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.23.1:hermes_cli/env_loader.py:552|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.23.1:hermes_cli/config.py:527|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.23.1:tools/checkpoint_manager.py:545|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.23.1:hermes_cli/container_boot.py:157|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.23.1:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.23.1:hermes_cli/auth.py:726|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.23.1:agent/credential_pool.py:2977|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.23.1:gateway/pairing.py:334; `gateway.pairing:_migrate_split_pairing_dirs` v0.23.1:gateway/pairing.py:282|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.23.1:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.23.1:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.23.1:hermes_state.py:584; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.23.1:hermes_state_search.py:325|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.23.1:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.23.1:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.23.1:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.23.1:cron/executions.py:62; `cron.executions:_transaction` v0.23.1:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.23.1:cron/incidents.py:75; `cron.incidents:_transaction` v0.23.1:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.23.1:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.23.1:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.23.1:cron/notepad.py:48; `cron.notepad:_transaction` v0.23.1:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.23.1:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.23.1:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.23.1:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.23.1:agent/verification_evidence.py:135; `agent.verification_evidence:_ensure_schema` v0.23.1:agent/verification_evidence.py:147|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.23.1:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.23.1:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.23.1:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.23.1:gateway/session_authority.py:1407|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.23.1:gateway/session.py:810; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.23.1:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.23.1:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.23.1:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.23.1:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.23.1:gateway/hosted_rooms.py:477|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.23.1:gateway/hosted_room_driver.py:255|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.23.1:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.23.1:gateway/hosted_room_policy_checkpoint.py:118|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.23.1:gateway/hosted_room_policy_checkpoint.py:342|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.23.1:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.23.1:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.23.1:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.23.1:cron/jobs.py:1377|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.23.1:cron/jobs.py:2868|
|jobs-desktop|NOT EXERCISED|no desktop action||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.23.1:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`hermes_state_delegate_children:delegate_descendant_ids` v0.23.1:hermes_state_delegate_children.py:13; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v0.23.1:tui_gateway/session_notifications.py:482|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.23.1:hermes_state_sessions.py:909|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.23.1:hermes_state_sessions.py:623|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.23.1:hermes_state_messages.py:1246|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.23.1:hermes_cli/local_runtime/bootstrap.py:92|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.23.1:agent/prompt_builder.py:1233|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.23.1:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.23.2 (v0.23.2)

47/76 exercised; 0 failed; 29 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.23.2:hermes_cli/config.py:571|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.23.2:hermes_cli/left_core_migration.py:1081|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.23.2:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.23.2:tools/skills_sync.py:115|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.23.2:hermes_cli/profiles.py:1489|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.23.2:hermes_cli/config_backups.py:111; `hermes_cli.config_backups:backups_dir` v0.23.2:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.23.2:hermes_cli/config.py:1178|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.23.2:hermes_cli/gateway_multiplex_mode.py:232|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.23.2:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.23.2:hermes_cli/env_loader.py:648|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.23.2:hermes_cli/config.py:529|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`tools.checkpoint_manager:_migrate_legacy_store` v0.23.2:tools/checkpoint_manager.py:534|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.23.2:hermes_cli/container_boot.py:170|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.23.2:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.23.2:hermes_cli/auth.py:728|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.23.2:agent/credential_pool.py:2892|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v0.23.2:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.23.2:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v0.23.2:gateway/pairing.py:293|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.23.2:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.23.2:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`hermes_state:SessionDB.__init__` v0.23.2:hermes_state.py:596; `hermes_state_search:SessionSearchMixin.fts_rebuild_status` v0.23.2:hermes_state_search.py:325|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.23.2:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.23.2:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.23.2:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.23.2:cron/executions.py:62; `cron.executions:_transaction` v0.23.2:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.23.2:cron/incidents.py:75; `cron.incidents:_transaction` v0.23.2:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.23.2:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.23.2:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.23.2:cron/notepad.py:48; `cron.notepad:_transaction` v0.23.2:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.23.2:gateway/session_api_media.py:102|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.23.2:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.23.2:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.23.2:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v0.23.2:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.23.2:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.23.2:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.23.2:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.23.2:gateway/session_authority.py:1430|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.23.2:gateway/session.py:832; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.23.2:gateway/session_persistence.py:344; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.23.2:gateway/session_persistence.py:248|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`hermes_state_telegram:SessionTelegramTopicsMixin.apply_telegram_topic_migration` v0.23.2:hermes_state_telegram.py:119|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.23.2:gateway/delivery_ledger.py:368|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:_connect` v0.23.2:gateway/hosted_rooms.py:477|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`gateway.hosted_room_driver:_initialize_schema` v0.23.2:gateway/hosted_room_driver.py:257|
|room-replica|EXERCISED|profile, root|`gateway.hosted_room_replicas:_initialize_replica_schema` v0.23.2:gateway/hosted_room_replicas.py:37|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.23.2:gateway/hosted_room_policy_checkpoint.py:145|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.23.2:gateway/hosted_room_policy_checkpoint.py:371|
|room-attachments|EXERCISED|profile, root|`gateway.hosted_room_attachments:HostedRoomAttachmentStore.__init__` v0.23.2:gateway/hosted_room_attachments.py:303; `gateway.hosted_room_attachments:HostedRoomAttachmentStore._initialize` v0.23.2:gateway/hosted_room_attachments.py:355|
|room-work|EXERCISED|profile, root|`gateway.hosted_room_work_storage:initialize` v0.23.2:gateway/hosted_room_work_storage.py:11|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.23.2:cron/jobs.py:1381|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.23.2:cron/jobs.py:2838|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.23.2:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`hermes_state_delegate_children:delegate_descendant_ids` v0.23.2:hermes_state_delegate_children.py:13; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v0.23.2:tui_gateway/session_notifications.py:505|
|acp-cwd|EXERCISED|profile, root|`hermes_state_sessions:SessionSessionsMixin.backfill_acp_session_cwd` v0.23.2:hermes_state_sessions.py:909|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`hermes_state_sessions:SessionSessionsMixin.backfill_repo_roots` v0.23.2:hermes_state_sessions.py:623|
|display-read|EXERCISED|profile, root|`hermes_state_messages:SessionMessagesMixin._ensure_display_order` v0.23.2:hermes_state_messages.py:1246|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.23.2:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.23.2:agent/prompt_builder.py:1240|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.23.2:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.23.3 (v0.23.3)

47/76 exercised; 0 failed; 29 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.23.3:hermes_cli/config.py:571|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.23.3:hermes_cli/left_core_migration.py:1081|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.23.3:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.23.3:tools/skills_sync.py:115|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.23.3:hermes_cli/profiles.py:1489|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.23.3:hermes_cli/config_backups.py:111; `hermes_cli.config_backups:backups_dir` v0.23.3:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.23.3:hermes_cli/config.py:1178|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.23.3:hermes_cli/gateway_multiplex_mode.py:232|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.23.3:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.23.3:hermes_cli/env_loader.py:648|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.23.3:hermes_cli/config.py:529|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`agent.checkpoints.manager:_migrate_legacy_store` v0.23.3:agent/checkpoints/manager.py:535|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.23.3:hermes_cli/container_boot.py:170|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.23.3:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.23.3:hermes_cli/auth.py:728|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.23.3:agent/credential_pool.py:2892|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v0.23.3:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.23.3:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v0.23.3:gateway/pairing.py:293|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.23.3:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.23.3:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`persistence.sqlite._holder:StoreHolder.__init__` v0.23.3:persistence/sqlite/_holder.py:299; `persistence.sqlite.conversation._store.search:fts_rebuild_status` v0.23.3:persistence/sqlite/conversation/_store/search.py:230; `persistence_assembly:open_persistence` v0.23.3:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.3:persistence_assembly.py:102|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.23.3:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.23.3:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.23.3:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.23.3:cron/executions.py:62; `cron.executions:_transaction` v0.23.3:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.23.3:cron/incidents.py:75; `cron.incidents:_transaction` v0.23.3:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.23.3:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.23.3:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.23.3:cron/notepad.py:48; `cron.notepad:_transaction` v0.23.3:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.23.3:gateway/session_api_media.py:70|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.23.3:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.23.3:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.23.3:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v0.23.3:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.23.3:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.23.3:plugins/platforms/discord/recovery.py:35|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.23.3:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.23.3:gateway/session_authority.py:1478|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.23.3:gateway/session.py:832; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.23.3:gateway/session_persistence.py:388; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.23.3:gateway/session_persistence.py:297|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`persistence.sqlite.gateway._routes:apply_telegram_topic_migration` v0.23.3:persistence/sqlite/gateway/_routes.py:318|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.23.3:gateway/delivery_ledger.py:306|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:list_rooms` v0.23.3:gateway/hosted_rooms.py:844; `persistence_assembly:open_persistence` v0.23.3:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.3:persistence_assembly.py:102|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_driver:_initialize_schema` v0.23.3:persistence/sqlite/gateway/hosted_room_driver.py:154|
|room-replica|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_replicas:_initialize_replica_schema` v0.23.3:persistence/sqlite/gateway/hosted_room_replicas.py:36|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.23.3:gateway/hosted_room_policy_checkpoint.py:23; `persistence_assembly:open_persistence` v0.23.3:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.3:persistence_assembly.py:102|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.23.3:gateway/hosted_room_policy_checkpoint.py:30|
|room-attachments|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_attachments:_initialize` v0.23.3:persistence/sqlite/gateway/hosted_room_attachments.py:62|
|room-work|EXERCISED|profile, root|`persistence.sqlite.gateway._hosted_work:initialize` v0.23.3:persistence/sqlite/gateway/_hosted_work.py:46|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.23.3:cron/jobs.py:1381|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.23.3:cron/jobs.py:2838|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.23.3:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`persistence.sqlite.conversation._store.sessions:delegate_descendant_ids` v0.23.3:persistence/sqlite/conversation/_store/sessions.py:1480; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v0.23.3:tui_gateway/session_notifications.py:506|
|acp-cwd|EXERCISED|profile, root|`persistence.sqlite.conversation._store.sessions:backfill_acp_session_cwd` v0.23.3:persistence/sqlite/conversation/_store/sessions.py:858|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`persistence.sqlite.conversation._store.sessions:backfill_repo_roots` v0.23.3:persistence/sqlite/conversation/_store/sessions.py:566|
|display-read|EXERCISED|profile, root|`persistence.sqlite.conversation._store.messages:_ensure_display_order` v0.23.3:persistence/sqlite/conversation/_store/messages.py:1198|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.23.3:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.3:plugins/hermes-achievements/dashboard/plugin_api.py:163|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.3:plugins/hermes-achievements/dashboard/plugin_api.py:163|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.3:plugins/hermes-achievements/dashboard/plugin_api.py:163|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.23.3:agent/prompt_builder.py:1240|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.23.3:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.23.4 (v0.23.4)

47/76 exercised; 0 failed; 29 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.23.4:hermes_cli/config.py:571|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.23.4:hermes_cli/left_core_migration.py:1081|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.23.4:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.23.4:tools/skills_sync.py:115|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.23.4:hermes_cli/profiles.py:1488|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.23.4:hermes_cli/config_backups.py:111; `hermes_cli.config_backups:backups_dir` v0.23.4:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.23.4:hermes_cli/config.py:1178|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.23.4:hermes_cli/gateway_multiplex_mode.py:233|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.23.4:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.23.4:hermes_cli/env_loader.py:717|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.23.4:hermes_cli/config.py:529|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`agent.checkpoints.manager:_migrate_legacy_store` v0.23.4:agent/checkpoints/manager.py:535|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.23.4:hermes_cli/container_boot.py:170|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.23.4:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.23.4:hermes_cli/auth.py:728|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.23.4:agent/credential_pool.py:2892|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v0.23.4:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.23.4:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v0.23.4:gateway/pairing.py:293|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.23.4:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.23.4:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`persistence.sqlite._holder:StoreHolder.__init__` v0.23.4:persistence/sqlite/_holder.py:299; `persistence.sqlite.conversation._store.search:fts_rebuild_status` v0.23.4:persistence/sqlite/conversation/_store/search.py:230; `persistence_assembly:open_persistence` v0.23.4:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.4:persistence_assembly.py:102|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.23.4:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.23.4:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.23.4:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.23.4:cron/executions.py:62; `cron.executions:_transaction` v0.23.4:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.23.4:cron/incidents.py:75; `cron.incidents:_transaction` v0.23.4:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.23.4:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.23.4:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.23.4:cron/notepad.py:48; `cron.notepad:_transaction` v0.23.4:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.23.4:gateway/session_api_media.py:70|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.23.4:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.23.4:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.23.4:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v0.23.4:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.23.4:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.23.4:plugins/platforms/discord/recovery.py:33|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.23.4:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.23.4:gateway/session_authority.py:1489|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.23.4:gateway/session.py:832; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.23.4:gateway/session_persistence.py:388; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.23.4:gateway/session_persistence.py:297|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`persistence.sqlite.gateway._routes:apply_telegram_topic_migration` v0.23.4:persistence/sqlite/gateway/_routes.py:318|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.23.4:gateway/delivery_ledger.py:306|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:list_rooms` v0.23.4:gateway/hosted_rooms.py:844; `persistence_assembly:open_persistence` v0.23.4:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.4:persistence_assembly.py:102|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_driver:_initialize_schema` v0.23.4:persistence/sqlite/gateway/hosted_room_driver.py:154|
|room-replica|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_replicas:_initialize_replica_schema` v0.23.4:persistence/sqlite/gateway/hosted_room_replicas.py:36|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.23.4:gateway/hosted_room_policy_checkpoint.py:23; `persistence_assembly:open_persistence` v0.23.4:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.4:persistence_assembly.py:102|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.23.4:gateway/hosted_room_policy_checkpoint.py:30|
|room-attachments|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_attachments:_initialize` v0.23.4:persistence/sqlite/gateway/hosted_room_attachments.py:62|
|room-work|EXERCISED|profile, root|`persistence.sqlite.gateway._hosted_work:initialize` v0.23.4:persistence/sqlite/gateway/_hosted_work.py:46|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.23.4:cron/jobs.py:1381|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.23.4:cron/jobs.py:2838|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.23.4:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`persistence.sqlite.conversation._store.sessions:delegate_descendant_ids` v0.23.4:persistence/sqlite/conversation/_store/sessions.py:1480; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v0.23.4:tui_gateway/session_notifications.py:506|
|acp-cwd|EXERCISED|profile, root|`persistence.sqlite.conversation._store.sessions:backfill_acp_session_cwd` v0.23.4:persistence/sqlite/conversation/_store/sessions.py:858|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`persistence.sqlite.conversation._store.sessions:backfill_repo_roots` v0.23.4:persistence/sqlite/conversation/_store/sessions.py:566|
|display-read|EXERCISED|profile, root|`persistence.sqlite.conversation._store.messages:_ensure_display_order` v0.23.4:persistence/sqlite/conversation/_store/messages.py:1198|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.23.4:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.4:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.4:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.4:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.23.4:agent/prompt_builder.py:1242|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.23.4:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.23.5 (v0.23.5)

47/76 exercised; 0 failed; 29 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.23.5:hermes_cli/config.py:571|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration:_pending` v0.23.5:hermes_cli/left_core_migration.py:1197|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.23.5:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.23.5:tools/skills_sync.py:115|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.23.5:hermes_cli/profiles.py:1488|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.23.5:hermes_cli/config_backups.py:111; `hermes_cli.config_backups:backups_dir` v0.23.5:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.23.5:hermes_cli/config.py:1178|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.23.5:hermes_cli/gateway_multiplex_mode.py:233|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.23.5:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.23.5:hermes_cli/env_loader.py:774|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.23.5:hermes_cli/config.py:529|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`agent.checkpoints.manager:_migrate_legacy_store` v0.23.5:agent/checkpoints/manager.py:536|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.23.5:hermes_cli/container_boot.py:170|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.23.5:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.23.5:hermes_cli/auth.py:728|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.23.5:agent/credential_pool.py:2892|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v0.23.5:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.23.5:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v0.23.5:gateway/pairing.py:293|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.23.5:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.23.5:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`persistence.sqlite._holder:StoreHolder.__init__` v0.23.5:persistence/sqlite/_holder.py:299; `persistence.sqlite.conversation._store.search:fts_rebuild_status` v0.23.5:persistence/sqlite/conversation/_store/search.py:248; `persistence_assembly:open_persistence` v0.23.5:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.5:persistence_assembly.py:102|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.23.5:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.23.5:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.23.5:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.23.5:cron/executions.py:62; `cron.executions:_transaction` v0.23.5:cron/executions.py:136; `cron.incidents:_initialize_schema` v0.23.5:cron/incidents.py:75; `cron.incidents:_transaction` v0.23.5:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.23.5:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.23.5:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.23.5:cron/notepad.py:48; `cron.notepad:_transaction` v0.23.5:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.23.5:gateway/session_api_media.py:70|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.23.5:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.23.5:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.23.5:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v0.23.5:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.23.5:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.23.5:plugins/platforms/discord/recovery.py:33|
|retain-open|NOT EXERCISED|requires plugin client||
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.23.5:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.23.5:gateway/session_authority.py:1494|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.23.5:gateway/session.py:832; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.23.5:gateway/session_persistence.py:470; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.23.5:gateway/session_persistence.py:349|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`persistence.sqlite.gateway._routes:apply_telegram_topic_migration` v0.23.5:persistence/sqlite/gateway/_routes.py:318|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.23.5:gateway/delivery_ledger.py:306|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:list_rooms` v0.23.5:gateway/hosted_rooms.py:844; `persistence_assembly:open_persistence` v0.23.5:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.5:persistence_assembly.py:102|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_driver:_initialize_schema` v0.23.5:persistence/sqlite/gateway/hosted_room_driver.py:154|
|room-replica|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_replicas:_initialize_replica_schema` v0.23.5:persistence/sqlite/gateway/hosted_room_replicas.py:36|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.23.5:gateway/hosted_room_policy_checkpoint.py:23; `persistence_assembly:open_persistence` v0.23.5:persistence_assembly.py:204; `persistence_assembly:profile_scope` v0.23.5:persistence_assembly.py:102|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.23.5:gateway/hosted_room_policy_checkpoint.py:30|
|room-attachments|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_attachments:_initialize` v0.23.5:persistence/sqlite/gateway/hosted_room_attachments.py:62|
|room-work|EXERCISED|profile, root|`persistence.sqlite.gateway._hosted_work:initialize` v0.23.5:persistence/sqlite/gateway/_hosted_work.py:46|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.23.5:cron/jobs.py:1381|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.23.5:cron/jobs.py:2838|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.23.5:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`persistence.sqlite.conversation._store.sessions:delegate_descendant_ids` v0.23.5:persistence/sqlite/conversation/_store/sessions.py:1499; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v0.23.5:tui_gateway/session_notifications.py:506|
|acp-cwd|EXERCISED|profile, root|`persistence.sqlite.conversation._store.sessions:backfill_acp_session_cwd` v0.23.5:persistence/sqlite/conversation/_store/sessions.py:877|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`persistence.sqlite.conversation._store.sessions:backfill_repo_roots` v0.23.5:persistence/sqlite/conversation/_store/sessions.py:585|
|display-read|EXERCISED|profile, root|`persistence.sqlite.conversation._store.messages:_ensure_display_order` v0.23.5:persistence/sqlite/conversation/_store/messages.py:1198|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.23.5:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.5:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.5:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.5:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.23.5:agent/prompt_builder.py:1242|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.23.5:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 0.23.6 (v0.23.6)

47/76 exercised; 0 failed; 29 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v0.23.6:hermes_cli/config.py:563|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration.migrate:_pending` v0.23.6:hermes_cli/left_core_migration/migrate.py:246|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v0.23.6:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v0.23.6:tools/skills_sync.py:115|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v0.23.6:hermes_cli/profiles.py:1488|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v0.23.6:hermes_cli/config_backups.py:111; `hermes_cli.config_backups:backups_dir` v0.23.6:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v0.23.6:hermes_cli/config.py:1170|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v0.23.6:hermes_cli/gateway_multiplex_mode.py:233|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v0.23.6:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v0.23.6:hermes_cli/env_loader.py:822|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v0.23.6:hermes_cli/config.py:521|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`agent.checkpoints.manager:_migrate_legacy_store` v0.23.6:agent/checkpoints/manager.py:535|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v0.23.6:hermes_cli/container_boot.py:175|
|gateway-intent|NOT EXERCISED|read only; no runtime owner|`hermes_cli.container_boot:_read_desired_state` v0.23.6:hermes_cli/container_boot.py:305|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v0.23.6:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v0.23.6:hermes_cli/auth.py:728|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v0.23.6:agent/credential_pool.py:2803|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v0.23.6:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v0.23.6:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v0.23.6:gateway/pairing.py:293|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v0.23.6:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v0.23.6:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`persistence.sqlite._holder:StoreHolder.__init__` v0.23.6:persistence/sqlite/_holder.py:299; `persistence.sqlite.conversation._store.search:fts_rebuild_status` v0.23.6:persistence/sqlite/conversation/_store/search.py:248; `persistence_assembly:open_persistence` v0.23.6:persistence_assembly.py:218; `persistence_assembly:profile_scope` v0.23.6:persistence_assembly.py:116|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v0.23.6:hermes_cli/kanban_db_connect.py:715; `hermes_cli.kanban_db_connect:init_db` v0.23.6:hermes_cli/kanban_db_connect.py:803|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v0.23.6:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v0.23.6:cron/executions.py:69; `cron.executions:_transaction` v0.23.6:cron/executions.py:143; `cron.incidents:_initialize_schema` v0.23.6:cron/incidents.py:75; `cron.incidents:_transaction` v0.23.6:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v0.23.6:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v0.23.6:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v0.23.6:cron/notepad.py:48; `cron.notepad:_transaction` v0.23.6:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v0.23.6:gateway/session_api_media.py:70|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v0.23.6:gateway/platforms/api_server_response_store.py:52|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v0.23.6:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v0.23.6:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v0.23.6:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v0.23.6:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v0.23.6:plugins/platforms/discord/recovery.py:33|
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v0.23.6:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v0.23.6:gateway/session_authority.py:1510|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v0.23.6:gateway/session.py:841; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v0.23.6:gateway/session_persistence.py:470; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v0.23.6:gateway/session_persistence.py:349|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`persistence.sqlite.gateway._routes:apply_telegram_topic_migration` v0.23.6:persistence/sqlite/gateway/_routes.py:364|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v0.23.6:gateway/delivery_ledger.py:306|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:list_rooms` v0.23.6:gateway/hosted_rooms.py:844; `persistence_assembly:open_persistence` v0.23.6:persistence_assembly.py:218; `persistence_assembly:profile_scope` v0.23.6:persistence_assembly.py:116|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_driver:_initialize_schema` v0.23.6:persistence/sqlite/gateway/hosted_room_driver.py:154|
|room-replica|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_replicas:_initialize_replica_schema` v0.23.6:persistence/sqlite/gateway/hosted_room_replicas.py:36|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v0.23.6:gateway/hosted_room_policy_checkpoint.py:23; `persistence_assembly:open_persistence` v0.23.6:persistence_assembly.py:218; `persistence_assembly:profile_scope` v0.23.6:persistence_assembly.py:116|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v0.23.6:gateway/hosted_room_policy_checkpoint.py:30|
|room-attachments|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_attachments:_initialize` v0.23.6:persistence/sqlite/gateway/hosted_room_attachments.py:62|
|room-work|EXERCISED|profile, root|`persistence.sqlite.gateway._hosted_work:initialize` v0.23.6:persistence/sqlite/gateway/_hosted_work.py:46|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v0.23.6:cron/jobs.py:1381|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v0.23.6:cron/jobs.py:2836|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v0.23.6:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`persistence.sqlite.conversation._store.sessions:delegate_descendant_ids` v0.23.6:persistence/sqlite/conversation/_store/sessions.py:1505; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v0.23.6:tui_gateway/session_notifications.py:506|
|acp-cwd|EXERCISED|profile, root|`persistence.sqlite.conversation._store.sessions:backfill_acp_session_cwd` v0.23.6:persistence/sqlite/conversation/_store/sessions.py:883|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`persistence.sqlite.conversation._store.sessions:backfill_repo_roots` v0.23.6:persistence/sqlite/conversation/_store/sessions.py:591|
|display-read|EXERCISED|profile, root|`persistence.sqlite.conversation._store.messages:_ensure_display_order` v0.23.6:persistence/sqlite/conversation/_store/messages.py:1232|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v0.23.6:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v0.23.6:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v0.23.6:agent/prompt_builder.py:1242|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v0.23.6:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 1.0.0 (v1.0.0)

47/77 exercised; 0 failed; 30 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v1.0.0:hermes_cli/config.py:564|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration.migrate:_pending` v1.0.0:hermes_cli/left_core_migration/migrate.py:273|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v1.0.0:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v1.0.0:tools/skills_sync.py:116|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v1.0.0:hermes_cli/profiles.py:1489|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v1.0.0:hermes_cli/config_backups.py:111; `hermes_cli.config_backups:backups_dir` v1.0.0:hermes_cli/config_backups.py:30|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v1.0.0:hermes_cli/config.py:1171|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v1.0.0:hermes_cli/gateway_multiplex_mode.py:233|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v1.0.0:hermes_cli/relay_plugin_migrate.py:152|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v1.0.0:hermes_cli/env_loader.py:822|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v1.0.0:hermes_cli/config.py:522|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`agent.checkpoints.manager:_migrate_legacy_store` v1.0.0:agent/checkpoints/manager.py:535|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v1.0.0:hermes_cli/container_boot.py:175|
|gateway-intent|NOT EXERCISED|read only; no runtime owner|`hermes_cli.container_boot:_read_desired_state` v1.0.0:hermes_cli/container_boot.py:305|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v1.0.0:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v1.0.0:hermes_cli/auth.py:720|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v1.0.0:agent/credential_pool.py:2781|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v1.0.0:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v1.0.0:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v1.0.0:gateway/pairing.py:293|
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v1.0.0:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v1.0.0:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`persistence.sqlite._holder:StoreHolder.__init__` v1.0.0:persistence/sqlite/_holder.py:312; `persistence.sqlite.conversation._store.search:fts_rebuild_status` v1.0.0:persistence/sqlite/conversation/_store/search.py:249; `persistence_assembly:open_persistence` v1.0.0:persistence_assembly.py:221; `persistence_assembly:profile_scope` v1.0.0:persistence_assembly.py:117|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v1.0.0:hermes_cli/kanban_db_connect.py:737; `hermes_cli.kanban_db_connect:init_db` v1.0.0:hermes_cli/kanban_db_connect.py:828|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v1.0.0:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v1.0.0:cron/executions.py:69; `cron.executions:_transaction` v1.0.0:cron/executions.py:143; `cron.incidents:_initialize_schema` v1.0.0:cron/incidents.py:75; `cron.incidents:_transaction` v1.0.0:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v1.0.0:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v1.0.0:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v1.0.0:cron/notepad.py:48; `cron.notepad:_transaction` v1.0.0:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v1.0.0:gateway/session_api_media.py:70|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v1.0.0:gateway/platforms/api_server_response_store.py:51|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v1.0.0:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v1.0.0:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v1.0.0:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v1.0.0:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v1.0.0:plugins/platforms/discord/recovery.py:33|
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v1.0.0:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|metrics-latch|NOT EXERCISED|no daily event||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v1.0.0:gateway/session_authority.py:1802|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.session:SessionStore.__init__` v1.0.0:gateway/session.py:870; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v1.0.0:gateway/session_persistence.py:470; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v1.0.0:gateway/session_persistence.py:349|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`persistence.sqlite.gateway._routes:apply_telegram_topic_migration` v1.0.0:persistence/sqlite/gateway/_routes.py:364|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v1.0.0:gateway/delivery_ledger.py:306|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:list_rooms` v1.0.0:gateway/hosted_rooms.py:845; `persistence_assembly:open_persistence` v1.0.0:persistence_assembly.py:221; `persistence_assembly:profile_scope` v1.0.0:persistence_assembly.py:117|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_driver:_initialize_schema` v1.0.0:persistence/sqlite/gateway/hosted_room_driver.py:154|
|room-replica|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_replicas:_initialize_replica_schema` v1.0.0:persistence/sqlite/gateway/hosted_room_replicas.py:50|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v1.0.0:gateway/hosted_room_policy_checkpoint.py:23; `persistence_assembly:open_persistence` v1.0.0:persistence_assembly.py:221; `persistence_assembly:profile_scope` v1.0.0:persistence_assembly.py:117|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v1.0.0:gateway/hosted_room_policy_checkpoint.py:30|
|room-attachments|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_attachments:_initialize` v1.0.0:persistence/sqlite/gateway/hosted_room_attachments.py:62|
|room-work|EXERCISED|profile, root|`persistence.sqlite.gateway._hosted_work:initialize` v1.0.0:persistence/sqlite/gateway/_hosted_work.py:46|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v1.0.0:cron/jobs.py:1386|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v1.0.0:cron/jobs.py:2871|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v1.0.0:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`persistence.sqlite.conversation._store.sessions:delegate_descendant_ids` v1.0.0:persistence/sqlite/conversation/_store/sessions.py:1552; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v1.0.0:tui_gateway/session_notifications.py:506|
|acp-cwd|EXERCISED|profile, root|`persistence.sqlite.conversation._store.sessions:backfill_acp_session_cwd` v1.0.0:persistence/sqlite/conversation/_store/sessions.py:904|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`persistence.sqlite.conversation._store.sessions:backfill_repo_roots` v1.0.0:persistence/sqlite/conversation/_store/sessions.py:612|
|display-read|EXERCISED|profile, root|`persistence.sqlite.conversation._store.messages:_ensure_display_order` v1.0.0:persistence/sqlite/conversation/_store/messages.py:1261|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v1.0.0:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.0:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v1.0.0:agent/prompt_builder.py:1245|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v1.0.0:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 1.0.1 (v1.0.1)

47/78 exercised; 0 failed; 31 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v1.0.1:hermes_cli/config.py:565|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration.migrate:_pending` v1.0.1:hermes_cli/left_core_migration/migrate.py:271|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v1.0.1:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v1.0.1:tools/skills_sync.py:116|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v1.0.1:hermes_cli/profiles.py:1489|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v1.0.1:hermes_cli/config_backups.py:153; `hermes_cli.config_backups:backups_dir` v1.0.1:hermes_cli/config_backups.py:32|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v1.0.1:hermes_cli/config.py:1172|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v1.0.1:hermes_cli/gateway_multiplex_mode.py:233|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v1.0.1:hermes_cli/relay_plugin_migrate.py:147|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v1.0.1:hermes_cli/env_loader.py:800|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v1.0.1:hermes_cli/config.py:523|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`agent.checkpoints.manager:_migrate_legacy_store` v1.0.1:agent/checkpoints/manager.py:535|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v1.0.1:hermes_cli/container_boot.py:175|
|gateway-intent|NOT EXERCISED|read only; no runtime owner|`hermes_cli.container_boot:_read_desired_state` v1.0.1:hermes_cli/container_boot.py:305|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v1.0.1:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v1.0.1:hermes_cli/auth.py:720|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v1.0.1:agent/credential_pool.py:2778|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v1.0.1:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v1.0.1:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v1.0.1:gateway/pairing.py:293|
|capture-client-evidence-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v1.0.1:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v1.0.1:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`persistence.sqlite._holder:StoreHolder.__init__` v1.0.1:persistence/sqlite/_holder.py:312; `persistence.sqlite.conversation._store.search:fts_rebuild_status` v1.0.1:persistence/sqlite/conversation/_store/search.py:249; `persistence_assembly:open_persistence` v1.0.1:persistence_assembly.py:236; `persistence_assembly:profile_scope` v1.0.1:persistence_assembly.py:130|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v1.0.1:hermes_cli/kanban_db_connect.py:737; `hermes_cli.kanban_db_connect:init_db` v1.0.1:hermes_cli/kanban_db_connect.py:828|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v1.0.1:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v1.0.1:cron/executions.py:69; `cron.executions:_transaction` v1.0.1:cron/executions.py:143; `cron.incidents:_initialize_schema` v1.0.1:cron/incidents.py:75; `cron.incidents:_transaction` v1.0.1:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v1.0.1:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v1.0.1:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v1.0.1:cron/notepad.py:48; `cron.notepad:_transaction` v1.0.1:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v1.0.1:gateway/session_api_media.py:70|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v1.0.1:gateway/platforms/api_server_response_store.py:51|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v1.0.1:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v1.0.1:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v1.0.1:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v1.0.1:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v1.0.1:plugins/platforms/discord/recovery.py:33|
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v1.0.1:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|metrics-latch|NOT EXERCISED|no daily event||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v1.0.1:gateway/session_authority.py:1824|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.run_startup:GatewayStartupMixin._start_recover_previous_run` v1.0.1:gateway/run_startup.py:1182; `gateway.session:SessionStore.__init__` v1.0.1:gateway/session.py:870; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v1.0.1:gateway/session_persistence.py:752; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v1.0.1:gateway/session_persistence.py:379|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`persistence.sqlite.gateway._routes:apply_telegram_topic_migration` v1.0.1:persistence/sqlite/gateway/_routes.py:364|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v1.0.1:gateway/delivery_ledger.py:306|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:list_rooms` v1.0.1:gateway/hosted_rooms.py:398; `persistence_assembly:open_persistence` v1.0.1:persistence_assembly.py:236; `persistence_assembly:profile_scope` v1.0.1:persistence_assembly.py:130|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_driver:_initialize_schema` v1.0.1:persistence/sqlite/gateway/hosted_room_driver.py:154|
|room-replica|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_replicas:_initialize_replica_schema` v1.0.1:persistence/sqlite/gateway/hosted_room_replicas.py:50|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v1.0.1:gateway/hosted_room_policy_checkpoint.py:23; `persistence_assembly:open_persistence` v1.0.1:persistence_assembly.py:236; `persistence_assembly:profile_scope` v1.0.1:persistence_assembly.py:130|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v1.0.1:gateway/hosted_room_policy_checkpoint.py:30|
|room-attachments|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_attachments:_initialize` v1.0.1:persistence/sqlite/gateway/hosted_room_attachments.py:62|
|room-work|EXERCISED|profile, root|`persistence.sqlite.gateway._hosted_work:initialize` v1.0.1:persistence/sqlite/gateway/_hosted_work.py:46|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v1.0.1:cron/jobs.py:1386|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v1.0.1:cron/jobs.py:2871|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v1.0.1:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`persistence.sqlite.conversation._store.sessions:delegate_descendant_ids` v1.0.1:persistence/sqlite/conversation/_store/sessions.py:1552; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v1.0.1:tui_gateway/session_notifications.py:506|
|acp-cwd|EXERCISED|profile, root|`persistence.sqlite.conversation._store.sessions:backfill_acp_session_cwd` v1.0.1:persistence/sqlite/conversation/_store/sessions.py:904|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`persistence.sqlite.conversation._store.sessions:backfill_repo_roots` v1.0.1:persistence/sqlite/conversation/_store/sessions.py:612|
|display-read|EXERCISED|profile, root|`persistence.sqlite.conversation._store.messages:_ensure_display_order` v1.0.1:persistence/sqlite/conversation/_store/messages.py:1261|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v1.0.1:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.1:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v1.0.1:agent/prompt_builder.py:1245|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v1.0.1:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## 1.0.2 (v1.0.2)

47/78 exercised; 0 failed; 31 not exercised.

|Pass|Status|Scope or reason|Tagged entry points|
|---|---|---|---|
|home-ensure|EXERCISED|profile, root|`hermes_cli.config:ensure_hermes_home` v1.0.2:hermes_cli/config.py:553|
|left-core|NOT EXERCISED|local pending check, no plugin installation|`hermes_cli.left_core_migration.migrate:_pending` v1.0.2:hermes_cli/left_core_migration/migrate.py:271|
|plugin-receipts|NOT EXERCISED|metadata read only, no live catalog install|`hermes_cli.plugins_cmd_git:_read_install_metadata` v1.0.2:hermes_cli/plugins_cmd_git.py:38|
|skills-stock|NOT EXERCISED|manifest inspection only; no bundled stock deployment|`tools.skills_sync:_read_manifest` v1.0.2:tools/skills_sync.py:116|
|seed-profile-env|EXERCISED|root|`hermes_cli.profiles:backfill_profile_envs` v1.0.2:hermes_cli/profiles.py:1489|
|config-backups|EXERCISED|profile, root|`hermes_cli.config_backups:_sweep_legacy_siblings` v1.0.2:hermes_cli/config_backups.py:153; `hermes_cli.config_backups:backups_dir` v1.0.2:hermes_cli/config_backups.py:32|
|config-migration|EXERCISED|profile, root|`hermes_cli.config:migrate_config` v1.0.2:hermes_cli/config.py:1160|
|protected-model|NOT EXERCISED|no update snapshot||
|plugin-defaults|NOT EXERCISED|live plugin catalogue and installer prohibited||
|multiplex-summary|EXERCISED|root|`hermes_cli.gateway_multiplex_mode:consume_rewritten_notice` v1.0.2:hermes_cli/gateway_multiplex_mode.py:233|
|relay-exporters|EXERCISED|profile, root|`hermes_cli.relay_plugin_migrate:migrate_profile_relay_env` v1.0.2:hermes_cli/relay_plugin_migrate.py:147|
|dotenv-start|EXERCISED|profile, root|`hermes_cli.env_loader:_sanitize_env_file_if_needed` v1.0.2:hermes_cli/env_loader.py:800|
|stock-persona|EXERCISED|profile, root|`hermes_cli.config:_ensure_default_soul_md` v1.0.2:hermes_cli/config.py:511|
|checkpoint-open|NOT EXERCISED|legacy archive only; no git initialization|`agent.checkpoints.manager:_migrate_legacy_store` v1.0.2:agent/checkpoints/manager.py:535|
|container-intent|EXERCISED|root|`hermes_cli.container_boot:_maybe_migrate_legacy_gateway_run_state` v1.0.2:hermes_cli/container_boot.py:175|
|gateway-intent|NOT EXERCISED|read only; no runtime owner|`hermes_cli.container_boot:_read_desired_state` v1.0.2:hermes_cli/container_boot.py:305|
|multiplex-default|NOT EXERCISED|blocker check only; no coordinator decision persisted|`hermes_cli.gateway_multiplex_mode:implicit_multiplex_blocker` v1.0.2:hermes_cli/gateway_multiplex_mode.py:147|
|auth-open|EXERCISED|profile, root|`hermes_cli.auth:_load_auth_store` v1.0.2:hermes_cli/auth.py:720|
|custom-pool-key|NOT EXERCISED|no historical alias||
|pool-open|EXERCISED|profile, root|`agent.credential_pool:load_pool` v1.0.2:agent/credential_pool.py:2778|
|custom-address|EXERCISED|profile, root|`agent.custom_entry_pool:entry_scoped_pool` v1.0.2:agent/custom_entry_pool.py:42|
|pairing-open|EXERCISED|profile, root|`gateway.pairing:PairingStore.__init__` v1.0.2:gateway/pairing.py:345; `gateway.pairing:_migrate_split_pairing_dirs` v1.0.2:gateway/pairing.py:293|
|capture-client-evidence-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|normalize-client-method-open|NOT EXERCISED|feature absent on empty input; frozen base lacks mcp SDK||
|bind-refresh-issuer-open|NOT EXERCISED|no verified OAuth metadata transport||
|vault-key|NOT EXERCISED|no encrypted vault||
|proxy-mode|NOT EXERCISED|read probe only; absent proxy directory|`agent.proxy_sources.iron_proxy:_proxy_state_dir_ro` v1.0.2:agent/proxy_sources/iron_proxy.py:149|
|install-identity|EXERCISED|root|`hermes_cli.install_identity:read_or_create_install_id` v1.0.2:hermes_cli/install_identity.py:61|
|state-open|EXERCISED|profile, root|`persistence.sqlite._holder:StoreHolder.__init__` v1.0.2:persistence/sqlite/_holder.py:312; `persistence.sqlite.conversation._store.search:fts_rebuild_status` v1.0.2:persistence/sqlite/conversation/_store/search.py:249; `persistence_assembly:open_persistence` v1.0.2:persistence_assembly.py:236; `persistence_assembly:profile_scope` v1.0.2:persistence_assembly.py:130|
|board-open|EXERCISED|root|`hermes_cli.kanban_db_connect:connect` v1.0.2:hermes_cli/kanban_db_connect.py:737; `hermes_cli.kanban_db_connect:init_db` v1.0.2:hermes_cli/kanban_db_connect.py:828|
|projects-open|EXERCISED|profile, root|`hermes_cli.projects_db:connect` v1.0.2:hermes_cli/projects_db.py:114|
|executions-open|EXERCISED|profile, root|`cron.executions:_initialize_schema` v1.0.2:cron/executions.py:69; `cron.executions:_transaction` v1.0.2:cron/executions.py:143; `cron.incidents:_initialize_schema` v1.0.2:cron/incidents.py:75; `cron.incidents:_transaction` v1.0.2:cron/incidents.py:106|
|deliveries-open|EXERCISED|profile, root|`cron.delivery_queue:_initialize_schema` v1.0.2:cron/delivery_queue.py:89; `cron.delivery_queue:_transaction` v1.0.2:cron/delivery_queue.py:154|
|notepad-open|EXERCISED|profile, root|`cron.notepad:_initialize_schema` v1.0.2:cron/notepad.py:48; `cron.notepad:_transaction` v1.0.2:cron/notepad.py:60|
|api-compaction|EXERCISED|profile, root|`gateway.session_api_media:compact_settled_api_payloads` v1.0.2:gateway/session_api_media.py:70|
|responses-open|EXERCISED|profile, root|`gateway.platforms.api_server_response_store:ResponseStore.__init__` v1.0.2:gateway/platforms/api_server_response_store.py:51|
|idempotency-open|EXERCISED|profile, root|`gateway.platforms.api_server_run_idempotency:RunIdempotencyStore.__init__` v1.0.2:gateway/platforms/api_server_run_idempotency.py:69|
|verification-open|EXERCISED|profile, root|`agent.verification_evidence:_connect` v1.0.2:agent/verification_evidence.py:137; `agent.verification_evidence:_ensure_schema` v1.0.2:agent/verification_evidence.py:149|
|discord-open|EXERCISED|profile, root|`plugins.platforms.discord.recovery:DiscordRecoveryStore.__init__` v1.0.2:plugins/platforms/discord/recovery.py:25; `plugins.platforms.discord.recovery:DiscordRecoveryStore.call` v1.0.2:plugins/platforms/discord/recovery.py:33|
|metrics-open|EXERCISED|profile, root|`hermes_cli.observability.shared_metrics:SharedMetricsStore.__init__` v1.0.2:hermes_cli/observability/shared_metrics.py:209|
|metrics-compact|NOT EXERCISED|no export consent||
|metrics-latch|NOT EXERCISED|no daily event||
|resume-import|NOT EXERCISED|requires a live profile-scoped resume miss||
|owner-boot|EXERCISED|profile, root|`gateway.session_authority:backfill_legacy_session_owners` v1.0.2:gateway/session_authority.py:1824|
|reset-reopen|NOT EXERCISED|no reset request||
|route-load|EXERCISED|profile, root|`gateway.run_startup:GatewayStartupMixin._start_recover_previous_run` v1.0.2:gateway/run_startup.py:1182; `gateway.session:SessionStore.__init__` v1.0.2:gateway/session.py:870; `gateway.session_persistence:SessionPersistenceMixin._ensure_loaded_locked` v1.0.2:gateway/session_persistence.py:752; `gateway.session_persistence:SessionPersistenceMixin.close_all_db_handles` v1.0.2:gateway/session_persistence.py:379|
|slack-adoption|NOT EXERCISED|no Slack workspace||
|native-adoption|NOT EXERCISED|no native actor||
|telegram-open|EXERCISED|profile, root|`persistence.sqlite.gateway._routes:apply_telegram_topic_migration` v1.0.2:persistence/sqlite/gateway/_routes.py:364|
|delivery-ledger|EXERCISED|profile, root|`gateway.delivery_ledger:sweep_recoverable` v1.0.2:gateway/delivery_ledger.py:306|
|room-open|EXERCISED|profile, root|`gateway.hosted_rooms:list_rooms` v1.0.2:gateway/hosted_rooms.py:398; `persistence_assembly:open_persistence` v1.0.2:persistence_assembly.py:236; `persistence_assembly:profile_scope` v1.0.2:persistence_assembly.py:130|
|room-handoff|NOT EXERCISED|no gateway ownership epoch||
|room-driver|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_driver:_initialize_schema` v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154|
|room-replica|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_replicas:_initialize_replica_schema` v1.0.2:persistence/sqlite/gateway/hosted_room_replicas.py:50|
|room-policy|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.__init__` v1.0.2:gateway/hosted_room_policy_checkpoint.py:23; `persistence_assembly:open_persistence` v1.0.2:persistence_assembly.py:236; `persistence_assembly:profile_scope` v1.0.2:persistence_assembly.py:130|
|room-replay|EXERCISED|profile, root|`gateway.hosted_room_policy_checkpoint:HostedRoomPolicyCheckpoint.sync` v1.0.2:gateway/hosted_room_policy_checkpoint.py:30|
|room-attachments|EXERCISED|profile, root|`persistence.sqlite.gateway.hosted_room_attachments:_initialize` v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:62|
|room-work|EXERCISED|profile, root|`persistence.sqlite.gateway._hosted_work:initialize` v1.0.2:persistence/sqlite/gateway/_hosted_work.py:46|
|room-adopt|NOT EXERCISED|no legacy membership||
|mail-drain|NOT EXERCISED|no pending deliveries||
|jobs-load|EXERCISED|profile, root|`cron.jobs:load_jobs` v1.0.2:cron/jobs.py:1386|
|jobs-scan|EXERCISED|profile, root|`cron.jobs:get_due_jobs` v1.0.2:cron/jobs.py:2871|
|jobs-desktop|NOT EXERCISED|no desktop action||
|jobs-redact|NOT EXERCISED|no run event||
|suggestions-save|NOT EXERCISED|read only; no suggestion edit|`cron.suggestions:_load_raw` v1.0.2:cron/suggestions.py:55|
|notify-identity|NOT EXERCISED|no notification subscription edit||
|tui-reclaim|EXERCISED|root|`persistence.sqlite.conversation._store.sessions:delegate_descendant_ids` v1.0.2:persistence/sqlite/conversation/_store/sessions.py:1552; `tui_gateway.session_notifications:_kb_reclaim_stray_subs` v1.0.2:tui_gateway/session_notifications.py:506|
|acp-cwd|EXERCISED|profile, root|`persistence.sqlite.conversation._store.sessions:backfill_acp_session_cwd` v1.0.2:persistence/sqlite/conversation/_store/sessions.py:904|
|project-roots|NOT EXERCISED|empty verified map; no repository pairs|`persistence.sqlite.conversation._store.sessions:backfill_repo_roots` v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612|
|display-read|EXERCISED|profile, root|`persistence.sqlite.conversation._store.messages:_ensure_display_order` v1.0.2:persistence/sqlite/conversation/_store/messages.py:1261|
|desktop-lift|NOT EXERCISED|requires Electron userData and keychain||
|model-files|NOT EXERCISED|only adoption, no runtime provisioning|`hermes_cli.local_runtime.bootstrap:adopt_legacy_models` v1.0.2:hermes_cli/local_runtime/bootstrap.py:93|
|dashboard-scan-snapshot|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-scan-checkpoint|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|dashboard-state|EXERCISED|profile, root|`plugins.hermes-achievements.dashboard.plugin_api:_data_file` v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161|
|prompt-index|EXERCISED|profile, root|`agent.prompt_builder:build_skills_system_prompt` v1.0.2:agent/prompt_builder.py:1245|
|channel-index|EXERCISED|profile, root|`gateway.channel_directory:build_channel_directory` v1.0.2:gateway/channel_directory.py:132|
|boot-record|NOT EXERCISED|no desktop bootstrap||

## Traceback tails

`fresh-0.20.0__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.0__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.1__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.1__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.2__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.2__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.3__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.3__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.4__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.4__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.5__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.5__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.6__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.20.6__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.0__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.0__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.1__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.1__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.2__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.2__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.3__0.21.4.log`
```
    self._init_schema()
  File "/src/hermes_state_schema.py", line 995, in _init_schema
    self._init_fts(cursor)
  File "/src/hermes_state_schema.py", line 1173, in _init_fts
    self._migrate_misaligned_fts_source(cursor, legacy=legacy_fts)
  File "/src/hermes_state_schema.py", line 375, in _migrate_misaligned_fts_source
    cursor.execute("ROLLBACK TO SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
`fresh-0.21.3__0.21.4.log`
```
  File "/src/hermes_state_schema.py", line 373, in _migrate_misaligned_fts_source
    cursor.execute("RELEASE SAVEPOINT fts_align_empty")
sqlite3.OperationalError: no such savepoint: fts_align_empty
```
## Rejected and pilot inputs (not canonical stages)

`negative-duplicate/0.21.5__0.21.6.log`
```
  File "/venv/lib/python3.14/site-packages/ruamel/yaml/constructor.py", line 249, in construct_mapping
    if self.check_mapping_key(node, key_node, mapping, key, value):
       ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/venv/lib/python3.14/site-packages/ruamel/yaml/constructor.py", line 281, in check_mapping_key
    raise DuplicateKeyError(*args)
ruamel.yaml.constructor.DuplicateKeyError: while constructing a mapping
```
`negative-duplicate/0.21.5__0.21.6.log`
```
  File "/venv/lib/python3.14/site-packages/ruamel/yaml/constructor.py", line 249, in construct_mapping
    if self.check_mapping_key(node, key_node, mapping, key, value):
       ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/venv/lib/python3.14/site-packages/ruamel/yaml/constructor.py", line 281, in check_mapping_key
    raise DuplicateKeyError(*args)
ruamel.yaml.constructor.DuplicateKeyError: while constructing a mapping
```
`negative-duplicate/0.21.5__0.21.6.log`
```
                        ~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/src/hermes_cli/config_version_stamp.py", line 45, in read_config_version_stamp
    raise InvalidUserConfigError(
        f"Cannot inspect {config_path}: config.yaml is not valid YAML ({e})"
    ) from e
hermes_cli.config.InvalidUserConfigError: Cannot inspect /work/home/profiles/fixture/config.yaml: config.yaml is not valid YAML (while constructing a mapping
```
`pilots/logs/0.20.0__0.20.0.log`
```
  File "/driver/adapter.py", line 19, in call
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "/src/hermes_cli/observability/shared_metrics.py", line 75, in record_counter
    raise ValueError(f"Unsupported shared metric: {metric_name}")
ValueError: Unsupported shared metric: fixture.counter
```
`pilots/logs/0.20.0__0.20.0.log`
```
USER_OR_LEGACY mcp-tokens/fixture.client.json
USER_OR_LEGACY mcp-tokens/fixture.json
USER_OR_LEGACY mcp-tokens/fixture.meta.json
USER_OR_LEGACY mcp-tokens/untouched.client.json
probe: real home absent; home write blocked; TCP blocked: [Errno 101] Network is unreachable
/venv/bin/python: can't open file '/driver/settle3.py': [Errno 2] No such file or directory
```
`pilots/logs/0.21.1__0.21.1.log`
```
  File "/driver/dump.py", line 59, in snapshot
    entry.update(database(p))
                 ^^^^^^^^^^^
  File "/driver/dump.py", line 25, in database
    raise ValueError(f"live WAL: {p}")
ValueError: live WAL: /work/home/profiles/fixture/state.db
```
`pilots/logs/0.21.1__0.21.1.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 0.21.1 -> 0.21.1
```
`pilots/logs/0.21.5__0.21.5.log`
```
           ^^^^^^^^^^^^^^^^^^^
  File "/src/hermes_cli/observability/shared_metrics.py", line 227, in record_counter
    self._validate_counter(metric_name, dimensions, resource)
  File "/src/hermes_cli/observability/shared_metrics.py", line 238, in _validate_counter
    raise ValueError(f"Unsupported shared metric: {metric_name}")
ValueError: Unsupported shared metric: fixture.counter
```
`pilots/logs/0.21.5__0.21.5.log`
```
USER_OR_LEGACY mcp-tokens/fixture.client.json
USER_OR_LEGACY mcp-tokens/fixture.json
USER_OR_LEGACY mcp-tokens/fixture.meta.json
USER_OR_LEGACY mcp-tokens/untouched.client.json
probe: real home absent; home write blocked; TCP blocked: [Errno 101] Network is unreachable
/venv/bin/python: can't open file '/driver/settle3.py': [Errno 2] No such file or directory
```
`pilots/logs/0.21.5__0.21.5.log`
```
  File "/driver/dump.py", line 59, in snapshot
    entry.update(database(p))
                 ^^^^^^^^^^^
  File "/driver/dump.py", line 25, in database
    raise ValueError(f"live WAL: {p}")
ValueError: live WAL: /work/home/profiles/fixture/state.db
```
`pilots/logs/0.21.5__0.21.5.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 0.21.5 -> 0.21.5
```
`pilots/logs/0.22.1__0.22.1.log`
```
  File "/src/hermes_cli/observability/shared_metrics.py", line 267, in record_counter
    self._validate_counter(metric_name, dimensions, resource)
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/src/hermes_cli/observability/shared_metrics.py", line 382, in _validate_counter
    raise ValueError(f"Unsupported shared metric: {metric_name}")
ValueError: Unsupported shared metric: fixture.counter
```
`pilots/logs/0.22.1__0.22.1.log`
```
    stores()
    ~~~~~~^^
  File "/driver/seed3.py", line 129, in stores
    dims={k:sorted(vals)[0] for k,vals in contract._COUNTER_DIMENSION_VALUES[name].items()}
            ~~~~~~^^^^^^
TypeError: '_CatalogValues' object is not iterable
```
`pilots/logs/0.22.1__0.22.1.log`
```
  File "/driver/dump.py", line 59, in snapshot
    entry.update(database(p))
                 ~~~~~~~~^^^
  File "/driver/dump.py", line 25, in database
    raise ValueError(f"live WAL: {p}")
ValueError: live WAL: /work/home/profiles/fixture/state.db
```
`pilots/logs/0.22.1__0.22.1.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 0.22.1 -> 0.22.1
```
`pilots/logs/0.22.2__0.22.2.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 0.22.2 -> 0.22.2
```
`pilots/logs/0.23.1__0.23.1.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 0.23.1 -> 0.23.1
```
`pilots/logs/0.23.3__0.23.3.log`
```
  File "/src/hermes_cli/observability/shared_metrics.py", line 287, in record_counter
    self._validate_counter(metric_name, dimensions, resource)
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/src/hermes_cli/observability/shared_metrics.py", line 402, in _validate_counter
    raise ValueError(f"Unsupported shared metric: {metric_name}")
ValueError: Unsupported shared metric: fixture.counter
```
`pilots/logs/0.23.3__0.23.3.log`
```
    stores()
    ~~~~~~^^
  File "/driver/seed3.py", line 129, in stores
    dims={k:sorted(vals)[0] for k,vals in contract._COUNTER_DIMENSION_VALUES[name].items()}
            ~~~~~~^^^^^^
TypeError: '_CatalogValues' object is not iterable
```
`pilots/logs/0.23.3__0.23.3.log`
```
  File "/driver/dump.py", line 59, in snapshot
    entry.update(database(p))
                 ~~~~~~~~^^^
  File "/driver/dump.py", line 25, in database
    raise ValueError(f"live WAL: {p}")
ValueError: live WAL: /work/home/profiles/fixture/state.db
```
`pilots/logs/0.23.3__0.23.3.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 0.23.3 -> 0.23.3
```
`pilots/logs/0.23.6__0.23.6.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 0.23.6 -> 0.23.6
```
`pilots/logs/1.0.2__1.0.2.log`
```
  File "/src/hermes_cli/observability/shared_metrics.py", line 287, in record_counter
    self._validate_counter(metric_name, dimensions, resource)
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/src/hermes_cli/observability/shared_metrics.py", line 420, in _validate_counter
    raise ValueError(f"Unsupported shared metric: {metric_name}")
ValueError: Unsupported shared metric: fixture.counter
```
`pilots/logs/1.0.2__1.0.2.log`
```
    stores()
    ~~~~~~^^
  File "/driver/seed3.py", line 129, in stores
    dims={k:sorted(vals)[0] for k,vals in contract._COUNTER_DIMENSION_VALUES[name].items()}
            ~~~~~~^^^^^^
TypeError: '_CatalogValues' object is not iterable
```
`pilots/logs/1.0.2__1.0.2.log`
```
  File "/driver/dump.py", line 59, in snapshot
    entry.update(database(p))
                 ~~~~~~~~^^^
  File "/driver/dump.py", line 25, in database
    raise ValueError(f"live WAL: {p}")
ValueError: live WAL: /work/home/profiles/fixture/state.db
```
`pilots/logs/1.0.2__1.0.2.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable 1.0.2 -> 1.0.2
```
`pilots/logs/fresh-0.21.6__0.21.6.log`
```
  File "/driver/dump.py", line 59, in snapshot
    entry.update(database(p))
                 ~~~~~~~~^^^
  File "/driver/dump.py", line 25, in database
    raise ValueError(f"live WAL: {p}")
ValueError: live WAL: /work/home/state.db
```
`pilots/logs/fresh-0.21.6__0.21.6.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable fresh-0.21.6 -> 0.21.6
```
`pilots/logs/fresh-1.0.2__1.0.2.log`
```
  File "/driver/dump.py", line 59, in snapshot
    entry.update(database(p))
                 ~~~~~~~~^^^
  File "/driver/dump.py", line 25, in database
    raise ValueError(f"live WAL: {p}")
ValueError: live WAL: /work/home/state.db
```
`pilots/logs/fresh-1.0.2__1.0.2.log`
```
  File "<golden>/builder/matrix3.py", line 180, in <module>
    stage(s, v, prev, Path(d))
    ~~~~~^^^^^^^^^^^^^^^^^^^^^
  File "<golden>/builder/matrix3.py", line 105, in stage
    raise RuntimeError(f"unstable {seed} -> {v}")
RuntimeError: unstable fresh-1.0.2 -> 1.0.2
```
`pilots2/logs/0.21.5__0.21.5.log`
```
  File "/driver/seed3.py", line 155, in <module>
    stores()
  File "/driver/seed3.py", line 126, in stores
    assert call(ve.record_terminal_result,command='pytest tests/test_fixture.py',cwd='/work',session_id=prefix+'chat',exit_code=0,output='1 passed')
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError
```
`pilots2/logs/0.23.3__0.23.3.log`
```
    stores()
    ~~~~~~^^
  File "/driver/seed3.py", line 126, in stores
    assert call(ve.record_terminal_result,command='pytest tests/test_fixture.py',cwd='/work',session_id=prefix+'chat',exit_code=0,output='1 passed')
           ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError
```
`pilots2/logs/1.0.2__1.0.2.log`
```
    stores()
    ~~~~~~^^
  File "/driver/seed3.py", line 126, in stores
    assert call(ve.record_terminal_result,command='pytest tests/test_fixture.py',cwd='/work',session_id=prefix+'chat',exit_code=0,output='1 passed')
           ~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError
```
## Network audit refusals

No Python socket audit refusals recorded in canonical runs. This does not cover the initial discarded pilots.
