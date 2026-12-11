# Non-SQLite release inventory
Chain order (data order): v0.22.0 -> v0.22.2 -> v0.22.1 -> v0.22.3 -> ... -> v1.0.2

## Path table

`A` = v0.22.0; `Z` = v1.0.2. In the endpoint column `p:n → q:m` means `A:p:n` and `Z:q:m`; `=` repeats the module, not the line number. `all` means present at both ends of the requested interval, not introduced in A. `x+` means x through Z. H = relative to each home; I = shared installation root; G = home of the gateway that owns the state. `?` = UNKNOWN, not permission to remove it. Directories with user content are DATA even if the updater has no transformation for them. A stamp on an artifact is not necessarily a release marker.

|Path relative to home/root|Scope|Class|Format; format field|Releases|Endpoint owner / evidence|
|---|---|---|---|---|---|
|`config.yaml`|H|DATA|comment-bearing YAML map; `_config_version` optional|all|hermes_cli/config.py:1289 → =:1160|
|`.env`|H|DATA|dotenv lines; no|all|hermes_cli/config.py:1292 → =:2238|
|`.op.env`|H|DATA|1Password bootstrap dotenv; no|?–Z|Z:hermes_cli/home_data_layout.py:44|
|`config.yaml.bak-*`, `.env.bak-*`|H|DATA|dated copies; same as original|all|hermes_cli/post_update.py:83 → =:29|
|`backups/config/*`|H|DATA|byte copies, reason-specific retention|all|hermes_cli/config_backups.py:22 → =:21|
|`auth.json`, `auth.json.corrupt`|H, root fallback|DATA|JSON provider objects, optional pools; `version: 1`|all|hermes_cli/auth.py:739 → =:720|
|`shared/nous_auth.json`|I (override possible)|DATA|JSON OAuth subset; `_schema: 1`|all|hermes_cli/auth_nous.py:345 → =:463,670|
|`.anthropic_oauth.json`|H, root fallback|DATA|JSON accessToken, refreshToken, expiresAt (ms); no|all|agent/anthropic_credentials.py:745 → =:929,1012|
|spent-rotation sidecar beside credential source|H if source local|DATA|JSON fingerprint list, version 1|all|agent/anthropic_credentials.py:174 → =:188|
|`mcp-tokens/<server>.json`|H|DATA|OAuth token JSON + absolute expiry + issuer; no schema stamp|all|tools/mcp_oauth.py:468 → tools/mcp/auth/storage.py:332|
|`mcp-tokens/<server>.client.json`, `.meta.json`, `.cimd-off`|H|DATA|DCR client registration, server metadata, refusal marker|all (individual suffix firsts ?)|tools/mcp_oauth.py:506 → tools/mcp/auth/storage.py:255|
|`mcp-tokens/<server>.client-binding.json`|H|DATA|configured client-id/authorization-server binding|v1.0.1+|— → tools/mcp/auth/storage.py:279|
|`credentials/`|?|DATA|opaque; not established as the core provider store|?–Z|`git grep -nF ' / "credentials"' v1.0.2 -- '*.py'`; user-supplied path list only|
|`vault/`|H|DATA|encryption key and ciphertext, not a regenerable cache|?–Z|Z:hermes_cli/home_data_layout.py:50; Z:hermes_cli/backup.py:183|
|`auth/google_oauth.json`, `google_{token,oauth_pending,client_secret}.json`|H|DATA|OAuth JSON, provider-specific|?–Z|Z:hermes_cli/profiles.py:166–173|
|`google_chat_user_tokens/`, `google_chat_user_oauth_pending/`, `google_chat_user_{token,client_secret,oauth_pending}.json`|H|DATA|per-user and older single-user OAuth JSON|?–Z|Z:plugins/platforms/google_chat/oauth.py:8,71–86,165|
|`slack_tokens.json`, `weixin/accounts/*.json`, `feishu_comment_pairing.json`|H|DATA|platform-specific JSON secrets / pairings|?–Z|Z:hermes_cli/profiles.py:174–185; Z:hermes_cli/left_core_migration/platform_use.py:105|
|`google_chat_{bot_id,thread_counts}.json`|H|DATA|adapter identity and thread state JSON|?–Z|Z:plugins/platforms/google_chat/adapter.py:442,557|
|`webhook_subscriptions.json`, `teams_pipeline_store.json`|H|DATA|route / Graph subscription JSON with secrets|?–Z|Z:hermes_cli/profiles.py:177–178|
|`workspace/meetings/node_token.json`, `.copilot_jwt.json`|H|DATA|provider credentials JSON|?–Z|Z:hermes_cli/profiles.py:184–186|
|`honcho.json`, `mem0.json`|H|DATA|provider settings and secrets|?–Z|Z:hermes_cli/profiles.py:175–176|
|`relay-plugins.toml`|H|DATA|Relay TOML; version 1, components list|all|hermes_cli/relay_plugin_migrate.py → =:46,147|
|`profiles/<name>/`|I|DATA|home; identity from any recognized marker, not directory existence|all|hermes_constants.py:321 → =:463|
|`profiles/.deleted/<name>`|I|DATA|delete/rename tombstone; no schema|all|`git grep -n _DELETED_PROFILES_DIR A Z -- hermes_constants.py`; Z:hermes_constants.py:373,509–526|
|`profile.yaml`|H|DATA|YAML metadata incl. description, previous_names, ui_meta; no required stamp|all|hermes_cli/profiles.py → =:877–931|
|`active_profile`|I|DATA|CLI sticky profile name; text|all|hermes_cli/profiles.py → =:307|
|`.no-bundled-skills`|H|DATA|presence = opt out|all|`git grep -n NO_BUNDLED_SKILLS_MARKER A Z -- hermes_cli/profiles.py`; Z:hermes_cli/profiles.py:102|
|`profiles_run_elsewhere/<profile>.json`|I|DATA|remote hosting declaration|?–Z|Z:hermes_cli/profiles_run_elsewhere.py:49|
|`profile-exports/`|I|DATA|portable profile archives|all|hermes_cli/profiles.py:2149 → =:2032|
|`SOUL.md`|H|DATA|persona Markdown; no|all|hermes_cli/config_migrations.py:537 → =:607|
|`system_prompt.md`, `AGENTS.md`, `CLAUDE.md`, `.cursorrules`|H|DATA|user-authored instructions; no|?–Z|Z:hermes_cli/profiles.py:270–271 (export allowlist, not proof Hermes created them)|
|`memories/MEMORY.md`, `memories/USER.md`|H|DATA|memory-entry text; no|all|agent/learning_graph.py:168 → =:162–168|
|`MEMORY.md`, `USER.md`, `todo.json`, `knowledge/`, `preferences/`|H|DATA|portable profile content; do not conflate with memories/|?–Z|Z:hermes_cli/profiles.py:270–278|
|`scripts/`|H|DATA|user/cron programs; do not execute|all|cron/scheduler_script.py:327 → cron/job_args.py:461|
|`cron/jobs.json`|H|DATA|JSON `{jobs:[…],updated_at:…}`; no schema|all|cron/jobs.py:89 → =:99,1386,1565|
|`cron/output/<job-id>/…`|H|DATA|per-run output history|all|`git grep -n 'OUTPUT_DIR\|_job_output_dir' A Z -- cron/jobs.py`; Z:cron/jobs.py:203,432|
|`cron/timezone_migration_catchups.jsonl` and recovery telemetry|H|DATA|append-only historical records; no|all|cron/jobs.py:1152 → =:1071,1172|
|`cron/ticker_heartbeat`, `ticker_last_success`, ticker error/claim/lock records|H|RUNTIME|timestamp, optional pid, error/lock files|all|`git grep -n ticker_heartbeat A Z -- cron/jobs.py`; Z:cron/jobs.py:1272–1360|
|`sessions/sessions.json`|H|DATA|JSON routing-key → SessionEntry plus `_README`; DB import/mirror, not disposable when DB lacks entries|all|gateway/session_persistence.py → =:754,821,1147|
|`sessions/*.jsonl`|H|DATA|message/transcript JSONL; no file stamp|all|gateway/session_transcript.py:221 → =:228|
|`sessions/` other files|H|DATA|session artifacts, mixed; do not rewrite as transcripts by extension alone|all|agent/agent_init.py:1190 → =:1046|
|`session-exports/`|H|DATA|exported history|?–Z|Z:hermes_cli/sessions_cmd.py:124|
|`gateway_state.json`|G|DATA|mixed JSON: **desired_state is durable operator intent**; process status and running-code identity are runtime, not a format stamp|all|gateway/status.py → =:41,779,1180; v0.23.6:hermes_cli/container_boot.py:328|
|`channel_directory.json`|H|DERIVED|channel discovery index JSON|all|gateway/channel_directory.py:41 → =:41,403|
|`channel_aliases.json`|H|DATA|configured aliases JSON, distinct from discovery index|all|gateway/channel_directory.py:45 → =:45|
|`gateway/dead_targets.json`|H|DATA|dead-delivery destinations JSON|all|gateway/dead_targets.py:54 → =:54|
|`gateway.pid`, `gateway-starts.log`, `locks/`, sockets, temp files|H/G|RUNTIME|process identity, locks, diagnostics|all|Z:gateway/status.py:211; Z:hermes_cli/profiles.py:53–65; `git grep -n gateway.pid A -- gateway/status.py`|
|`pairing/*.json`, `platforms/pairing/*.json`|H|DATA|per-platform `-approved` and `-pending`, `_rate_limits`, `_declined`; no global version|all|gateway/pairing.py:292 → =:293,339–377|
|`whatsapp/session/`, `platforms/whatsapp/session/`|H|DATA|bridge credentials/session state|all|`git grep -n platforms/whatsapp/session A Z -- gateway plugins`; Z:gateway/whatsapp_identity.py:47|
|`matrix/store/`, `platforms/matrix/store/`|H|DATA|SDK crypto/state tree; preserve non-DB files|all|`git grep -n platforms/matrix/store A Z -- plugins`; Z:plugins/platforms/matrix/adapter.py:642|
|`pending_messages/`|H|DATA|in-flight messages surviving shutdown|all|gateway/shutdown_flush.py:46 → =:48,533|
|`pending/`|H|DATA|pending write-approval requests|all|tools/write_approval.py:66 → approval/write_approval.py:69|
|`bot_relay/roster.json`, `bot_relay/{outbox,claimed,replies}/*.json`|I|DATA|desktop relay roster, queued delivery and reply envelopes|all|`git grep -n ROSTER_FILE A Z -- bots/relay.py`; Z:bots/relay.py:35,86,293,376,429|
|`a2a_conversations/`|H|DATA|A2A adapter conversations|?–Z|Z:plugins/platforms/a2a/protocol.py:458|
|`skills/**/SKILL.md`, resources|H|DATA|Markdown + frontmatter and arbitrary files; no uniform version|all|tools/skills_sync.py → =:322,366|
|`skills/.bundled_manifest`|H|DATA|name/hash lines; older plain names, version implicit|all|tools/skills_sync.py → =:117–129|
|`skills/.hub/lock.json`|H|DATA|JSON `{version:1,installed:{…}}`|all|tools/skills_sync_optional.py:193 → =:193,201,231|
|`skills/.usage.json`|H|DATA|skill name → usage/provenance record; no schema stamp|all|tools/skill_usage.py:52,356 → =:52,360|
|`skills/.archive/`, `.curator_state`, `.curator_suppressed`, `.curator_ledger.jsonl` (under skills)|H|DATA|archived skills, curator bookkeeping and history|all (individual firsts ?)|agent/curator_backup.py → =:2–6,38–42|
|`skills/.curator_backups/<stamp>/`|H|DATA|snapshot tree + manifest.json and cron-jobs.json|all|agent/curator_backup.py → =:2–6,142|
|`skill-bundles/`|H|DATA|user bundle definitions, overrideable directory|?–Z|Z:agent/skill_bundles.py:32|
|`checkpoints/store/`|H|DATA|Git objects + refs/hermes/<hash>, indexes/<hash>, projects/<hash>.json; layout called v2, not release stamp|all|tools/checkpoint_manager.py:461 → agent/checkpoints/manager.py:14–25|
|`checkpoints/legacy-<timestamp>/`, `.last_prune`|H|DATA|archived pre-v2 repos, retention marker|all|tools/checkpoint_manager.py:461 → agent/checkpoints/manager.py:24,535|
|`kanban/current`, `kanban/boards/<slug>/board.json`|I (or kanban home override)|DATA|text board pointer, metadata JSON incl. archive tombstone; slug = identity|all|hermes_cli/kanban_boards.py → =:1,106; Z:hermes_cli/kanban_db.py:403,486|
|`kanban/boards/*/{workspaces,attachments}/`|I|DATA|board work and attached files; excluded from quick snapshot|all|`git grep -n workspaces A Z -- hermes_cli/backup.py`; Z:hermes_cli/backup.py:1014|
|`plugins/<name>/`|H|INSTALL|installed plugin code; preserve manual trees, never fetch for data step|all|hermes_cli/plugins_provenance.py → =:3–16|
|`plugins/.install-metadata.json`|H|DATA|JSON name → install row; row existence matters; no wrapper version|all|hermes_cli/plugins_provenance.py:48 → =:44–55|
|`plugin-data/<plugin>/`|H|DATA|plugin-owned arbitrary state, not same as code|all|hermes_cli/plugins.py:1503 → =:723|
|`plugin-update-checks/`|H|DERIVED|per-plugin update cadence|all|hermes_cli/plugins_cadence.py:20 → =:20|
|`cache/left-core-notices.jsonl`|H|DATA|pending user notices; **exception** to cache classification|?–Z|Z:hermes_cli/left_core_migration/notices.py:26|
|`import-sync.json`|H|DATA|agent-importer provenance/manifest|?–Z|Z:hermes_cli/profiles.py:1317–1338|
|`backend_migration.json`, `backend_migration/`|G|DATA|version 1 apply-state JSON + sensitive config/env backups|v0.23.4+|— → hermes_cli/backend_migration_marker.py:3,20; Z:hermes_cli/gateway_migrate_backends_apply.py:229|
|`processes.json`|H|RUNTIME|background process registry JSON, not user process definitions|all|tools/process_registry.py:44 → terminal_backends/process_registry.py:55; Z:hermes_cli/backup.py:166|
|`install_id`|I|DATA|32 lowercase hex chars; no|all|hermes_cli/install_identity.py:16 → =:16,55–85|
|`log_hash_salt`|H|DATA|stable pseudonymization salt, not regenerate-on-upgrade|v0.23.2+|— → gateway/platforms/helpers.py:502|
|`.hermes_history`|H|DATA|CLI line history; no|all|hermes_cli/cli_init_mixin.py:318 → =:441|
|`assets/`, `attachments/`, `composer-pastes/`|H or desktop root by producer|DATA|conversation assets, original attachments and paste bodies; not solely thumbnails|all (assets owner ?)|apps/desktop/electron/hardening.ts:462 → =:644; agent/context_references.py:479 → =:602|
|`downloads/`, `images/`|H/desktop|DATA|downloaded and generated artifacts|all|apps/desktop/electron/main.ts:7140 → =:6611; hermes_cli/cli_terminal_mixin.py:580 → =:590|
|`hooks/`|H|DATA|operator event hooks|all|gateway/hooks.py:25 → =:24|
|`pets/<slug>/pet.json` and sprites|H|DATA|metadata `{id,displayName,…,spritesheetPath}`, image assets|all|agent/pet/store.py:65 → =:65–83,151–159|
|`desktop/`|H depending on writer|DATA|mixed desktop artifacts; turn markers are runtime|all|tui_gateway/turn_marker.py:32 → =:33|
|`desktop.json`|H|DATA|appearance overlay for export/import|?–Z|Z:hermes_cli/profiles.py:273|
|`desktop-plugins/`|H / desktop root|INSTALL|desktop plugin trees incl. user-authored code; don't replace|all|hermes_cli/plugin_dev.py:348 → apps/desktop/electron/desktop-plugins-root.ts|
|`desktop-build-stamp.json`|I|INSTALL|desktop build receipt; not a data marker|all|hermes_cli/gui_uninstall.py:44 → hermes_cli/bundle_migration/launchers.py:445|
|`gateway-connections.json`|I|DATA|connection registry version 2 + revision/importedFrom; credentials included|v0.23.1+|— → hermes_cli/gateway_connections.py:4–23,186|
|`gateway-connection-tokens.json`|I|DATA|version 1, revision, tokens by connection, unbound by URL|v0.23.1+|— → hermes_cli/gateway_connections.py:17–23,358|
|`ui-preferences.json`|I|DATA|version 1, generation, revision, string values|v0.22.6+|— → hermes_cli/ui_preferences.py:3–24,337|
|`webapp/{sign-in-registration,native-sign-in-tokens}.json`|G|DATA|registration and native sign-in grants|?–Z|Z:hermes_cli/webapp_access.py:33; Z:hermes_cli/webapp_sign_in.py:56|
|`browser-profile/`, `browser-profiles/`, `browser_profiles/`, `browser_auth/`, `chrome-debug/`|H|DATA|browser profiles, cookies and login state (not ordinary cache)|?–Z|Z:hermes_cli/profiles.py:179–187|
|`bot-desktop/`|H|DATA|browser user data; launcher.pid, lease.*, sockets and Chromium Singletons instead RUNTIME|?–Z|Z:hermes_cli/profiles.py:57–65|
|`backups/`, `state-snapshots/<id>/manifest.json` + copies|H|DATA|archives and recovery snapshots; keep originals intact|all|hermes_cli/backup.py → =:71,997–1019,1328–1339|
|`proxy/`|H|DATA|iron-proxy key/config material|all|agent/proxy_sources/iron_proxy.py → =:135; Z:hermes_cli/profiles.py:187|
|`proxy_token`|G|RUNTIME|running proxy caller token; never restore to a new host|?–Z|Z:hermes_cli/home_data_layout.py:40–43|
|`context_length_cache.yaml`|H|DERIVED|model metadata YAML|all|agent/model_metadata.py:1101 → =:1072|
|`models_dev_cache.json`|H|DERIVED|models.dev metadata JSON|all|agent/models_dev.py:217 → =:242|
|`provider_models_cache.json`, `ollama_cloud_models_cache.json`|H|DERIVED|catalog JSON|all (Ollama first ?)|hermes_cli/models.py:1950 → =:1843; Z:hermes_cli/models_local.py:632|
|`cache/{audio,images,videos,documents,screenshots,web,exec,delegation}/` and legacy `audio_cache/`, `image_cache/`, `video_cache/`, `document_cache/`, `browser_screenshots/`, `web_cache/`, `exec_spill/`, `delegation_cache/`|H|DERIVED|media files / tool spill caches; old path can remain active|all (individual firsts ?)|`git grep -n 'get_hermes_dir(' A Z -- gateway tools agent`; Z:hermes_constants.py:712–723|
|`{bws_cache,bws_cache.enc,op_cache,photon-sidecar}.json`|H|DERIVED|secret caches / sidecar token; older copies under cache/ or runtime/|v0.22.6+ at new locations|— → hermes_cli/home_data_layout.py:32–39|
|`bootstrap-cache/`|I|DERIVED|desktop bootstrap artifacts|all|apps/desktop/electron/bootstrap-runner.ts:208 → =:208|
|`logs/`, `telemetry/`, `moa-traces/`|H/G|DATA|historical diagnostics, metrics and traces, not a format-conversion target|all (MoA first ?)|agent/curator.py → =:478; hermes_cli/observability/relay_shared_metrics.py:1389 → =:1437; Z:agent/moa_trace.py:38|
|`sandboxes/`, `modal_snapshots.json`, `vercel_sandbox_snapshots.json`|H|DATA|sandbox work and external snapshot references|all (individual firsts ?)|tools/environments/base.py:191 → terminal_backends/environment.py:146; Z:terminal_backends/modal.py:32; Z:terminal_backends/vercel_sandbox.py:126|
|`hermes-agent/`, `bin/`, `installs/`, `tools/`, `node/`, `node_modules/`, `.hermes-runtime/`, `.worktrees/`|I|INSTALL|checkout, launchers, packages and environments|all (individual firsts ?)|Z:hermes_cli/profiles.py:68–90; Z:hermes_cli/home_data_layout.py:9–10; `git show v0.22.0:hermes_cli/profiles.py`|
|`runtimes/`, `models/`|I|INSTALL|managed runtime binaries / downloadable weights|all|hermes_cli/local_runtime/binaries.py:44 → =:44; Z:hermes_cli/profiles.py:68–75|
|`lsp/`|H|INSTALL|language-server installations|all|agent/lsp/servers.py:320 → =:364|
|`runtime/provider-plugins/`|I|DERIVED|per-process code snapshots|?–Z|Z:hermes_cli/home_data_layout.py:16–25|
|`hermes_pm_*`|?|DATA|plugin-private opaque; no verified schema|?–Z|user-supplied names; `git grep -n 'hermes_pm_.*json' v1.0.2 -- '*.py'` is not a writer specification|

### Additional path families and endpoint crosswalk

|Path|Scope|Class|Format; version|Releases|A → Z evidence|
|---|---|---|---|---|---|
|`gateway.json`|H|DATA|legacy JSON config; no stamp required|all|gateway/config_loader.py:22 → =:27–39; fallback below config.yaml, neither renamed nor deleted on read|
|`gateway_voice_mode.json`|G|DATA|voice mode JSON|all|gateway/run.py:3860 → =:3343|
|`sticker_cache.json`|H|DERIVED|sticker metadata JSON|all|gateway/sticker_cache.py:17 → =:17|
|`state/gateway.lifecycle.json`|G|DATA|previous gateway exit ledger JSON|?–Z|Z:gateway/lifecycle_ledger.py:42|
|`spawn-ledger.json`|H|RUNTIME|process registry, not a session-history import|all|gateway/host_rendezvous.py:23 → =:23–29|
|`.restart_notify.json`|G|RUNTIME|one-shot notification details|all|gateway/run_notifications.py:675 → gateway/run_notifications_restart.py:71|
|`.skills_prompt_snapshot.json`|H|DERIVED|JSON; **version 4 through v0.22.5, 5 from v0.22.6**; rebuild if version or manifest mismatches|all|agent/prompt_builder.py:1201 → =:1093,1131–1136,1459|
|`skills/.locks/`|H|RUNTIME|skill/curator process locks|all|`git grep -n curator-run A Z -- agent/curator.py`; Z:agent/curator.py:1189|
|`logs/curator/<run>/{run.json,REPORT.md,cron_rewrites.json}`|H|DATA|structured run + Markdown + optional rewrite record|?–Z|Z:agent/curator.py:478,709–713,754–757|
|`cache/left-core-<plugin>.failed`|H|DERIVED|failed-install retry state, not evidence plugin installed|?–Z|Z:hermes_cli/memory_provider_migration.py:54–65|
|`plugins/<name>/.hermes-catalog.json`|H|DATA|in-tree catalog receipt; only conditionally trusted legacy input|all|hermes_cli/plugins_cmd_catalog.py:120 → =:68–83,131–150|
|`vault/vault.json.enc`, `vault/vault.key`|H|DATA|encrypted payload `{version:1,items:…}` plus key|all|agent/vault_store.py:200–201 → =:250–259,580|
|`vault/vault.keyref`|H|DATA|nonsecret pointer to OS keychain; not the key|v0.22.6+|— → agent/vault_store.py:259,314; v0.22.6:same:340–369,423|
|`skins/`|H|DATA|appearance definitions|all|apps/desktop/electron/local-skin.ts:163 → =:178|
|`slack-manifest.json`|H|DATA|Slack app manifest JSON|all|hermes_cli/slack_cli.py:131 → =:131; Z:plugins/platforms/slack/adapter.py:6945|
|`buzz/channel-cursors.json`|H|DATA|identity + relay + channel map; no version|all|A:plugins/platforms/buzz/adapter.py:100 → Z:plugins/platforms/buzz/buzz_cursors.py:10–19,21–64; code extracted in v0.22.3, not a file move|
|`hosted-room-attachments/`|H (beside effective DB)|DATA|binary attachment bodies|v0.22.1+|Z:gateway/hosted_room_attachments.py:52|
|`kanban/{workspaces,attachments,logs}/`, `kanban/boards/<slug>/logs/`|I|DATA|default board uses legacy unsuffixed directories; other boards use slug; path override possible|all|`git grep -n 'def workspaces_root\|def worker_logs_dir' A Z -- hermes_cli/kanban_db.py`; Z:hermes_cli/kanban_db.py:540–589|
|`logs/update_receipts/update_*.json`, `latest.json`|I + H mirror|DATA|historical update receipts; reads pre-kind legacy; do not mistake installed-revision info for settled-data floor|all|`git grep -n 'def _receipt_dir' A Z -- hermes_cli/update_receipt.py`; Z:hermes_cli/update_receipt.py:234–263,360|
|`telemetry/shared_metrics/pending_updates/*.json`|H|DATA|queued update telemetry; do not transmit|?–Z|Z:hermes_cli/update_receipt.py:1001–1009|
|`.auto_prune_prompt.json` / `.auto_prune_estimate.json`|H|DATA / DERIVED respectively|snooze choice vs calculated storage estimate|v0.22.3+|Z:hermes_cli/prune_advisor.py:35–39,131,201|
|`.codex_gpt55_autoraise_notice`|H|DATA|one-time notice marker|?–Z|Z:agent/agent_init_compression_notice.py:38|
|`.container-mode`, `.install_method`, `.managed`|I/H depending on deployment|INSTALL|installation/management markers, not release floors|all|hermes_cli/_startup_fast.py:150,183 → =:168,227; hermes_constants.py:798 → =:1130|
|`<install-state>/bootstrap/<profile>.json`|I, per profile|INSTALL|per-revision boot completion/owed-step record; not proof home data migrated|all|`git grep -n 'def record_path' A Z -- hermes_cli/boot_bootstrap.py`; Z:hermes_cli/boot_bootstrap.py:128–133,271–306|

**Endpoint refinements** for grouped path rows above. `A → Z` below means both endpoints verified; where a provider moved out of core, a later export/guard recognizing the filename is **not** evidence the core still writes it.

|Family|Evidence at endpoints / first release in range|
|---|---|
|`.op.env`; Google Chat grant/pending trees; bot/thread JSON|A:hermes_cli/env_loader.py:513 → Z:same:1020; A:plugins/platforms/google_chat/oauth.py:67–86 → Z:same:67–86; A:plugins/platforms/google_chat/adapter.py:418,533 → Z:same:442,557|
|Slack tokens; Feishu pairing; Teams pipeline|A:plugins/platforms/slack/adapter.py:6525 → Z:same:6651; A:plugins/platforms/feishu/feishu_comment_rules.py:20 → Z:hermes_cli/backup.py:1018 (snapshot); A:plugins/teams_pipeline/store.py:19 → Z:hermes_cli/profiles.py:178 (protected)|
|Google Meet node token; Copilot exchange|A:plugins/google_meet/node/server.py:72 through v0.23.5:same:72; Z:hermes_cli/profiles.py:184 (export guard). A:hermes_cli/copilot_auth.py:230 → Z:hermes_cli/profiles.py:186 (guard).|
|Honcho and Mem0 settings|A:hermes_cli/profiles.py:2383,163 → Z:same:175–176; verify external provider rather than rewriting the JSON from an export allowlist.|
|MCP sentinel, curator ledger/state/suppressed|A:tools/mcp_oauth.py:414 → Z:tools/mcp/auth/storage.py:256; A:tools/skill_ledger.py:85 → Z:same:85; A:tools/skill_usage.py:199 → Z:same:203; A:agent/curator.py:41 → Z:same:52|
|Session exports; A2A; bundle definitions|A:hermes_cli/sessions_cmd.py:76 → Z:same:124; A:plugins/platforms/a2a/protocol.py:435 → Z:same:458; A:agent/skill_bundles.py:30 → Z:same:32–38 (`*.yaml`, `*.yml`)|
|Import sync; desktop overlay|A:hermes_cli/agent_import_sync.py:23 → Z:hermes_cli/left_core_migration/feature_use.py:96; A:hermes_cli/web_routers/profiles.py:1093 → Z:same:1277|
|Model metadata; external sandbox snapshot references; MoA traces|A:hermes_cli/models_local.py:630 → Z:same:632; A:tools/environments/modal.py:26 → Z:terminal_backends/modal.py:32; A:tools/environments/vercel_sandbox.py:124 → Z:terminal_backends/vercel_sandbox.py:126; A:agent/moa_trace.py:38 → Z:same:38|
|Desktop screen and debugging browser|A:hermes_cli/web_routers/display.py:103 → Z:same:130; A:hermes_cli/browser_connect.py:795 → Z:same:872|
|Webapp sign-in; remote-profile declarations|v0.22.6:hermes_cli/webapp_access.py:32 → Z:same:33; v0.22.6:hermes_cli/webapp_sign_in.py:49 → Z:same:56; v0.23.4:apps/desktop/electron/profile-runs-elsewhere.ts:13 → Z:same:13|

## config.yaml: release stamps

|Release|Default stamp|Source (`hermes_cli/config_defaults.py` in indicated tag)|
|---|---:|---:|
|v0.22.0|50|2721|
|v0.22.2|50|2721|
|v0.22.1|51|2721|
|v0.22.3|51|2732|
|v0.22.4|51|2732|
|v0.22.5|51|2731|
|v0.22.6|52|2711|
|v0.22.7|52|2711|
|v0.23.0|52|2709|
|v0.23.1|53|2700|
|v0.23.2|53|2666|
|v0.23.3|54|2666|
|v0.23.4|54|2665|
|v0.23.5|54|2665|
|v0.23.6|56|2663|
|v1.0.0|57|2663|
|v1.0.1|57|2660|
|v1.0.2|57|2660|

### Numbered ladder (includes inline entries, not just functions with version suffixes)

First = first **in this range**. Locator is `first:hermes_cli/config_migrations.py:line` unless noted. Baseline steps are relevant to unsettled inputs, **not** 50 fresh steps to run on a stamped v0.22.0 home. Absent numbers only supplied defaults: Z:hermes_cli/config_migrations.py:721–729.

|Target|First|Line|Input predicate → effect|
|---:|---|---:|---|
|12|A|113|Nonempty custom_providers list: convert usable URL entries to keyed providers; see collision handling in function.|
|13|A|171|Clear obsolete nonempty LLM_MODEL / OPENAI_MODEL in .env; not for unstamped files.|
|14|A|193|Legacy flat stt.model → provider-specific model; local Whisper-name special case.|
|16|A|227|Copy display.tool_progress_overrides values into missing display.platforms.<p>.tool_progress; not a blanket delete of the source map.|
|17|A|250|Pop compression.summary_{model,provider,base_url}; move nonempty/non-auto into unset auxiliary.compression fields.|
|21|A|310|Grandfather installed user plugins in plugins.enabled, honoring disabled list.|
|23|A|332|Seed curator settings and ensure logs/curator/.|
|25|A|713|model_catalog.ttl_hours exactly 24 → 1.|
|29|A|378|memory/skills write_mode tri-state → write_approval boolean.|
|31|A|719|agent.verify_on_stop missing/auto → false.|
|32|A|729|Old literal boolean true for verify_on_stop → false, only on that migration.|
|33|A|404|Drop max_async_children, folding raised limit into max_concurrent_children.|
|34|A|434|Reset display.personality; clear agent.system_prompt only when rendered personality text matches.|
|35|A|744|display.background_process_notifications all → concise.|
|36|A|756|delegation.max_iterations 50 → 250.|
|37|A|765|delegation.max_concurrent_children 3 → 10.|
|38|A|487|Remove retired Nemo Relay observability plugin selection.|
|39|A|513|Remove retired bfl toolset from saved selections.|
|40|A|776|Drop model_catalog.ttl_hours: 1 only without ttl_minutes; new default 20 minutes.|
|41|A|537|Remove legacy Messaging other agents section from roster SOUL.md files. Not an unstamped-home migration.|
|42|A|784|Drop non-null cron.model_drift_guard.|
|43|A|794|Remove gateway.multiplex_profile_allowlist when present.|
|44|A|804|Two inline entries: curator stale_after_days 30→14, archive_after_days 90→30. Named `_migrate_to_44` partial first at v0.23.2:hermes_cli/config_migrations.py:728.|
|45|A|561|Add connections to eligible old saved platform_toolsets lists; do not enable every toolset for every platform.|
|46|A|608|Truthy legacy MCP `disabled` → drop disabled, force enabled:false; falsy legacy disabled left alone (Z:682–705).|
|47|A|821|Drop compression.threshold_tokens only when old literal 256000.|
|48|A|634|Drop exact legacy sandbox image pins, including docker:// prefix for Singularity. Z varies by `LEGACY_SANDBOX_IMAGES`; see Z:706–720.|
|49|A|665|Drop terminal.vercel_runtime and independently remove .env mirror if each equals seeded node24.|
|50|A|689|Drop security.tirith_enabled, tirith_path, tirith_timeout, tirith_fail_open if present; no wildcard deletion.|
|51|v0.22.1|841|Drop cron.bot_chat_delivery_timeout_seconds when present. Absent at both stamp-50 tags; retained at v0.22.3.|
|52|v0.22.6|149 (`hermes_cli/config_migrations_browser.py`)|Drop browser.backend/extension_control, promote effective AGENT_BROWSER settings without changing .env, capture core-era Camofox use, emit guarded notices.|
|53|v0.23.1|878|agent.clarify_timeout exactly 3600 → 90.|
|54|v0.23.3|789|Remove prompt_caching.cache_ttl: 5m **only** on the installer template line with its exact trailing comment within the section; bare 5m is a potential user pin.|
|55|v0.23.6|816|Record pre-split use of Labs platform rows that have `left_at=55`; not equivalent to installing all those plugins.|
|56|v0.23.6|836|Replace retired Codex gpt-5.5 advisor by gpt-6.1-sol in MoA reference slots, including legacy flat preset; not arbitrary gpt-5.5 strings.|
|57|v1.0.0|1050|Remove delegation.max_iterations only when 250; implicit unlimited.|

### Dispatch, lazy canon and byte-level side effects

- **Not on every config load.** Active-home versioned maintenance at boot: A:hermes_cli/main.py:3547, A:gateway/run.py:5992, A:hermes_cli/boot_bootstrap.py:218–245, A:hermes_cli/post_update.py:83–90; Z:hermes_cli/main.py:3195, Z:gateway/run.py:4829, Z:hermes_cli/boot_bootstrap.py:271–370, Z:hermes_cli/post_update.py:65–137. Boot bounds successful work per revision; Z has separate retry for owed migrations. Ordinary load can still do backup I/O.
- **Fleet:** both endpoints' update tail covers active home and quiet noninteractive sibling homes with actual config.yaml, including default root when updating from named home. A:hermes_cli/update_cmd_config.py:31–65,196,231; Z:same:31–78,216,252. Profile creation/copy also upgrades outdated config (A:hermes_cli/profiles.py:598; Z:hermes_cli/profiles_config.py:26–43). Explicit config migrate, doctor fix, console migration and Docker boot: `git grep -n 'migrate_config(' A Z -- hermes_cli scripts/docker_config_migrate.py`.
- **Support floor is 12.** Explicit older → no ladder/stamp, not equivalent to absent stamp. Unversioned file in an explicit pass gets only `LEGACY_KEY_STEPS` then stamp. A set `{12,14,16,17,29,33,38,39,42,43,46,50}`; Z additionally `{51,52,56}`. Boot wrapper skips below-floor or unstamped except Z's pending browser settings case. Missing file is a different case. A:hermes_cli/config_migrations.py:841–870; A:hermes_cli/config.py:1289–1356; Z:hermes_cli/config_version_stamp.py:26–66,88–123; Z:hermes_cli/post_update.py:85–105.
- **Stamp-independent** `{46,50}` absent in both stamp-50 tags, first in v0.22.1:hermes_cli/config_migrations.py:871 and retained in v0.22.3:hermes_cli/config_migrations.py:871. Steps 44,45,47 deliberately not replayed. A caller that skips the entire pass for current stamp still misses them. v1.0.1:hermes_cli/config_migrations.py:1116 probes a private config-only transform at *equal* stamp; newer stamp not due. Z:hermes_cli/config_migrations.py:1094–1155.
- **Post-pass MCP check:** preserve suspect stdio stanzas but set enabled:false if validator reports issues. A:hermes_cli/config.py:1365–1396; Z:hermes_cli/config_migrations.py:899–935. Direct migration on a sub-floor config can disable these without stamping it. Z refuses a newer file and an unreadable document; malformed YAML is checked before dotenv sanitizer (Z:hermes_cli/config.py:1160–1215).
- **On load / later save:** root max_turns → agent.max_turns unless nested value exists; provider/base_url/context_length → model.* as fallback; api_base → base_url; model.default/model/name aliases collapse to default; nested model/provider object flattened; non-string provider coerced. Distinguish returned effective document from stored raw file. A:hermes_cli/config.py:1722,2067,2451; Z:hermes_cli/config_model_section.py:12–102; Z:hermes_cli/config.py:1538–1555,1800–1807,2138–2176. A targeted patch need not round-trip the effective document.
- **First stamp outside ladder**: if new write supplies a stamp previously absent, adopt effective browser env and record split-era feature use before the opportunity disappears. Missing config has separate creation gate; not a general instruction to seed config.yaml in all directories. Z:hermes_cli/config_version_stamp.py:88–123; Z:hermes_cli/config_migrations_browser.py:131–155.
- **Failure boundary changed:** A logs step exceptions, continues and can stamp latest despite failure (`run_migrations`, A:hermes_cli/config_migrations.py:852; A:hermes_cli/config.py:1350–1357). Z takes private per-step copies; on failure stops, queues effects separately, stamps explicit file at max(previous stamp, failed step minus one), or leaves unstamped; reports remaining work for boot. v1.0.1:hermes_cli/config_migrations.py:84–111,1132–1191; Z:hermes_cli/config.py:1189–1217. Do not equate the numeric stamp with proof a particular key was cleaned.
- **Serialization:** both local writers do a ruamel.yaml round trip (keep unaffected comments, quotes and mapping order; not a byte-for-byte promise) into a same-directory temporary file, replace original. A:hermes_yaml.py:91; A:utils.py:445–543; A:hermes_cli/config.py:2451–2490; Z:hermes_yaml.py:11–15,152; Z:hermes_cli/config.py:1784–1800,2138–2176. Intentional deletion removes associated nodes. For #54, inspect raw lines *before* dumping.
- **Backups have multiple triggers:** successful parse snapshots last-known-good; corrupt read preserves broken bytes; backup creation sweeps old `config.yaml.bak.[0-9]*`, `config.yaml.corrupt.*.bak`, `config.yaml.bak-pre-migrate-*` into backups/config/, skipping symlinks. Z saves a shrink backup on protected-data loss. Boot step copies config.yaml and .env beside originals with UTC `.bak-<stamp>[.<n>]`, restores on exception/failed post-check; Z retains partial successful steps. A:hermes_cli/config.py:459,2355; A:hermes_cli/config_backups.py:92; Z:hermes_cli/config_backups.py:21–29,46–61,113,153; Z:hermes_cli/config.py:2037–2040,2173; Z:hermes_cli/post_update.py:29–57,103–142.
- **Defaults:** missing options listed in config_added are *not* newly written keys. Both endpoints deep-merge at read; strip non-authored default values on save, preserve explicit paths. A:hermes_cli/config.py:1258,1348–1357; Z:hermes_cli/config.py:1125–1133,1236–1241,1509–1526. No recursive copy of target defaults into users' YAML.
- **Update tail safety net** can *restore* lost cron jobs, prompts overwritten by job names, or protected model.provider/model.default/moa from each home's own pre-update snapshot. Do not synthesize missing snapshot data, nor revert a deliberate MoA fix based solely on a before/after diff. A:hermes_cli/update_cmd_config.py:71ff; Z:same:84ff (actual guards in backup helpers).

## Dotenv and credentials: trigger ledger

|Trigger|Disk behavior and edge conditions|Evidence|
|---|---|---|
|Explicit migration, both endpoints|Parse config first, then best-effort sanitize .env even when no numbered env step is due. Trim whitespace of assignment lines, preserve blank/comment bodies, add newline; modern sanitizer does not split a known variable name embedded in another value. Write only on changed logical lines; UTF-8-sig read, permission-sensitive atomic write, not blanket replacement.|A:hermes_cli/config.py:1292–1304; Z:hermes_cli/config.py:1167–1177,2225–2254,2305–2318|
|Ladder #13|When dead var has nonempty effective value, `save_env_value(name, "")`: blank assignment, **not remove**. Unversioned files excluded to protect generic OPENAI_MODEL. From A; Z defers actual write.|A:hermes_cli/config_migrations.py:171; Z:same:249–266|
|Ladder #49|`remove_env_value("TERMINAL_VERCEL_RUNTIME")` only when prefer-dotenv value stripped equals `node24`, independent of YAML match. From A; deferred in Z.|A:hermes_cli/config_migrations.py:665–685; Z:same:731–754|
|Relay exporter update tail, root plus live named homes, all tags|Skip absent .env/no configured legacy vars/already nonempty selector/no enabled ATIF or ATOF. Validate payload first; failure leaves .env untouched. Write TOML with OTLP off, comment out recognized old assignment lines (`# migrated to relay-plugins.toml: …`), append absolute-path HERMES_NEMO_RELAY_PLUGINS_TOML only if there is **no assignment line**, preserve mode. Existing empty selector line therefore differs from missing selector.|A:hermes_cli/update_cmd_maint.py:977; Z:same:1195–1205; Z:hermes_cli/relay_plugin_migrate.py:46–75,137–208; Z:hermes_cli/relay_plugin_cutover.py:9|
|#52 or first qualifying stamp, from v0.22.6|AGENT_BROWSER_EXECUTABLE_PATH/PROFILE/ARGS/HEADED/ENGINE → browser.executable_path/user_data_dir/chromium_args/headed/engine. Profile dotenv first; process env fallback only for launch home. Skip PM executable, reject unknown engine, split args on commas/newlines, pin relative profile path to launch cwd with notice, respect explicitly winning config value. `.env` **untouched**.|v0.22.6:hermes_cli/config_migrations_browser.py:149; Z:same:12–74,100–155|
|Migration prompting only|Required vars offered if interactive and missing; optional vars gated on version and prompt; no unattended seeding of OPTIONAL_ENV_VARS. Profile creation header is not a secret migration.|A:hermes_cli/config.py:1329–1348; Z:same:1220–1245; Z:hermes_cli/profiles.py:107|
|Auth file load / next auth save, all tags|`providers` or `credential_pool` dict → ensure `providers` key, rewrite stale Nous portal host if matched; otherwise legacy `systems` dict → `{version:1,providers:{nous: systems.nous_portal},active_provider:"nous"}` when present, empty providers/null active otherwise. Old unrelated systems not copied. Conversion returned, not written in read itself. Save adds UTC updated_at, mode 0600, atomic replace. No version bump across range (`git grep -n AUTH_STORE_VERSION <tag> -- hermes_cli/auth_constants.py`).|A:hermes_cli/auth.py:736–803; A:hermes_cli/auth_nous.py:96; Z:hermes_cli/auth.py:717–788; Z:hermes_cli/auth_nous.py:167–176|
|Bad auth file|Preserve parse failure as auth.json.corrupt and return empty; Z treats OSError as failed read and raises rather than wiping good credentials. Never interpret empty fallback as migration authority.|Z:hermes_cli/auth.py:720–769|
|Load pool / auth add|Singleton/env/provider sources may seed or refresh entries on pool load. Configured provider auth-add can move legacy custom:<name> list to runtime key: existing list first, dedup nonempty IDs, keep id-less, delete old key, invalidate catalog cache. Do not globally slug every custom pool on update.|A:agent/credential_pool.py:3064; Z:same:2730–2810; A:hermes_cli/auth_commands.py:94,391; Z:same:144–170,494|
|Shared Nous refresh|Mirror subset in root/shared/nous_auth.json, not one shared auth.json for all providers. `_schema:1` unchanged. From v0.22.6, optional `renewal` can hold another identity's latest refresh; compare timestamps, never overwrite a newer grant with a stale one. Rotation writes back to actual source; offline upgrader cannot manufacture tokens.|A:hermes_cli/auth_nous.py:345,464; v0.22.6:same:414; Z:same:558–595,653–674; Z:hermes_cli/auth.py:808–824|
|Update tail on live named profiles missing `.env`, all releases|Create *only* the placeholder comment header, chmod 0600. Existing file, including empty, untouched; do not copy the default home's secrets.|A:hermes_cli/profiles.py:1563; A:hermes_cli/update_cmd_maint.py:870; Z:hermes_cli/profiles.py:1489–1505; Z:hermes_cli/update_cmd_maint.py:1096|
|Explicit backend migration, not ordinary release update|Stage .env and write sign-in keys with private permissions; independently, service Environment lines from a replaced unit go to a private service drop-in, **not** to the home's dotenv. Restore uses recorded preimages.|Z:hermes_cli/gateway_migrate_backends_host.py:640–657; Z:hermes_cli/gateway_migrate_backends_apply.py:540–573|
|MCP reader/setter|Rebase expires_in from expires_at or legacy file mtime; next token save writes absolute expiry. First discovered issuer can stamp missing hermes_issuer **in place**; do not presume old tokens have no protected binding. Invalid DCR client triggers backup/remove client+metadata for re-registration. .client-binding.json and metadata hermes_server new in v1.0.1.|A:tools/mcp_oauth.py:468,506; Z:tools/mcp/auth/storage.py:255,332–378,573–588; v1.0.1:same:51,279|
|First use of secret caches|Real Hermes deletes obsolete writable-folder copies unread and regenerates current top-level caches. Do not copy secret cache bytes forward as credentials. DERIVED: leave to Hermes under the engine's policy.|v0.22.6:hermes_cli/home_data_layout.py (`git diff v0.22.5 v0.22.6 -- hermes_cli/home_data_layout.py`); Z:same:32–39|

## Other DATA: settlement versus normal operation

- **Cron load repair (already in A):** valid dict jobs list is canonical. Accept bare list; flatten ID-keyed map (`inline id or map key`); skip non-object elements; invalid jobs member → empty list; normalize malformed repeat.completed to nonnegative int or zero; tolerate invalid control chars on retry. Other top-level types → error, not empty file. On actual repair re-read under jobs lock, save even empty result; write-failed load may repair only in RAM. A:cron/jobs.py:1392–1425; Z:cron/jobs.py:1374–1475. Read-oriented normalization aligns legacy `skill`/`skills`, nullable name/prompt, display schedule, not all of which is an unconditional `load_jobs` rewrite (Z:same:444–531).
- **Cron tick:** distinguish schedule wall-clock change from offset-only mismatch, allow catch-up and record `timezone_migration_catchups.jsonl`. Do not rebase all timestamps mechanically or fire jobs offline. Per-job timezone, catch_up, grace_minutes from v0.22.6. Duration, host/profile timezone and time-of-scan are genuine inputs. A:cron/jobs.py:1121–1170; Z:same:865–949,1137–1195; `git diff v0.22.5 v0.22.6 -- cron/jobs.py`.
- **Cron later saves:** from v0.23.2 a job run sanitizes persisted error strings, including legacy failure stamps on idle siblings; wrap_response accepted. From v1.0.0 `last_run_silent` persisted by run outcome, not a reason to run jobs. `git diff v0.23.1 v0.23.2 -- cron/jobs.py cron/jobs_error_text.py`; Z:cron/jobs.py:2388–2433,2557; `git diff v0.23.6 v1.0.0 -- cron/jobs.py`.
- **Session index:** at initial store load fill routing keys missing from DB using sessions.json, retain unparseable entries rather than invent a SessionEntry, respect retirement fences; heal origins and stale/ended pointers, reopen/repoint/prune as appropriate. Full save to DB with optional JSON mirror; mirror fallback if DB write fails, atomic mode 0600. Mirror-disabled does **not** always mean file untouched: clean retired keys from an existing mirror so next boot does not resurrect them. JSONL transcripts are separate; rescue may divert into fallback JSONL, not a general rewrite of every session. A:gateway/session_persistence.py, A:gateway/session_transcript.py:221; Z:gateway/session_persistence.py:430–437,754–794,821–866,926–982,1062–1075,1147–1149; Z:gateway/session_transcript.py:228. `git diff v0.22.1 v0.22.3 -- gateway/session_persistence.py`.
- **Pairing:** store construction resolves active directory; if both exist, merge each nonempty alternate JSON dict *into* active file, active key wins; source remains. Hash/salt pending requests (legacy plaintext not accepted), missing/invalid created_at treated expired during pending-code cleanup. Not a rename of pairing/ to platforms/pairing/. Other `get_hermes_dir` consumers select populated legacy path and do **no move**. A:gateway/pairing.py:292; Z:same:293–315,351–377,536–549; Z:hermes_constants.py:712–723,836.
- **Bundled skills:** sync uses origin hash, distinguishes edits/deletions, baseline name-only manifest from user's current copy, and handles collisions. Old manifest is a text list, **not JSON**. Official optional skill match can backfill hub lock by comparison with shipped content; not an internet lookup. Already at A, hashing excludes runtime caches with exact old-hash fallback (A:tools/skills_sync.py:187–212). Source bundle changes matter even if writer didn't change: use `git diff --name-status A B -- skills optional-skills` per edge. A:tools/skills_sync_optional.py:193; Z:tools/skills_sync.py:117–129,193–209,322,366,458; Z:tools/skills_sync_optional.py:193–231. Without target release content use `owe`, not synthetic skill bodies/hashes.
- **Usage/curator:** missing values backfilled per skill on access, no global `.usage.json` rewrite implied; mutation/curator can persist a row. Curator backup/restore tracks skill references in cron/jobs.json, not a full restore of scheduled work. Chronological values use actual clock. A:tools/skill_usage.py:356; Z:same:353–368,384–405,732; Z:agent/curator_backup.py:296–309. Preserve memory Markdown; no demonstrated version-stamped memory rewrite (Z:agent/learning_graph.py:162–168).
- **SOUL:** home setup seeds missing/default comment-only template, leaves authored SOUL intact. Separate ladder #41 scans *whole roster*, checks protocol heading, removes legacy section only; one home's ladder could touch another home's SOUL. Signature/provenance matters, especially unstamped homes. A:hermes_cli/config_migrations.py:537; Z:hermes_cli/config.py:512–537; Z:hermes_cli/default_soul.py:57–62; Z:hermes_cli/config_migrations.py:607–633.
- **Checkpoints:** first store init archives pre-v2 per-workdir shadows into `legacy-<timestamp>`; does *not* import their history into new shared objects. Keep v2 housekeeping entries. Explicit rename of a profile may need to rename project refs, metadata and write ledger inside moved store; retryable via profile migrate-identity, not required just because a profile exists. A:tools/checkpoint_manager.py:461; Z:agent/checkpoints/manager.py:535–595; v0.23.3:agent/checkpoints/manager_profile_rename.py; Z:same:4,39,79–110; Z:hermes_cli/profile_identity.py:173–194.
- **Plugin moves:** left-core runs on use, update, and for some rows gateway/agent startup. Each row has its own home evidence; preserve toolset scope + installed/scoped markers, disabled choices, consent, retry notices. E.g. Camofox replaces browser toolsets only on proven core-era use; v55 Labs eligibility must be recorded before stamping. Do not mark plugin installed merely because it left core. Final rows/predicates: Z:hermes_cli/left_core_migration/rows.py (`git show v1.0.2:hermes_cli/left_core_migration/rows.py`); Z:hermes_cli/left_core_migration/migrate.py:211–247,515–525; Z:hermes_cli/left_core_migration/feature_use.py:96. Distinguish package installs (`owe`) from offline-preservable eligibility data.
- **Memory provider moves:** same provider name, settings and data dir; install selected missing provider plugin rather than convert memories. On update for all homes and once per process on agent init with retry backoff. Z:hermes_cli/memory_provider_migration.py:1–20,42–54,310,395. Codex runtime migration instead targets **external** `~/.codex/config.toml` with managed comments; do not stage it inside Hermes home (Z:hermes_cli/codex_runtime_plugin_migration.py:1,18–22,424).
- **Profiles:** normalize previous_names on read; targeted metadata writes preserve unspecified keys. Distinguish CLI sticky selection from Desktop first-boot profile heuristic: legacy explicit selection wins, evidence from running gateways/profile DB may produce `_migrated:true`; only heuristic-owned selection is eligible for later repair. Do not unconditionally create it in the Hermes home: that's a desktop preference path supplied by caller. Z:hermes_cli/profiles.py:877–931; Z:apps/desktop/electron/profile-migration.ts:168–209,266–303.
- **Deletion:** legacy tombstone + surviving profile identity counts as incomplete; newer `incomplete\n`/`deleted\n` written by deletion, not by reading an old tombstone. Dangling identity symlinks count; an empty .env alone can count for listing but not for gateway multitenancy. v0.23.4:hermes_constants.py:455; Z:same:463–526. Never bootstrap ghost profiles using the root's credentials.
- **Desktop/Webapp:** `ui-preferences.json` seeds allowlisted existing localStorage keys on first contact with a generation, adds only missing keys, corrupt document kept aside; revision is not format version. Connection import merges each Electron userData registry once, incl. v1 `connection.json` → v2 registry; decrypt safeStorage if possible, otherwise retain envelope/notice for later rewrite. OAuth tokens bound by connection ID/base URL; do not manufacture decrypted credentials. v0.22.6:hermes_cli/ui_preferences.py:14–17,208–233; v0.23.1:hermes_cli/gateway_connections.py:4–23; Z:apps/desktop/electron/gateway-connections-store.ts:591–600,672–693,790–817.
- **Manual transitions, not release-wide conversions:** backend migration writes versioned manifest before first apply step and retains backups; absent marker is normal, corrupt marker inhibits old backend start. Board metadata overlay never persists derived db_path; archive leaves tombstone board.json. Keep-host import can rewrite receiving home's settings, credentials and pause cron jobs (including non-host source material); not boot/update work. Z:hermes_cli/backend_migration_marker.py:1–27; Z:hermes_cli/gateway_migrate_backends_apply.py:229; Z:hermes_cli/kanban_db_boards.py:20–39,74–80; Z:hermes_cli/backup_keep_host.py:13–46.

## Consecutive pair matrix

- Slack session resolution moves a legacy key rather than copying it: adopt on workspace match, or claim a scope-less direct message once; never claim an unscoped group. A:gateway/session_recovery.py:357; Z:same:423–452. Separate import: schema v18 reads `sessions/sessions.json` beside the actual DB, skips metadata/invalid entries and fills only NULL gateway fields for matching sessions. Z:persistence/sqlite/_schema.py:1547–1570.
- Container boot, v0.23.6+: if `gateway_state.json` is a dict without non-null `desired_state` and the old state indicates autostart, atomically preserve siblings and add `desired_state:"running"` **before** the gateway overwrites transient status. Both default and named homes: v0.23.6:hermes_cli/container_boot.py:143,155,328–348.
- Catalog lookup adopts the in-tree sidecar only if the tracked install is pinned to that SHA and the recorded repo matches the live catalog entry. It copies provenance onto the installer record; a sidecar by itself proves neither provenance nor release. Z:hermes_cli/plugins_cmd_catalog.py:131–151.

`-` = no new transform identified for this column, **not** proof the target never writes those files. Inherited lazy work above is still relevant. Each row's reproducible source is `git diff <left> <right> -- hermes_cli agent cron gateway tools bots plugins apps/desktop skills optional-skills hermes_constants.py`. B = changed release bundle inputs for the existing sync (`git diff --name-only <left> <right> -- skills/ ':!skills/AGENTS.md'`); not automatic overwrite of a user edit. Do not execute user-facing features just to force the optional output shape.

|From → to|config.yaml|.env|auth/credentials|cron files|gateway/session files|skills/memories|profiles|other|
|---|---|---|---|---|---|---|---|---|
|v0.22.0 → v0.22.2|50 unchanged; no existing-home config migration|-|-|-|host publication adds `bootEpoch` (runtime only)|-|fresh model seed includes matching custom endpoint; no retrofit|derived `presets.ini`; Desktop userData `offered` (outside home); see anomaly below|
|v0.22.2 → v0.22.1|50→51 drops retired cron key; replay 46/50 during pass; frozen-worker save rebases edits onto live config|-|-|run with execution ID deduplicates/persists `canonical_completions`|save writes legacy Boolean `yolo` plus authoritative nullable `yolo_toggle`; skip retired session IDs on mirror import; hosted-room attachment bodies on use; new host publications omit `bootEpoch`|-|-|no inversion of generated presets or Desktop preferences; leave to owner|
|v0.22.1 → v0.22.3|51 unchanged; worker save distinguishes missing default-only branches from operator deletions|-|`auth.json.plugin_oauth` on grant/refresh/revoke|-|prune retired routes from existing mirror even if mirroring disabled; host publications now include `bootEpoch`|-|-|prune snooze/estimate JSON; plugin-update check results sidecar; conditional Desktop `offered` field and generated preset cache budget|
|v0.22.3 → v0.22.4|-|-|-|-|WhatsApp dashboard session repair is operator-triggered|-|-|-|
|v0.22.4 → v0.22.5|left-core registry adds mcp-serve, singularity, agent-importers (row predicates differ)|-|-|-|-|B|-|-|
|v0.22.5 → v0.22.6|52; Camofox/core-use; Copilot row|browser env → YAML only|shared Nous renewal; keychain vault keyref|per-job timezone/grace/catch_up fields|session route changes|B; derived prompt snapshot v5|-|UI preferences; discard legacy secret caches on use|
|v0.22.6 → v0.22.7|-|-|-|-|relay adapter/link capabilities, not a bulk conversion|-|-|-|
|v0.22.7 → v0.23.0|-|-|MCP accepts root-issuer slash variation in memory, no new token shape shown (tools/mcp_oauth_provider.py:155–205)|-|-|B|-|checkpoint staging excludes store and lock rather than changing old snapshots|
|v0.23.0 → v0.23.1|53; Yuanbao left-core row|-|machine OAuth token store|-|shared-session actor fields|B|-|machine connection registry import|
|v0.23.1 → v0.23.2|44 grouped; no stamp bump|-|provider/pool resolution changes, not blanket rename|wrap_response, scrub persisted failure details|thread-session routing|B|-|log_hash_salt|
|v0.23.2 → v0.23.3|54, template-comment guard|-|-|-|persistence interface replaces direct DB calls, JSONL fallback stays|B|checkpoint identity on profile rename|-|
|v0.23.3 → v0.23.4|-|-|-|-|-|B|delete-state tombstones|backend_migration.json on explicit apply|
|v0.23.4 → v0.23.5|left-core retries/kept-off handling|-|-|-|-|B; memory-provider installer lock/retry|-|backend migration apply changes|
|v0.23.5 → v0.23.6|55,56; Labs platform predicates|-|xAI retired endpoint handling|bounded retry for transient run causes|container boot adopts legacy run intent; durable route promotion/restore|B|-|backend migration browser handling|
|v0.23.6 → v1.0.0|57; Google left-core row|-|MCP issuer continuity guards|last_run_silent on run|thread route policy|B|-|Desktop composer scope migration|
|v1.0.0 → v1.0.1|equal-stamp probe, step-local failure/retry, deferred effects|deferred #13/#49|MCP client binding + hermes_server metadata|-|retired mirror cleanup on alternate load path|B|siblings participate in due/retry|bundled-install migration is mostly INSTALL|
|v1.0.1 → v1.0.2|-|-|-|-|-|-|-|transfer/backup restore changes (explicit import, not upgrade tail)|

## ANOMALY CHECK

**Conclusion:** v0.22.1 covers the durable, portable home-data formats found in v0.22.2; no v0.22.2-only migration of existing `config.yaml`, `.env`, `auth.json`, cron, session or skill data was found. It is **not** a byte-format superset of every writer: v0.22.2 emits an extra runtime host-record field, a generated runtime preset key, and a device-local Desktop preference field that v0.22.1 does not emit. None calls for a reverse rewrite by the upgrader.

**Real installations, not a chain edge:** installations that ran v0.22.1 and then the v0.22.2 executable can retain v0.22.1-level data (e.g. `_config_version: 51`). Continue those homes at **v0.22.1 → v0.22.3**; do not lower the stamp or replay 50→51 based on executable version or a host record. Compare v0.22.2:hermes_cli/config.py:1289–1356 with v0.22.1:hermes_cli/config_migrations.py:841–871.

**Release-branch audit:** `git cherry v0.22.1 $(git rev-parse v0.22.2^1) v0.22.0` gives the following eight `+` patches. Evidence per row: `git show <sha>`; `git diff v0.22.2^1 v0.22.2` is empty (use the first parent rather than inferring content from merge ancestry).

|Patch|On-disk effect; contrast with v0.22.1|
|---|---|
|`f80fc2a3a24`|Contributor email map in the checkout only. No home or runtime writer.|
|`7934442e567`|Publisher adds string `bootEpoch` to `host-{gateway,serve,desktop-serve}.json` on publication, empty when unavailable. v0.22.1 neither emits nor needs it; its parser selects known fields. Protocol stays 1. No sweep of old records. Optional sibling `host-<role>.token` still contains the original token text; no new token format.|
|`c7fa3cbfaa6`|Removes command-line identity checks from the record reader; no writer or file change.|
|`5b416e423ba`|Compares a legacy gateway record's `createTime` with boot time; rejects an identity without usable timestamps. Reads the existing record; no write or new field.|
|`4d984677b65`|Consults the host lock for an apparently pre-boot legacy gateway record. Intermediate probe ensured the state directory and opened `host-gateway.lock` in `a+`, so a read could create the directory/empty file; no new lock content or JSON field.|
|`91e63f843d7`|Removes that read-side creation before release: probes existing `host-gateway.lock` with `O_RDWR` without `O_CREAT`; missing means free. No record/token rewrite. The normal owner still creates/holds its lock.|
|`518ce272b92`|Local-turn timing and liveness are runtime behavior. Two conditional disk effects: generated `<root>/runtimes/llamacpp/presets.ini` may include `cache-ram` in MiB on Windows unified memory (boot/refit); Desktop's **Electron userData**, not the profile home, writes `keep-awake.json` as `{mode, offered}` on mode change/one-time sleep offer instead of v0.22.1's `{mode}`. No migration of the user's config or auth store. v0.22.2:hermes_cli/local_runtime/binaries.py:40–44, `bootstrap.py:234–258,310,460`, `presets.py:140–144`; v0.22.2:apps/desktop/electron/keep-awake-controller.ts:55–105; v0.22.1:apps/desktop/electron/main.ts:17142–17174.|
|`79b3b724353`|Recorded epoch but current epoch unreadable → liveness unknown, not a match. Reader-only; no write or new field.|

**Where the host files live:** per OS user, normally `$XDG_STATE_HOME/hermes/gateway-locks` (fallback `~/.local/state/hermes/gateway-locks`), override `HERMES_GATEWAY_LOCK_DIR`; not the per-profile `gateway_state.json`, `gateway.pid` or `gateway.lock`. Publication writes the JSON atomically, plus the optional token when supplied; probing does not publish. v0.22.2:gateway/status.py:319–336; v0.22.2:gateway/host_rendezvous.py:53–73,107–151,216–225,265–283,550–591; compare v0.22.1:same:105–149,481–502 and v0.22.3:same:121,152.

**Tag-tree cross-check, not just cherry:** `git diff --stat v0.22.0 v0.22.2 -- .env.example gateway/host_rendezvous.py 'hermes_cli/config*.py' 'hermes_cli/auth*.py' cron/jobs.py gateway/session_persistence.py 'tools/skills_sync*.py'` reports **only** `.env.example` and `gateway/host_rendezvous.py`. The example adds commented NVIDIA keys and fixes whitespace; no user's `.env` is changed. Outside that selection the fresh-profile seeder can copy a legacy `custom_providers` entry or a matching `providers` endpoint, preserving references; the dashboard can save a chosen custom base URL. These are creation/selection writes, **not** an existing-home conversion; v0.22.1 has the same seed module (`git diff v0.22.2 v0.22.1 -- hermes_cli/profile_model_seed.py` is empty). See `git diff v0.22.0 v0.22.2 -- hermes_cli/{profiles,profile_model_seed}.py hermes_cli/web_routers/profiles.py`. A sealed Windows MCP launch may also populate `cache/mcp-npx/<hash>/` with installed packages, not user data (v0.22.2:tools/mcp_tool_config.py:465–532).

**Other two direct diffs:** `git diff v0.22.2 v0.22.1 -- hermes_cli/config{,_defaults,_migrations,_worker_save}.py cron/jobs.py gateway/{session,session_persistence,host_rendezvous,hosted_room_attachments}.py` separates step 51 and the `yolo_toggle` writer from host publication. `git diff v0.22.1 v0.22.3 -- hermes_cli/{config_migrations,config_worker_save,plugin_oauth,plugins_cadence,prune_advisor}.py cron/jobs.py gateway/session_persistence.py tools/skills_sync*.py` shows no new config step or jobs writer on that edge. See v0.22.3:hermes_cli/plugin_oauth.py:236–275,405–408,486,523; v0.22.3:hermes_cli/plugins_cadence.py:20–60; v0.22.3:hermes_cli/prune_advisor.py:130–143,213–223. The skills hash ignores runtime caches and tries the old hash **already at v0.22.0**, not a v0.22.3 migration (v0.22.0:tools/skills_sync.py:187–212).

## Detection hints (positive, read-only; absence never disproves a lazy release)

|Target|Candidate fact / reason no safe fact|Evidence|
|---|---|---|
|v0.22.2|No unique portable DATA marker found versus v0.22.0: both stamp 50. `bootEpoch` shows a compatible host writer ran (lazy; v0.22.2 or v0.22.3+), **not** a home-data floor.|ANOMALY CHECK; v0.22.2:gateway/host_rendezvous.py:117–121,572–591|
|v0.22.1|First `stamp ≥ 51` in data order; lazy `yolo_toggle` in a Hermes-written session mirror also supports this floor. Neither identifies the running executable.|v0.22.1:hermes_cli/config_migrations.py:841; `git diff v0.22.2 v0.22.1 -- gateway/session.py`|
|v0.22.3|A Hermes-written plugin OAuth grant with fingerprint in `auth.json.plugin_oauth`, or `.auto_prune_prompt.json` with `snoozed_until` from the prune advisor (both lazy). Stamp 51 alone is insufficient.|v0.22.3:hermes_cli/plugin_oauth.py:236–275,486; v0.22.3:hermes_cli/prune_advisor.py:141–143; `git diff --name-status v0.22.1 v0.22.3 -- hermes_cli/{prune_advisor,plugin_oauth}.py`|
|v0.22.4|UNKNOWN; dashboard repair leaves a usable older-format session, not a release stamp.|`git show v0.22.4:hermes_cli/web_whatsapp_session.py`|
|v0.22.5|Conditional left-core installed/scoped row for newly migrated feature is a lead only; require automatic writer provenance, not presence of plugin code.|`git diff v0.22.4 v0.22.5 -- hermes_cli/left_core_migration.py`|
|v0.22.6|Stamp ≥52; lazy authenticated shared-store renewal or genuine UI-preferences v1 generation also supports this floor.|v0.22.6:hermes_cli/auth_nous.py:414; v0.22.6:hermes_cli/ui_preferences.py:231|
|v0.22.7|UNKNOWN; existence of relay URL in an editable dotenv is not proof.|v0.22.7:gateway/relay/link.py:81|
|v0.23.0|UNKNOWN unique non-SQLite marker; legacy absolute token expiry and issuer both predate this pair.|A:tools/mcp_oauth.py:468,506|
|v0.23.1|Stamp ≥53 or genuine machine registry v2 with importedFrom/revision (lazy, only after import/save). Not arbitrary v2 registry from Electron userData.|v0.23.1:hermes_cli/gateway_connections.py:4–23|
|v0.23.2|Home log_hash_salt written by logger (lazy); absence harmless. No new stamp.|v0.23.2:gateway/platforms/helpers.py (`git grep -n log_hash_salt v0.23.2 -- gateway/platforms/helpers.py`)|
|v0.23.3|Stamp ≥54. Bare `cache_ttl: 5m` is expressly *not* a marker.|v0.23.3:hermes_cli/config_migrations.py:789|
|v0.23.4|Valid backend_migration.json apply manifest (manual), or lifecycle tombstone containing new status (lazy).|v0.23.4:hermes_cli/backend_migration_marker.py:20; v0.23.4:hermes_constants.py:455|
|v0.23.5|UNKNOWN. Installer retries and lock handling need not change successful output.|`git diff v0.23.4 v0.23.5 -- hermes_cli/{left_core_migration,memory_provider_migration}.py`|
|v0.23.6|Stamp ≥55 (55 and 56 first ship together; finished pass normally 56). A MoA slot naming the replacement alone could be a user's choice.|v0.23.6:hermes_cli/config_migrations.py:816,836|
|v1.0.0|Stamp ≥57; last_run_silent is an optional run-written field, not evidence that all old jobs need it.|v1.0.0:hermes_cli/config_migrations.py:1050; `git diff v0.23.6 v1.0.0 -- cron/jobs.py`|
|v1.0.1|mcp-tokens/<server>.client-binding.json matching configured client's binding (lazy); equal stamp 57 not enough.|v1.0.1:tools/mcp/auth/storage.py:279|
|v1.0.2|UNKNOWN automatic non-SQLite marker. Import undo records are conditional operator artifacts, not installation-wide proof of update.|Z:hermes_cli/backup_keep_host.py:40–46; `git diff v1.0.1 v1.0.2 -- hermes_cli/backup*.py`|

## UNKNOWN / handoff

- Coverage is not a proof of exhaustive discovery. Per-family first/last and endpoint owners are unresolved where marked `?`, especially third-party plugin data (`hermes_pm_*`, credentials/), SDK/browser files, media and platform-specific leaves. Export allowlists establish recognition, not authorship. Do not delete unknowns.
- Still need exact release-by-release **write** contracts for provider-specific credential pool rows, platform adapter files, non-transcript session artifacts, plugin-private archives and some desktop preferences; a reader accepting a field does not prove that release wrote it. Inspect per-tag owner diffs rather than using the last tag's behavior throughout.
- Bundle/hash-based skills sync, left-core plugin discovery and OS keychain import may require data outside the supplied home. UNKNOWN actual outcome without target release assets, legacy userData, keys and original environment. Emit owed work where appropriate, not made-up content or completion marks.
- UNKNOWN unique positive portable marker for several same-stamp pairs, including v0.22.0 → v0.22.2; user edits, imports and old files carried forward defeat discriminators based on key absence. Matrix dashes are bounded findings, not certification of a no-op release.
