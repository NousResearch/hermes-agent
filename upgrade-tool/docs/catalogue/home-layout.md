# Catalogue: home-layout

## 1. Data in this area

H = each-home (including root); R = installation root, not the current launch profile. F = `v2026.8.3`, Z = `v1.0.2`. Other release numbers denote the exact tags in `upgrade-tool/src/hermes_upgrade/__init__.py:8–40`. Dates below are *supported-chain* dates: F means present at the floor, not necessarily invented there. A path seen by a reader or in a portable-export allowlist is not necessarily written by Hermes. Never recursively upgrade a backup as a home.

**Five-anchor enumeration.** The following codes denote positive *direct literal path construction* at ① 0.20.0, ② 0.21.0, ③ 0.22.0, ④ 0.23.0, ⑤ 1.0.2. The survey was `git grep -nE 'get_hermes_home\(\) */|hermes_home */ *["\x27]|HERMES_HOME' v2026.8.3 v2026.8.31 v0.22.0 v0.23.0 v1.0.2 -- '*.py' ':!tests'` (7,798 matching lines); grouped by first string operand following `get_hermes_home()` or `hermes_home`. These are **presence**, not negative writer or introduction evidence (e.g. `kanban/` exists at F through a helper). The rows that follow include indirect constructors, nested paths and non-Python writers. Within opaque trees every descendant belongs to the owner of the tree unless explicitly excepted.

|Anchor hits|Owner|Home-relative paths (default H unless marked R)|
|---|---|---|
|12345|config|`config.yaml`; include `config.yaml.bak-*`, `config.yaml.corrupt.*.bak`, `backups/config/` by writer, not every file with suffix `.yaml`|
|12345|credentials|`.env`, `.anthropic_oauth.json`, `auth.json`, `google_token.json`, `slack_tokens.json`, `whatsapp/session/`, `proxy/`; dotenv backups and pools are not separate home-layout steps|
|1234; 345; 12|credentials|`feishu_comment_pairing.json`; `google_chat_user_client_secret.json`, `google_chat_user_oauth_pending{,.json}`, `google_chat_user_tokens/`; credentials inventories secrets only: Honcho/Hindsight provider behavior is in other-stores §6; Mem0 is in this catalogue’s §6|
|12345|gateway|`sessions/` including routing `sessions/sessions.json`, transcripts and attachments, `gateway_state.json`; handles gateway-owned `gateway/`, `channel_aliases.json`, `gateway_voice_mode.json`, `pending_messages/`|
|12345|cron|`cron/**` including jobs, recovery history, run outputs and skill rewrites; `scripts/` is home-layout, not part of this tree|
|2345|kanban|`kanban/current`, `kanban/boards/<slug>/board.json`, attachments, workspaces, logs; discover board directories directly, not just active board|
|12345|state-schema / state-fts / state-backfills|`state.db` + SQLite sidecars; schema/FTS/row backfills share the store, not three files|
|various|SQLite families|kanban: root board DBs and each-home `projects.db`; cron: cron store family; gateway: `shared-state.db`; state-schema/fts/backfills plus gateway: `state.db`; other-stores: remaining SQLite families, including `response_store.db`, `verification_evidence.db`, `runs_idempotency.db` and `memory_store.db`.|
|12345|home-layout|`SOUL.md`, `skills/`, `skill-bundles/`, `memories/`, `checkpoints/`, `profiles/` R, `plugins/`, `pets/`, `skins/`, `hooks/`, `scripts/`, `session-exports/`, `backups/`, `images/`, `pastes/`, `pending/`, `sandboxes/`, `modal_snapshots.json`, `.hermes_history`, `telemetry/` (outbox exception to logs), `state/` (mixed; host rendezvous is runtime)|
|2345; 345|home-layout|`plugin-data/`, `.curator_backups/`, `browser-profile/`, `terminal-sessions/`; `a2a_conversations/`, `archive/`, `bot-desktop/`, `google_chat_bot_id.json`, `relay-plugins.toml`, `vercel_sandbox_snapshots.json`|
|12345; 1234; 123; 12; 2|home-layout|`google_chat_thread_counts.json`; `byterover/`, `feishu_comment_rules.json`; `singularity_snapshots.json`, `browser_recordings/`; `hindsight/`; `profile-exports/` R (helper at Z)|
|various|derived/runtime|Runtime/install exceptions, listed once: pid/token/lock/socket/lease/singleton files, `gateway.pid`, `gateway-starts.log`, `locks/`, `.backup.lock`, `.clean_shutdown`, `.container-mode`, `.gateway-launchd-unsupported`, `.mcp-discovery.lock`, `.restart_*`, `.update_{check,output.txt,exit_code,pending.json,pending.claimed.json,prompt.json,response}`, `.codex_gpt55_autoraise_notice`, `sticker_cache.json`, `feishu_seen_message_ids.json`, `logs/` except update receipts, `moa-traces/`, `a2a_audit.jsonl`, `perf.log`, `interrupt_debug.log`, `processes.json`, `spawn-trees/`, `spawn-ledger.json`, `cache/` except installer records and `schema_columns.json`, `tmp/`, `runtime/`, `chrome-debug/` diagnostics, `browser_screenshots/`, `context_length_cache.yaml`, `models_dev_cache.{json,etag}`, `{provider,ollama_cloud}_models_cache.json`, `.managed`, `.install_method`, managed `hermes-agent/`, `bin/`, `lib/`, `lsp/`, `node/`, `node_modules/`, `npmrc`, `optional-mcps/`, `optional-skills/`, `mcp-installs/`, `photon/` sidecar, `installs/` except keyed bootstrap records, `tools/`, `environments/`, `runtimes/`, `serve_restart_pending/`, `source-checks/`, `desktop-build-stamp.json`, `web-ui-build-stamp.json`, `disk-cleanup/` runtime artifacts. Do not treat generated presets or installer checksums as a release stamp. See Z:`hermes_cli/home_data_layout.py:10–55`, F:`hermes_cli/profiles.py:44–125` and the anchor search. Browser credentials are not disposable.|

**Nested families and helper crosswalk** (release spans inclusive; `?` = exact first/last not established; absence on another anchor is not proof of removal):

|Owner / scope|First–last|Path and enumeration|Writer / tagged evidence|
|---|---|---|---|
|home-layout H|F–Z|`skills/**/SKILL.md` and sibling assets; `.bundled_manifest`, `.usage.json`, `.hub/{lock,taps}.json`, `.archive/`, `.curator_{state,suppressed}`, backup snapshots containing `skills.tar.gz,manifest.json,cron-jobs.json`, `.org-{baseline,provenance}.json`; inspect actual member paths; no uniform schema for assets.|F:`tools/skills_sync.py:57–139`, `tools/skill_usage.py:82–86`, `agent/curator_backup.py:71–83`; Z:`tools/skills_sync_optional.py:193–231`|
|home-layout H|F–0.21.5 writer|`skills/.sync_manifest`, `skills/.sync_state`, device identifier; not the bundled manifest, and not a server-side manifest.|F:`tools/skills_sync_client.py:937–987`; `git diff --name-status v2026.9.24 v0.21.6 -- 'tools/skills_sync_client*'`|
|home-layout H|F–Z|`memories/{MEMORY,USER}.md`, `SOUL.md`; portable root `MEMORY.md`, `USER.md`, `system_prompt.md`, `AGENTS.md`, `CLAUDE.md`, `.cursorrules`, `todo.json`, `knowledge/`, `preferences/` are not aliases to migrate. `hindsight/config.json`, `honcho.json`, `mem0.json` are sensitive files inventoried by credentials: see other-stores §6 for Honcho/Hindsight and home-layout §6 for Mem0.|F:`tools/memory_tool.py:55–67,223–234`, `hermes_cli/profiles.py:199–244`; Z:`hermes_cli/profiles.py:270–278`|
|home-layout H|F–Z|`checkpoints/{store/,legacy-*,.last_prune}`; enumerate direct children for archival; `store/{objects,refs/hermes,indexes,projects,info/exclude}`. Never descend into archives to discover more homes.|F:`tools/checkpoint_manager.py:14–30,373–438`; Z:`agent/checkpoints/manager.py:14–25,535–608`|
|home-layout H|F–Z; new root 0.20.4|`plugins/hermes-achievements/{scan_snapshot,scan_checkpoint,state}.json` → `plugin-data/hermes-achievements/<same>`; old remains. `plugins/<id>/` can be user-authored: do not replace; `plugins/.install-metadata.json` keyed by plugin name, not `_left_core_installed`.|F:`plugins/hermes-achievements/dashboard/plugin_api.py:146–154`; Z:`hermes_cli/plugins_provenance.py:44–55`, `plugins/hermes-achievements/dashboard/plugin_api.py:141–173`|
|home-layout R / H|F–Z|`desktop-plugins/<id>/`, `profiles/<name>/desktop-plugins/<id>/`, including loose files and standalone folders independent of agent plugins. `desktop/` turn markers; `desktop.json` exported preferences, `composer-pastes/`, `assets/`, `attachments/`, `downloads/` conversation content, not host registry.|F:`apps/desktop/electron/main.ts:11104–11117`; Z:`apps/desktop/electron/desktop-plugins-root.ts:163–215`, `hermes_cli/profiles.py:273`, `apps/desktop/electron/hardening.ts:644`|
|home-layout R / H|F–Z; tombstone 0.21.0+|`profiles/<id>/`, R `active_profile`, H `profile.yaml`, `distribution.yaml`, `.no-bundled-skills`; `profiles/.deleted/<name>` R, `profiles_run_elsewhere/<profile>.json` R (?–Z). At Z recognize `[a-z0-9][a-z0-9_-]{0,63}` named directories except `default`, using identity files `config.yaml,.env,SOUL.md,profile.yaml,auth.json,state.db` (including symlinks); check `named_profile_is_live`, not directory existence. Different routines intentionally enumerate differently.|F:`hermes_cli/profiles.py:38–69,275–291,812–850`; `v2026.8.31:hermes_constants.py:233`; Z:`hermes_constants.py:447–526`, `bots/roster_probe.py:88–105`, `hermes_cli/profiles_run_elsewhere.py:49`|
|home-layout H / R|0.21.5–0.21.5 role adoption; 0.21.6–0.21.7 separate guide|`profiles/hermes-setup/profile.yaml`, then `.setup-profile.json`; launch-home `config.yaml:onboarding.seen.setup_intro`; do not turn markerless profiles into guides after narrowing.|`v2026.9.24:hermes_cli/setup_profile.py:52–78`; `v0.21.6:hermes_cli/profiles.py:94`, `v0.21.7:hermes_cli/setup_profile.py:146–188`|
|home-layout R|0.21.6+ shared adoption|`models/*.gguf`, `models/assets/*.gguf`; same subtrees formerly in each profile, `runtimes/llamacpp/presets.ini` generated on host. No recursive glob.|`v0.21.6:hermes_cli/local_runtime/bootstrap.py:92–133`; `v0.22.2:hermes_cli/local_runtime/bootstrap.py:234–258`|
|home-layout H|0.21.4–Z|`relay-plugins.toml` plus selector in `.env`; `config.yaml:plugins.enabled` independent. No deletion of `plugins/nemo_relay` or `plugins/observability/nemo_relay` by the list migration.|`v2026.9.21:hermes_cli/relay_plugin_migrate.py:160–210`; Z:`hermes_cli/config_migrations.py:560`|
|home-layout H|0.21.6–Z with row-specific introductions|`_left_core_{used,scoped,installed}`, `known_plugin_toolsets` in raw config; `cache/left-core-notices.jsonl`, `cache/left-core*.failed`, `cache/left-core.{placed,installing}-<plugin>` plus default-installer equivalents are not installation success. `import-sync.json` is importer data, not a feature marker for all plugins.|Z:`hermes_cli/left_core_migration/{migrate.py:118–168,homes.py:176–214,notices.py:26}`, `hermes_cli/memory_provider_migration.py:54–65`|
|home-layout, OS user|0.22.0–Z|Hermes `.machine` JSON; settlement and the historical guest transition share one primary. Alternate marker files are read-only.|`v0.22.0:hermes_platform/resolver/known_dirs.py:36–45`, `v1.0.2:hermes_cli/install_state.py:145–168`.|
|home-layout R / H|0.20.4–Z for identity|`install_id` stable installation ID; `log_hash_salt` H (0.23.2+); root and older H `logs/update_receipts/{latest.json,latest-update.json,update_*.json}` including PM receipts; `backend_migration.json`, `backend_migration/` H (0.23.4+, backups may contain secrets). No scan of backup contents. |Z:`hermes_cli/install_identity.py:16,55–85`, `gateway/platforms/helpers.py:502`, `hermes_cli/update_receipt.py:234–261,360`, `hermes_cli/backend_migration_marker.py:3–20`|
|home-layout R / H|0.22.6+ prefs; 0.23.1+ connections|`ui-preferences.json` R; `gateway-connections.json` R and `gateway-connection-tokens.json` R (credential sidecar); Electron `userData` and keychain are **not** children of R. Home registry does not authorize upgrading an external one.|Z:`hermes_cli/ui_preferences.py:3–24,337`, `hermes_cli/gateway_connections.py:4–23,186,358`|
|home-layout H / R|F or ?–Z|`workspace/`, `plans/`, `state-snapshots/<id>/manifest.json` and snapshots, `shell-hooks-allowlist.json`, `pets/<slug>/pet.json` and sprites, `bot_relay/{roster.json,outbox/,claimed/,replies/}` R, `telemetry/shared_metrics/outbox/<package_id>.json`, `gateway_voice_mode.json`, platform conversation state and rules; no recursive transformation.|F:`agent/shell_hooks.py:140`, `agent/pet/store.py:58`, `hermes_cli/observability/shared_metrics.py:51–53,433`; Z:`bots/relay.py:35,86,293,376,429`|
|credentials H / R|F or ?–Z|`.op.env`, `auth.json.corrupt`, `shared/nous_auth.json` R, `.copilot_jwt.json`, `mcp-tokens/<safe>.{json,client.json,meta.json,cimd-off,client-binding.json}` (last suffix 1.0.1+), `pairing/` and `platforms/pairing/`, `matrix/store/` and `platforms/matrix/store/`, `platforms/whatsapp/session/`, `vault/`, provider `auth/`, `webapp/{sign-in-registration,native-sign-in-tokens}.json`, `workspace/meetings/{auth,nodes,node_token}.json`, `weixin/accounts/`, `teams_pipeline_store.json`, `webhook_subscriptions.json`, `{browser-profile,browser-profiles,browser_profiles,browser_auth}/`; browser archives can contain logins. Scope secrets to their actual owner.|F:`gateway/pairing.py:340–376`, `tools/mcp_oauth.py:429–512`; Z:`hermes_cli/home_data_layout.py:32–55`, `hermes_cli/profiles.py:166–187`, `tools/mcp/auth/storage.py:255–332`|
|gateway / config / cron / other-stores|F or ?–Z|`gateway.json` legacy settings consulted under config; `gateway/dead_targets.json`, `gateway/restart_loop.json`, `state/gateway.lifecycle.json`, platform thread records; `cron/{jobs.json,output/<id>/,timezone_migration_catchups.jsonl,usage_audit.jsonl}`. SQLite family inventory including non-core stores: [inventory-stores](../research/inventory-stores.md).|F:`gateway/config.py:1256–1270`, `cron/jobs.py:84–115`; Z:`gateway/config_loader.py:27–39`, `gateway/lifecycle_ledger.py:42`.|

**All-release constructor ledger.** To distinguish a refactor from deletion, this second, independent scan tracks non-test Python *references*, not retirement of data: `git grep -hE '(get_hermes_(home|dir|root)\(\)|get_default_hermes_root\(\)|\bhermes_home|\bprofile_home) */' TAG -- '*.py' ':!tests' ':!*/tests/*'`; extract the first immediate quoted path operand per match, diff sets in data order. Use the F set below and apply all deltas through TO (a dash removes only a search hit). Relative strings with a trailing slash refer to the same directory. This ledger supplements, not replaces, nested helper families above.

|Release|New literal hits|Hits no longer direct|
|---|---|---|
|0.20.0|`.anthropic_oauth.json .codex_gpt55_autoraise_notice .container-mode .env .gateway-launchd-unsupported .install_method .managed .mcp-discovery.lock .skills_prompt_snapshot.json .update_check .update_exit_code .update_response SOUL.md active_profile auth.json backups bin browser_recordings browser_screenshots byterover cache channel_aliases.json channel_directory.json checkpoints chrome-debug config.yaml context_length_cache.yaml cron desktop-build-stamp.json desktop-ssh disk-cleanup feishu_comment_pairing.json feishu_comment_rules.json feishu_seen_message_ids.json gateway gateway-starts.log gateway.pid gateway_state.json google_token.json hermes-agent hindsight honcho.json hooks images lib logs lsp mcp-installs mem0.json memories memory_store.db moa-traces modal_snapshots.json models_dev_cache.json node node_modules ollama_cloud_models_cache.json optional-mcps optional-skills pastes pending pending_messages perf.log pets photon plugins processes.json profiles projects.db provider_models_cache.json proxy response_store.db runtime sandboxes scripts session-exports sessions shared singularity_snapshots.json skill-bundles skills skins slack_tokens.json spawn-trees state state.db state.db-wal sticker_cache.json telemetry tmp verification_evidence.db web-ui-build-stamp.json whatsapp`|—|
|0.20.1|`.backup.lock kanban plugin-data profile-exports`|—|
|0.20.2|`models_dev_cache.etag terminal-sessions`|—|
|0.20.3|`.curator_backups`|—|
|0.20.4|—|—|
|0.20.5|—|—|
|0.20.6|`browser-profile`|—|
|0.21.0|`runs_idempotency.db`|—|
|0.21.1|`browser_auth google_chat_bot_id.json google_chat_user_client_secret.json google_chat_user_oauth_pending google_chat_user_oauth_pending.json google_chat_user_tokens models runtimes vercel_sandbox_snapshots.json`|`models_dev_cache.etag models_dev_cache.json optional-mcps optional-skills profile-exports state.db-wal`|
|0.21.2|`npmrc`|—|
|0.21.3|`a2a_audit.jsonl a2a_conversations archive google_chat_thread_counts.json mem0_qdrant`|—|
|0.21.4|`relay-plugins.toml serve_restart_pending`|—|
|0.21.5|`bot-desktop`|`.managed hindsight`|
|0.21.6|`desktop-installed-apps.json environments free_tier locks tools`|`.update_check honcho.json mem0.json mem0_qdrant web-ui-build-stamp.json`|
|0.21.7|`desktop-plugins`|`memory_store.db`|
|0.22.0|—|—|
|0.22.2|—|—|
|0.22.1|—|—|
|0.22.3|—|—|
|0.22.4|—|—|
|0.22.5|`source-checks`|`singularity_snapshots.json`|
|0.22.6|—|`browser_auth browser_recordings browser_screenshots`|
|0.22.7|—|—|
|0.23.0|—|—|
|0.23.1|—|—|
|0.23.2|—|—|
|0.23.3|—|`lib`|
|0.23.4|—|`a2a_audit.jsonl`|
|0.23.5|`.restart_notify.json`|—|
|0.23.6|—|`byterover feishu_comment_pairing.json feishu_comment_rules.json feishu_seen_message_ids.json tmp`|
|1.0.0|—|`mcp-installs`|
|1.0.1|`installs`|—|
|1.0.2|—|—|

**Additional ownership from helper lookups.** H `home/` (subprocess HOME), `desktop-ssh/`, `mem0_qdrant/`, `slack-manifest.json`, `buzz/channel-cursors.json`, `.auto_prune_prompt.json` (0.22.3+ snooze) and `.codex_gpt55_autoraise_notice` (durable notice receipt rather than disposable temp): home-layout. `hosted-room-attachments/` (0.22.1+): gateway, beside actual database. H `telemetry/shared_metrics/pending_updates/*.json` (pending export; no transmission), `skills/.curator_ledger.jsonl`, `plugins/<id>/.hermes-catalog.json` (untrusted convenience copy); H `vault/vault.{key,json.enc,keyref}` → credentials, `keyref` 0.22.6+. R `free_tier/{sign_in_offer,connector_offer}.json` belongs to home-layout (first-task clock and prior offers, not the anonymous guest credentials): single record at 0.21.6, split kinds at 0.22.5. R `desktop-installed-apps.json` is an install receipt. R `<install-state>/bootstrap/<profile>.json` records per-profile results under the installation key, not a data level. Sources: F:`hermes_cli/profiles.py:38–69`; Z:`hermes_cli/{slack_cli.py:131,free_tier_offer.py:29–55,boot_bootstrap.py:128–133,gui_uninstall.py:52,prune_advisor.py:35–39}`, `plugins/platforms/buzz/buzz_cursors.py:10–64`, `gateway/hosted_room_attachments.py:52`, `agent/vault_store.py:250–259`, `tools/skill_ledger.py:85`, `agent/agent_init_compression_notice.py:38`. H `gateway-connection-tokens.json` is **root-scoped credentials** (R), not a portable per-profile store. `gateway-connections.json` remains home-layout; secrets contained in it must be preserved.

**Writer and helper checks on the five anchors.** A second pass over the matching tagged Python blobs followed local path variables and small path-returning helpers to `write_text`, `write_bytes`, `mkdir`, `unlink`, `chmod` and atomic text/JSON writers (209 candidate relative patterns; lexical aliases are candidates, not proof). Additional H paths: `supermemory.json` (provider settings), `bundled-plugins/` (plugin-dev install material), `gateway-service/` (Windows launcher installation), `hook_outputs/<id>/…` (tool spill); `google_chat_user_token.json`, `google_client_secret.json`, `google_oauth_pending.json` belong to credentials, not model state. Evidence `git grep -nE 'supermemory\.json|bundled-plugins|gateway-service|hook_outputs|google_chat_user_token\.json|google_client_secret\.json|google_oauth_pending\.json' TAG -- '*.py' ':!tests'`. Non-test Electron: `.hermes-update-in-progress`, `.hermes-update-result.json` at R are update-handoff/receipt files, not a Hermes release stamp (Z:`apps/desktop/electron/{update-marker.ts:67,handoff-result.ts:81}`); `bootstrap-cache/` is derived. Keep transient update-result handoff separate from historical `logs/update_receipts/`.

`git grep -nF 'get_hermes_dir(' TAG -- '*.py' ':!tests'` adds both aliases (current / legacy): `cache/audio` / `audio_cache`, `cache/delegation` / `delegation_cache`, `cache/documents` / `document_cache`, `cache/images` / `image_cache`, `cache/piper-voices` / `piper_voices_cache`, `cache/screenshots` / `browser_screenshots`, `cache/videos` / `video_cache`, `cache/web` / `web_cache` (all five); `cache/exec` / `exec_spill` (②–⑤); `cache/computer_use` / `computer_use_cache` (②); `cache/video` / `temp_video_files` and `cache/vision` / `temp_vision_images` (①②); all derived/runtime. `platforms/whatsapp_cloud/media` / `whatsapp_cloud/media` (all five) are adapter media. Occupied legacy directories can remain authoritative in place; *do not bulk move*. F:`hermes_constants.py:247–282`; Z:`plugins/platforms/whatsapp_cloud/adapter.py:161`. These alias hits are not exact dates of creation.

**Identity and deletion detail.** `install_id` first appears in dashboard lookup at 0.20.4 (`v2026.8.18:hermes_cli/web_server.py:3337–3368`) and moves to the shared helper in 0.21.0 (`v2026.8.31:hermes_cli/install_identity.py:16,74–111`); do not copy F's distinct config `monitoring.install_id` (`v2026.8.3:agent/monitoring/policy.py:18–41`). Update receipts begin at 0.20.5 under the launch home (`v2026.8.19:hermes_cli/update_receipt.py:126–129,197–200`); root writer at `v0.21.6:hermes_cli/update_receipt.py:229–236` does not bulk-move past history. `profiles/.deleted/<name>` changes at 0.23.4 from a presence marker to `incomplete\n`/`deleted\n`; read the directory and its identity markers before interpreting the bytes. A surviving home with identity still counts as incomplete with a legacy marker; for a remaining shell only a finished record establishes completion. No automatic sweep rewrites all old tombstones. `v0.23.4:hermes_constants.py:455ff`, Z:same:497–526. Z's stricter **servable** identity excludes an empty regular `.env` as sole evidence, not used as a substitute for the GGUF adopter's identity test (Z:same:463–497).

`relay-remove-legacy-enable` is owned by config as `config-rung-38`; no standalone step here.

`soul-remove-bot-protocol` is owned by config as `config-rung-41`; no standalone step here.

Split-use evidence belongs to config-first-stamp, config-rung-52 and config-rung-55, not an independent installation or save.

Credentials owns `nous-grandfather-welcome-guest`; home-layout owns the root first-install latch and external marker checks in the same pass.

|Datum (H = each-home; R = root)|First release (F = 0.20.0)|Owner / evidence|
|---|---|---|
|H `prefill.json`|F|optional skill-owned referenced input, not a cache; `v2026.8.3:optional-skills/security/godmode/scripts/auto_jailbreak.py:60–62`; `v1.0.2` same `:417–420,664–673,723–743`.|
|H `telephony_state.json`|F|Optional skill state, not a credential pool or generic cache. `v2026.8.3:optional-skills/productivity/telephony/scripts/telephony.py:84,145–165`; `v0.22.0` same `:85`; `v1.0.2` same `:85,148–167`.|
|R `.hermes-update-paused-gateways.<install-key>.json`|0.21.6|Nothing beyond runtime inventory; updater recovery, not data to replay. `v0.21.6:hermes_cli/update_pause_record.py:53–71`; `v1.0.2` same `:444–468,1070`.|
|H `workspace/meetings/.active.json`|F|Session-scoped process pointer, not a durable credential record. Leave untouched; no migration or bot launch. `v2026.8.3:plugins/google_meet/process_manager.py:4,28–44`; `v0.22.0` same `:22–32`.|

`.` (each-home, 0.20.0–1.0.2) belongs to `home-ensure`. An admitted home reaches ordinary home initialization. See `v2026.8.3:hermes_cli/config.py:867–934`.

`install_id` (root, 0.20.4–1.0.2) belongs to `install-identity`. A dashboard lookup or another supported consumer actually requests installation identity. See `v2026.8.18:hermes_cli/web_server.py:3337–3368`.

`models/` (root, 0.21.1–1.0.2) belongs to `model-files`. Enabled local runtime reaches directory creation or a supported move needs its destination. See `v2026.9.7:hermes_cli/local_runtime/bootstrap.py:181–234`.

`.skills_prompt_snapshot.json` (each-home, 0.20.0–1.0.2) is Hermes-owned; `prompt-index` keeps its membership slot but never writes it (F2=A): only a real prompt build writes the snapshot, and every tag rejects and rebuilds an absent, old or stale one. See `v2026.8.3:agent/prompt_builder.py:1352–1447`.

`installs/<key>/bootstrap/<profile>.json` (root, 0.21.6–1.0.2) belongs to `boot-record`. Installation bootstrap has produced actual results for the resolved installation and profile. See `v0.21.6:hermes_cli/boot_bootstrap.py:105–134`.

## 2. Floor

No affirmative below-floor test was found for these unversioned paths. A missing file, old unconsumed source, named home with no `.env`, or empty/corrupt destination is **not** positive evidence of pre-F. Do not use any of them to admit an otherwise undated installation either. Use independent stamped config/store evidence (e.g. valid explicit config stamp <33, state schema <25). See [floor spec §12](../research/0.20.0__0.20.1.files.md#12-floor-shapes-at-0200), especially L155–184.

|Datum|Recognizable at F (including dormant inputs)|F source|
|---|---|---|
|Persona and memories|Whole stock template or arbitrary edited UTF-8 Markdown; `MEMORY.md` and `USER.md` under `memories/` use literal `\n§\n` record separator. Prompt sanitation does not rewrite memory.|`v2026.8.3:hermes_cli/default_soul.py:3–76`, `v2026.8.3:tools/memory_tool.py:55–67,223–234`|
|Skills|User bodies, manifest hash/name lines or plain names, version 1 hub lock with `installed` map, JSON `.sync_state` with head and skill records **or** old `.sync_manifest`. User customization, opt-out and name-only baselines are legitimate.|`v2026.8.3:tools/skills_sync.py:57–58,113–139,455–470`, `v2026.8.3:tools/skills_sync_client.py:937–987`|
|Checkpoints|No base, old loose shadow repos/strays, or v2 `store/` containing refs/indexes/project metadata; old data may remain beside initialized store. It is not evidence this installation is too old.|`v2026.8.3:tools/checkpoint_manager.py:14–30,373–438`|
|Profile|Root default, named `profiles/<name>/`, optional metadata with `description,description_auto`, `active_profile` text. Minimal config and missing dotenv allowed. Not `profiles/default`.|`v2026.8.3:hermes_cli/profiles.py:275–291,517–539,812–850,1252–1274`|
|Plugin / Desktop|Old three Achievements files under install tree; no marker in their names. Standalone desktop extensions in selected home's `desktop-plugins/`; build stamps are not format versions.|`v2026.8.3:plugins/hermes-achievements/dashboard/plugin_api.py:146–154`, `v2026.8.3:apps/desktop/electron/main.ts:607,11104–11117`|
|Remaining paths|Native plugin JSON (or arbitrary user bytes); no generic rewrite or positive below-floor marker. Later-only latches, registry names, model layout, `backend_migration.json`, Relay TOML, and post-split marker lists are **not required** at F. Do not invent historical values. For per-file floor shapes of other owners see floor spec L159–168, L173–184.|`v2026.8.3:hermes_cli/profiles.py:44–69,104–142,199–244`, `v2026.8.3:hermes_cli/config.py:1813–1843`|

## 3. Routines

Unless overridden: scope H, no liveness/locks to reproduce, no nondeterministic fields, no safe positive release marker beyond the first possible **Hermes-written** output described. Absence of work is not evidence of version. For every step verify `needed` again against the overlay, including a second pass with byte-identical result. Never reset a missing file just because the current reader has defaults. Specs are named relative to `docs/research/`. Verification method: `git show TAG:PATH` at every tag in data order; compared `ast.dump` of named functions and constants (docstrings elided), reviewed changed definitions and callers using `git diff A B -- PATH`. No Hermes imports or live installation probes.

### home-create-skeleton

- Datum / scope: `.` / each-home. Trigger: An admitted home reaches ordinary home initialization.
- Introduced: 0.20.0. Last carried: 1.0.2. Needed: the trigger is proved and the eligible durable set is incomplete or requires the target’s directory security operation. A clock change alone never qualifies.
- Fresh content and generator: FRESH.md §3, Files and directories. Freeze the original roster and legacy paths before ensuring directories; run this before update writers.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|Ensure private durable directories.|`v2026.8.3:hermes_cli/config.py:867–934`|

1. Test the original inputs and each member’s level before staging. Treat locks as stale; report unknown inputs instead of substituting defaults.
2. Ensure the release's whole skeleton: cron, sessions, logs, logs/curator, memories, pairing, hooks, image_cache, audio_cache and skills (owner ruling D2, 2026-12-16); the runtime directories (logs, logs/curator, image_cache, audio_cache) are created empty, as the release creates them. Respect shared policy and managed provisioning failures. A held home below a subtree ACL grant is excluded from it (D7); an entry whose DACL cannot be read, written or parsed losslessly is reported once as an `acl-grant` notice and never fails or strands the commit (D4; the release only warns, `v0.22.3:hermes_cli/hermes_dir_acl.py:275-310`).
3. Reopen and verify the specified content, mode and any indexes. The output itself is the completion marker, not an installation version. Compare generated times or IDs by format and stability on reread, not by fixture value.

Fixture: with the stated trigger and no output, expect the matching image from FRESH.md §3 (Files and directories) and no second write. Without the trigger expect no creation. This absorbs the FRESH.md §2 inventory entry for `.`. Verify the spans with `git show TAG:hermes_cli/config.py` at the cited generators.

### left-core-preserve-scope

Residual (C55): Evaluate use before stamp or external effects. Carry proved use only. Where stamping destroys the only evidence, withhold that stamp and dependent scope/receipt writes; if inseparable stop the pair. Never mark Labs by absence. See `config-split-use` in PASSES.md §4.

Left for Hermes (H03): Preserve settings, proved `_left_core_used` for threshold rows, placement and disable evidence. Do not mark installation until scope is kept. Startup rechecks use, age, backoff and catalog.

- Datum/trigger: `config.yaml` H, source-build update tail, retried at gateway/agent start. Introduced 0.21.6; last carried 1.0.2. This and the next step share one raw write in Hermes. Evaluate both from the same **pre-write** state: setting installed first must not suppress a still-owed scope conversion.
- Needed: eligible feature is demonstrably in use in this home, not already `_left_core_installed`, feature has toolsets and is not `_left_core_scoped`, and `_predates_split` if applicable. `marked` is a list containing the plugin name after `str` conversion, never a scalar. Unknown external overlay/secret → owe that row, do not import provider code or read process env. An absent plugin **does not** prevent the scope write.
- Algorithm: (1) Select rows in TO registry order; strict raw YAML for write, effective persisted config/own dotenv/legacy gateway configuration only for use predicates. (2) Parse each `platform_toolsets` value with TO's parser; add each `off_platforms` platform if absent, as None. No valid selection and not off → leave; native-on-own → leave. Else compute toolsets carried explicitly or by TO's composites; for each missing noncarried toolset add to `known_plugin_toolsets[platform]` (= off), normalizing just the changed list to sorted unique strings. (3) On replaced toolsets substitute new names in saved selections; add old names to `agent.disabled_toolsets`, propagating pre-existing disable to the new names. Honor `legacy_toolsets` disabled aliases. (4) Mark scoped as sorted unique string union; stamp newly created config as TO does. No generic `plugins.enabled` write. Implementation Z:`hermes_cli/left_core_migration/migrate.py:97–168,172–269,273–326`; use row data verbatim from Z:`hermes_cli/left_core_migration/rows.py:143–335`.

|First|Last|Scope-row delta / source|
|---|---|---|
|0.21.6|0.21.7|Home Assistant: own `HASS_TOKEN`, active configured platform/token, or selected `homeassistant`/`hermes-homeassistant`; `acp,webhook` default off. `v0.21.6:hermes_cli/left_core_migration.py:39–97,189–228`|
|0.22.0|0.22.5|Exclude the own-platform toolset row as evidence of use; not a reason to clear existing mark. `v0.22.0:hermes_cli/left_core_migration.py:39–148,344–379`|
|0.22.6|0.23.0|Add Camofox replacing `browser`, gate on pre-split (stamp 52 or `_left_core_used`). A CDP connection or gateway selection takes precedence; inspect cloud provider then effective CAMOFOX_URL. Stamp when creating config. `v0.22.6:hermes_cli/left_core_migration.py:52–373,792–926`|
|0.23.1|0.23.5|Yuanbao own-platform-only; `hermes` resolves as CLI ∪ API; exclude own platform's implicit sample selection; disabled legacy plugin aliases veto. `v0.23.1:hermes_cli/left_core_migration.py:151–178,636–649,1023–1070`|
|0.23.6|1.0.2|Feishu `feishu_doc,feishu_drive`, independently carried; native on own platform. Derive off set including other moved platforms; preserve disabled aliases. `v0.23.6:hermes_cli/left_core_migration/{rows.py:237–330,migrate.py:77–92,185–233}`|

- Fixtures/markers: HASS_TOKEN with no selected platform lists and no plugin → `known_plugin_toolsets.acp` and `.webhook` each contain `homeassistant`; scoped contains it, installed absent. Already marked installed → do **not** fix a missing scoped mark. A pure Yuanbao own-row mention must not enable an unused platform. `0.21.5__0.21.6.files.md:L28`, `0.21.7__0.22.0.md:L52`, `0.22.4__0.22.5.md:L24`, `0.22.5__0.22.6.files.md:L26`, `0.23.0__0.23.1.files.md:L19,L45`, `0.23.5__0.23.6.files.md:L58`.

- Readers and scoped failures (both left-core routines): `HASS_TOKEN` through the profile-local, non-interpolating tokenizer (`v0.21.6:agent/secret_scope.py:324–348` through 0.23.5; the dotenv grammar uninterpolated from 0.23.6), `${VAR}` literal is use. `terminal.backend or terminal.env_type` is chosen before trimming (`v0.22.5:hermes_cli/left_core_migration.py:174–178`). An empty, comment-only or null config is `{}`. Before 0.22.6 the resolver reads `.env` without repair (`v0.22.5:hermes_cli/env_loader.py:328–342,375–395`); only the unknown launch home's sanitizer strips NULs or rewrites UTF-16, so a home whose `.env` (or the managed `.env`) reads differently with and without that repair is reported and left unconverted. A write that would drop existing mapping settings is refused per row, as `atomic_config_write` does (`v0.21.6:hermes_cli/config.py:2000–2048`); a failed write or unreadable input is reported for its home only, and only this write's stage is dropped (an earlier stage of `config.yaml` is kept; if it cannot be kept the pair rolls back). A first creation whose browser moves cannot be carried exactly is withheld and reported (C52); an unresolved Camofox selection likewise (C55).

### left-core-record-existing-install

Residual (C55): Evaluate use before stamp or external effects. Carry proved use only. Where stamping destroys the only evidence, withhold that stamp and dependent scope/receipt writes; if inseparable stop the pair. Never mark Labs by absence. See `config-split-use` in PASSES.md §4.

Left for Hermes (H04): Keep `memory.provider` and choice metadata, not a generic installed marker. Agent initialization retries supported former builtins under lazy-install policy, backoff and lock.

Left for Hermes (H03): Preserve settings, proved `_left_core_used` for threshold rows, placement and disable evidence. Do not mark installation until scope is kept. Startup rechecks use, age, backoff and catalog.

- Datum/trigger: `config.yaml` H; same sweep, 0.21.6–1.0.2. One predicate/output per registry row (WeCom and callback share one plugin). Mark **only** when TO would consider the plugin installed for good. Not the `plugins/.install-metadata.json` installer receipt. No new plugin tree, grant or marker for a failed download.
- Algorithm: (1) Skip marked `_left_core_installed`, unused or post-split rows. Read inputs scoped as in preceding step. (2) Require `plugins/<id>` directory; apply TO's handling of leftover placed/unfinished copies. In Z a tree owed by either installer counts only with an explicit tree enable/disable. Keep deliberate disable/removal; do not wind back `_default_plugins_installed`. (3) Union ID into raw `_left_core_installed`, sorted unique string list; stamp config if the writer creates it. No toolset marker for empty toolsets. Z:`hermes_cli/left_core_migration/{homes.py:176–214,migrate.py:211–269,273–331}`.

|First|Last|Install/use delta; source at first release|
|---|---|---|
|0.21.6|0.21.6|Home Assistant as above; directory can be disabled. `v0.21.6:hermes_cli/left_core_migration.py:189–228,255–289`|
|0.21.7|0.21.7|Spotify: own `auth.json:providers.spotify` truthy access or refresh token, or `spotify` in a selected list. Not a generic client ID. `v0.21.7:hermes_cli/left_core_migration.py:100–113,200–202,284–299`|
|0.22.0|0.22.4|Langfuse explicitly selected `langfuse` or `observability/langfuse`, effective disabled wins; keys alone insufficient. Narrow Home Assistant as above. `v0.22.0:hermes_cli/left_core_migration.py:125–148,267–299,344–379`|
|0.22.5|0.22.5|Singularity: configured backend/legacy env_type or resolved terminal env; agent-importers: `import-sync.json` is a file (need not parse). `mcp-serve` never inferred. `v0.22.5:hermes_cli/left_core_migration.py:158–191,260–279,393–473`|
|0.22.6|0.23.0|Add Camofox and github-copilot; use selected provider routes/hosts incl. cron; generic GitHub credentials insufficient. `v0.22.6:hermes_cli/left_core_migration.py:52–373,456–519,880–926`|
|0.23.1|0.23.4|Add Yuanbao. `v0.23.1:hermes_cli/left_core_migration.py:151–178,939–946,1023–1070`|
|0.23.5|0.23.5|Directory alone no longer enough for `cache/left-core.placed-<id>`; require explicit selection for an unfinished tree. `v0.23.5:hermes_cli/left_core_migration.py:1137–1184`; `git diff v0.23.4 v0.23.5 -- hermes_cli/left_core_migration.py`|
|0.23.6|0.23.6|Meet, Teams pipeline, DingTalk, WeCom bot/callback, Weixin, QQ Bot, Feishu. Match exact per-platform rules; not any environment key with matching prefix. `v0.23.6:hermes_cli/left_core_migration/{rows.py:143–330,platform_use.py:44–182,migrate.py:185–321}`|
|1.0.0|1.0.2|Google: selected native aliases (exclude shadowing custom routes), native Gemini/Vertex Express endpoint, or usable Google/Gemini key with no higher priority main/OpenRouter/OpenAI route; OpenAI-compatible endpoints do not establish native use. No scope or split-use mark. `v1.0.0:hermes_cli/left_core_migration/{provider_use.py:15–188,homes.py:176–214,migrate.py:211–326}`|

- Completion/fixtures: Spotify token + directory + `_left_core_installed:[z,z]` → `[spotify,z]`, credentials unchanged. Langfuse enabled+disabled → no mark. Missing tree → report installation separately; failed tree without explicit selection stays unmarked. New Hermes-written ID is a lazy lower bound at its row introduction, not proof another row was settled. Absorbs `0.21.6__0.21.7.md:L24`, `0.21.7__0.22.0.md:L42`, `0.22.4__0.22.5.md:L24,L32`, `0.22.5__0.22.6.files.md:L26`, `0.23.0__0.23.1.files.md:L19`, `0.23.5__0.23.6.files.md:L58`, `0.23.6__1.0.0.files.md:L22`.

### plugins-record-settled-defaults

Left for Hermes (H02): Leave unresolved entries unsettled and retain both marker lists and exclusions. Boot rechecks defaults even for a known revision and respects intentional removal.

- H `config.yaml`, update tail / startup. 0.23.2–1.0.2. Distinct from left-core: mark **settled default policy**, not necessarily a currently installed tree. (1) Require TO's allowed fetch policy and a trustworthy TO default entry meeting `default`, tier `official|verified` and actual target OS/version compatibility. Use already-known authoritative catalog inputs only. Unknown policy/catalog/platform → preserve the affected record; no network and no implied consent. (2) Exclude already recorded names per TO. Resolve installed directory by the install row's `catalog.name` or flat `catalog_name` (only when no nested dict) first, else `plugins/<entry.name>`; apply `_settled`, below. (3) Union settled names only into `_default_plugins_installed` (stringify list members, otherwise empty, sort). On creation stamp raw config via target's `_stamp_created`, never materialize defaults. No installer subprocess, metadata for imaginary code or `cache/default-plugins.settled` success for an unperformed fetch. No random/clock fields; installer locks are not proof a tree was settled. Completion = ID in the list. Z:`hermes_cli/default_plugins.py:97–124,127–161,165–224,315–384`. Update-process switches (`HERMES_DISABLE_LAZY_INSTALLS`, `HERMES_BUNDLED_PLUGINS`) are read from the update process for every home (`default_plugins.py:294–308`, `plugin_identity.py:173–177`); its launch home is unknown, so a value bound in ANY home's `.env` (or the process, or the managed `.env`) may be in effect for every home. Act only when every possible value agrees: a veto every possible launch applies denies silently; a veto only some apply, or any possible non-stock bundle selection (not stripped: one space selects), keeps every home owed and reported, nothing recorded. An empty, comment-only or null `config.yaml` is an empty layer; a malformed one keeps the home owed and is reported. A first stamp that cannot be decided (C55 Camofox/CDP, C52 browser moves) is reported with the home. A failed write is reported for its home and phase only; the next phase still runs (`default_plugins.py:329,383–384,442–455`), and only this write's stage is dropped (an earlier stage of the same file is kept).

|First|Last|Delta/source|
|---|---|---|
|0.23.2|0.23.4|Only own list suppresses; missing tree settled if placed marker (deliberate removal). Present tree with no failure stamp counts; with failure stamp require enabled or disabled (catalog, directory or manifest name). `v0.23.2:hermes_cli/default_plugins.py:35–108,121–163`|
|0.23.5|0.23.5|Suppress on **either** installer list, but only union with own list when writing it. Explicit disabled first, then `installing` veto; missing placed tree and explicitly enabled failed tree handled separately. `v0.23.5:hermes_cli/default_plugins.py:103–138,169–186`|
|0.23.6|1.0.2|Exclude platform still shipped by core. Consider both installers' unfinished/placed state, loader's aliases; explicit disable precedes interrupted installer and any enable. `v0.23.6:hermes_cli/default_plugins.py:78–99,125–132,195–220`|

- Fixture: qualifying official default `p`, policy allowed, user-installed `plugins/p/`, no marks → `_default_plugins_installed:[p]`, no tree change. At 0.23.5+ left-core marker already includes `p` → no default mark. A never-installed absent default is not a successful install. Check separately on a copy: no current release marker can be inferred from just a plugin directory. Verified all tags by AST comparison of `_settled`, `_recorded`, `_record`, `_filter_defaults`, `install_defaults`. No stand-alone spec subsection identified.

### plugins-nest-catalog-record

Left for Hermes (H01): Keep the installer record and sidecar without fabricating even an empty catalog mapping. Lookup prefers nested metadata before legacy name or validated pin and handoff, not tree presence.

- Datum/scope: H `plugins/.install-metadata.json` keyed by plugin directory name; on catalog lookup of a home plugin. 0.21.6–1.0.2. This data-only path needs **neither** `.hermes-catalog.json` nor a catalog lookup. It is not plugin extraction, self-clone adoption or an update of the pinned revision.
- Needed: an installed/discovered plugin directly under the home plugins root, its installer-owned record is a mapping, `catalog` is **not** a mapping (even an empty mapping wins), `catalog_name` truthy. No reconstruction from a repo-controlled file. (1) Read installer object strictly; malformed input → report, not replacement with `{}`. (2) Construct `name=str(catalog_name)`, `repo=str(source or '').split('#',1)[0]`, `tier=str(catalog_tier or 'community')`, `pin=sha=str(revision or '').lower()`; intentionally **no** full-SHA test. (3) On the current row only add `catalog` mapping and pop `catalog_name,catalog_tier`. Other records, keys including original revision and source, and plugin tree unchanged. Verify nested equality and old keys gone. No time, no new install date, no shared config markers. Stopped installer lock means no competing writer. `v1.0.2:hermes_cli/plugins_cmd_git.py:38–91`. An existing sidecar the parser rejects (invalid JSON, empty, an integer over the interpreter's digit limit, nesting too deep), that is not a JSON object (array, null), is a directory, a special file (FIFO, or a link to one; never opened) or undecodable bytes is kept as it is and reported for its home only; other homes continue. Only an absent sidecar (or a dangling link) is silent. A record whose plugin entry exists under a name the engine cannot address (e.g. a POSIX backslash) is kept and reported; its addressable siblings are still nested.

|First|Last|Delta/source|
|---|---|---|
|0.21.6|0.23.4|Lexically exact parent `_plugins_dir()` only. `v0.21.6:hermes_cli/plugins_cmd_catalog.py:91–117,142–175`|
|0.23.5|1.0.2|Also accept a parent naming the same canonical directory via `normcase(realpath(...))`, not directory inode equality. `v0.23.5:hermes_cli/plugins_cmd_catalog.py:91–105`; Z:same:108–150,167–201.|

- Fixture: row `{"source":"o/r#tag","revision":"ABC","catalog_name":"n","x":0}` → retain source/revision/x, replace name key with `catalog:{name:n,repo:o/r,tier:community,pin:abc,sha:abc}`. Same row with `catalog:{}` → no change. Sibling manual tree does not create its own record. A nested block can also be from a new install or the earlier sidecar branch (already in 0.21.5), not proof this migration ran. Absorbs `0.21.6__0.21.7.md:L144`, `0.23.2__0.23.3.files.md:L78`, `1.0.1__1.0.2.md:L271`.

### relay-convert-exporters

Damaged input (A02): the release handles “BOM, NUL or undecodable/managed input” as follows: Final pre-reader skips UTF-32, rewrites decodable UTF-16, sanitizes supported lines; read failures return without repair. See `v1.0.2:hermes_cli/env_loader.py:800–855`; the tool applies the target rule: Apply target sanitation and exact binding editor where lossless. Preserve inaccessible file; do not shadow it or delete related keys. Managed-only access is an access error, not proof of corruption. Successful repair leaves no hold; held back: datum only on unresolved input (File and dependent settings).

Left for Hermes (H08): Retain active legacy assignments and absent selector without partial TOML if validation is unavailable. Runtime ignores the flags; only explicit relay migration still validates and converts them. Every eligible home (the exact-key step (1) parse) is reported with `home-layout-relay-convert` (PASSES.md §4), beside `home-layout-relay-selector` (H09) where a selector assignment the writer recognises (Windows: case-folded name) would suppress the selector line. As in the release, `relay-plugins.toml` is looked up only after every `.env` test; a path that cannot be resolved (link loop, denied component) proves no generated file, so it gives no H09 and never fails the release pair.

- H `.env` + `relay-plugins.toml`; post-update. 0.21.4–1.0.2. There are **two** authorizations: table serialization and commenting the old configuration depend on successful target Relay validation; never turn off exporters just to make a local marker converge. No plugin imports by the tool. A missing independent contract for exact target serializer/validator means **owe both writes together**.
- (1) Parse last assignment wins; skip empty/comment/no `=` lines, strip optional `export `, trim key/value and exterior quotes as target. Require recognized nonblank legacy assignments, empty or absent `HERMES_NEMO_RELAY_PLUGINS_TOML`, nonblank true ATIF or ATOF enable (`1,true,yes,on`, casefolded and trimmed). (2) Build `version=1,components=[…]` using defaults: ATIF `agent_name="Hermes Agent"`, `model_name="unknown"`, `filename_template="hermes-atif-{session_id}.json"`, optional `output_directory,agent_version`; ATOF file sink `hermes-atof.jsonl`, append unless explicitly overwrite; output directory optional. (3) Validate before either write; on error leave both old files. (4) Write TOML header/payload then prefix every defined legacy assignment with `# migrated to relay-plugins.toml: `; append quoted **actual home path** selector only if no selector assignment exists, adding missing newline. Blank existing selector is not replaced! Completion: active legacy lines no longer qualify; don't invent a second selector. Fixture invalid payload → byte-identical `.env`; nonempty selector → skip even if legacy flags remain. Absolute path and serializer choice vary; compare parsed TOML, actual selector, untouched unrelated lines. Z:`hermes_cli/relay_plugin_migrate.py:44–76,119–200`.

|First|Last|Delta/source|
|---|---|---|
|0.21.4|0.21.5|Original validator / payload. `v2026.9.21:hermes_cli/relay_plugin_migrate.py:51–80,127–141,160–210`|
|0.21.6|0.21.6|Exact validator not ambient layered config. `v0.21.6:hermes_cli/relay_plugin_migrate.py:125–141`|
|0.21.7|1.0.2|Explicitly disable OTEL (legacy vars never enabled OTLP); retain exact validator. `v0.21.7:hermes_cli/relay_plugin_migrate.py:49–81,128–143`. 1.0.1 truth helper change has same accepted dotenv strings.|

- Absorbs `0.21.5__0.21.6.files.md:L146`, `0.22.0__0.22.2.md:L58`, `0.22.3__0.22.4.md:L70`, `0.22.4__0.22.5.md:L71`. Order after legacy plugin list cleanup; not a license to unlink code or download Relay.

### soul-replace-stock

Fresh branch (FRESH.md §3, Files and directories): Use the corresponding one of the two stock spans below, not a profile creation fixture.

- H `SOUL.md`; home ensure, before session uses persona. Before 0.20.0–1.0.2. Needed for missing SOUL.md or a readable persona exactly matching one of the target legacy templates after CRLF/CR→LF, removing leading BOM, trimming exterior whitespace. For a missing file skip comparison and seed the applicable stock version. (1) Compare complete strings, not words or headings. (2) Write exact target `DEFAULT_SOUL_MD` with no appended newline. Preserve all customized content including a single character added to a scaffold. Reader skips decode/IO errors. (3) Verify target bytes/encoding; no global completion flag. Fixture both historical comment templates → stock; stock + one user sentence → unchanged. Source F:`hermes_cli/config.py:840–857`; Z:`hermes_cli/config.py:511–538` (broken-link replacement is a separate boot recovery).

|First|Last|Delta/source|
|---|---|---|
|0.20.0|0.20.6|Two exact comment-only scaffold inputs; old default output. `v2026.8.3:hermes_cli/default_soul.py:3–76`|
|0.21.0|1.0.2|New directness persona; also recognize previous seeded persona and ASCII `--` installer variant. `v2026.8.31:hermes_cli/default_soul.py:10–90`. String concatenation refactor at 0.21.1 preserves values.|

- Absorbs `0.20.6__0.21.0.files.md:L43`. Never use stock text alone to establish the age of an arbitrary user-written file.

### skills-clean-bundled-provenance

**Inputs (H06).** Installation data: opt-out marker, stock manifest, active and archived names, and any recorded package selection. Release constants: target stock inventory. Machine facts: none beyond the shared writer. `v2026.9.24:tools/skills_sync.py:399` · `v0.21.6:tools/skills_sync.py:434` · `v1.0.2:tools/skills_sync.py:434`. `v2026.8.3:tools/skills_sync.py:918-935` · `v2026.9.7:tools/skills_sync.py:403-414` · `v1.0.2:tools/skills_sync.py:441-453`.

1. Derive names from target discovery over its own tagged skills tree, never the final tag or the user copy. No remote lookup. Essential-only skips full subtraction. Test obsolete manifest key with archived directory: removed through 0.21.5; retained next target. Do not unlink the skill merely for this subtraction. H05 pending: use the target discovery inventory and the manifest after any proved package decisions, before serialization. If Hermes will sync later, project only name removals independent of unperformed renames, suppression, relocation and ownership decisions. Preserve uncertain keys, edits, archives and lock; never claim package installation.

No separate notice applies. Preserve unresolved inputs and report any unsatisfied prerequisite as a scoped error, not a successful write.

Left for Hermes (H05): Preserve unresolved manifest entries, edits, archives and hub lock. Actual stock sync runs independently of boot receipts and optional backfill requires provenance. Essential-only sync cannot certify full cleanup.

- H `skills/.bundled_manifest`, update-tail bundled sync, before 0.20.0–1.0.2. **Only the name-removal pass is data-only**, conditional on a proven complete TO stock-name set. An empty set from a missing checkout is *not* an empty bundle. Source of truth is the package's selected bundle (`HERMES_BUNDLED_SKILLS` override possible, read from the update process for every home, `v1.0.2:hermes_cli/profiles.py:1458–1475`, `update_cmd_maint.py:1076–1088`; the launch home is unknown, so a nonblank value bound in any home's `.env`, the process or the managed `.env` keeps every home's manifest and reports H06; blank is stock, `hermes_constants.py:691–708`); for the stock release derive names at implementation time from the tagged tree and TO's `_discover_bundled_skills`, not from a user's current `skills/` or a newer release. A nonstandard or unidentified package for which the set is not available is owed; do not strip provenance. Never delete a skill directory. Do not mix in installation of optional skills or baseline adoption by content comparison.
- Needed: eligible full sync (no `.no-bundled-skills`), existing parseable manifest, complete authoritative name set, and nonempty `cleaned` below. (1) Strip/skip empty lines; split on first colon, trim name/hash, name-only = empty hash, later duplicates win. (2) `removed = manifest.keys() − bundled_names`; from 0.21.6 subtract `present` = active skill names per `_iter_active_skill_mds()` (frontmatter, directory basename fallback) union direct **directory basenames** in `skills/.archive/`. No timestamp/age test. (3) Remove exactly those keys, write sorted `name:hash\n` lines with TO's empty-output behavior. Completion is no qualifying keys, not absence of manifest. Do not create a manifest just to run cleanup. H05 pending: order after any known rename/classification results and before any optional provenance backfill; external state means report instead of claiming a synthetic full sync. Absorbs `0.21.5__0.21.6.files.md:L79`; core name discovery `v2026.8.3:tools/skills_sync.py:198–240`, Z:`tools/skills_sync.py:162–185`.

|First|Last|Delta/source|
|---|---|---|
|0.20.0|0.20.4|Remove all upstream-absent names regardless of a local copy. Empty output is a newline; temporary-file replacement. `v2026.8.3:tools/skills_sync.py:113–139,166–195,918–935`|
|0.20.5|0.21.0|Same content; preserve existing file mode/owner instead of replacing with mkstemp mode. `v2026.8.19:tools/skills_sync.py:204–226`|
|0.21.1|0.21.5|Empty output is zero bytes, not a newline. Opt-out/essential-only still does not clean. `v2026.9.7:tools/skills_sync.py:112–140,400–411`|
|0.21.6|1.0.2|BOM-aware read, narrowed to names absent from both active and archived trees; old eager deletion would make retained built-ins appear user-authored. `v0.21.6:tools/skills_sync.py:113–134,434–450`; Z:same:439–459.|

- Fixture: stock contains only `keep`; `keep:h\nretired:q\ngone:z\n` and `skills/.archive/retired/`. Through 0.21.5 expect only `keep:h\n`. From 0.21.6 retain `keep:h\nretired:q\n`. Opt-out preserves the original bytes. With no remaining entries compare variant-specific empty serialization. On standard installations target skill-name lists themselves vary by release even when this algorithm is unchanged; derive the input set **at the migration target**, not the variant's first tag. No install level marker.

### skills-import-sync-state

- H `skills/.sync_state` on local sync read; before 0.20.0 through 0.21.5 only; 0.21.6 removes the reader and leaves both paths alone. No network needed. Needed: destination absent (even malformed *present* destination wins), old `.sync_manifest` parses as JSON object. (1) Overlay object on `{head:null,skills:{}}` without coercing present null, extra fields or values. (2) Write JSON sorted keys, indent 2, `ensure_ascii=False`; verify before removing old. Source removal best effort; never delete last copy. Bad JSON/array → no conversion, do not write default. Completion new path exists. Fixture old `{"head":"h","other":3}` → `{"head":"h","skills":{},"other":3}` at new path, old absent. Both paths present → no change. Variant F–0.21.5 `v2026.8.3:tools/skills_sync_client.py:937–1010`; refactor `v2026.9.24:tools/skills_sync_client.py:259–290`. Absorbs `0.20.0__0.20.1.files.md:L99,L181`, `0.21.5__0.21.6.files.md:L77`. Distinguish remote opt-in adoption (§6).

### checkpoints-archive-legacy

Left for Hermes (H16): Leave `store/` absent and original children pending when archival cannot proceed. Any store blocks first-init retry; after partial initialization preserve remaining children for manual recovery.

Fresh branch (FRESH.md §3, Files and directories): Inspect original children before creating any store parents. On a proved initialization ensure the required directories only after archival, even if no legacy child existed. Do not create a store that would suppress a pending retry or fabricate Git content.

- H `checkpoints/`; first init/open only while `store/` **does not exist**. Before 0.20.0–1.0.2. Archival is needed if at least one direct child not named `store`, `.last_prune`, or prefixed `legacy-`. No `HEAD` or repo validity test on source. (1) Snapshot direct children. (2) On first eligible child create `legacy-` + local `strftime('%Y%m%d-%H%M%S')`, `exist_ok=True`; move children individually preserving full trees including strays. On mkdir failure leave originals; per-child move errors do not discard remaining work. No Git init/import or pruning as part of this conversion. (3) Completion = eligible children gone, archive preserved. Fixture `foo/HEAD`, plain `stray`, `.last_prune`, `legacy-old/` → one same-home timestamped directory containing only `foo/HEAD` and `stray`; existing empty `store/` → **nothing moves**. Assert format/content, not clock value. Collision with an existing archive member → do not overwrite blindly; owe if overlay cannot reproduce safely.

|First|Last|Delta/source|
|---|---|---|
|0.20.0|0.21.2|Base selected by process/import home. `v2026.8.3:tools/checkpoint_manager.py:72,373–438`|
|0.21.3|1.0.2|Resolve checkpoint base for routed profile at use; never move another profile's archive. `v2026.9.14:tools/checkpoint_manager.py:33–43,387–401`; Z:`agent/checkpoints/manager.py:535–606`. 0.21.6 iteration refactor does not change stopped-home result.|

- Absorbs `0.20.0__0.20.1.files.md:L169`, `0.21.2__0.21.3.md:L74`, `0.21.5__0.21.6.files.md:L71`, `0.22.0__0.22.2.md:L155`, `0.22.1__0.22.3.files.md:L93`, `0.22.3__0.22.4.md:L208`, `0.22.4__0.22.5.md:L166`, `0.22.5__0.22.6.files.md:L84`.

### checkpoints-refresh-excludes

- H `checkpoints/store/info/exclude`, open initialized checkpoint store. 0.23.0–1.0.2. (1) Require existing `store/HEAD`; target text is `'\n'.join(DEFAULT_EXCLUDES)+'\n'` copied as literal data from `v0.23.0:tools/checkpoint_manager.py:98ff`. (2) If regular existing file reads as same text with UTF-8-sig skip; otherwise write plain UTF-8 and ensure `info/`. IO failure is best effort. Do not edit actual Git worktree ignores. Completion and fixture: `HEAD` + `info/exclude='old\n'` → exact full target list, no merge; missing store → no seeding. No release marker (user can edit). Single variant: `v0.23.0:tools/checkpoint_manager.py:662–673`; Z:`agent/checkpoints/manager.py:590–603,651ff`. Verified by all-tag `DEFAULT_EXCLUDES` and `_write_default_excludes` comparison. No matching independent spec heading found.

### achievements-relocate-snapshot

Left for Hermes (H17): Keep the failed source and corresponding destination absent. Dashboard retries each UTF-8 text copy independently only when its destination is absent. Invalid JSON is not a decode failure.

- H `plugin-data/hermes-achievements/scan_snapshot.json`, dashboard first access. 0.20.4–1.0.2. Apply shared Achievements algorithm below for `scan_snapshot.json` only; no scanning sessions or refreshing snapshot. Source `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–181,214–224`. Absorbs `0.20.3__0.20.4.md:L60`.

### achievements-relocate-checkpoint

Left for Hermes (H17): Keep the failed source and corresponding destination absent. Dashboard retries each UTF-8 text copy independently only when its destination is absent. Invalid JSON is not a decode failure.

- H `plugin-data/hermes-achievements/scan_checkpoint.json`, dashboard first access. 0.20.4–1.0.2. Same algorithm for `scan_checkpoint.json` only. Do not normalize its checkpoint schema, run a rescan or reset progress in the file-copy step. Source `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–185,233–247`. Absorbs `0.20.3__0.20.4.md:L64`.

### achievements-relocate-state

Left for Hermes (H17): Keep the failed source and corresponding destination absent. Dashboard retries each UTF-8 text copy independently only when its destination is absent. Invalid JSON is not a decode failure.

- H `plugin-data/hermes-achievements/state.json`, dashboard first access. 0.20.4–1.0.2. Same algorithm for `state.json` only. Do not synthesize `unlocks:{}`. Source `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–177,188–201`. Absorbs `0.20.3__0.20.4.md:L68`.
- **Algorithm and variants for each of the three independent steps:** (1) Require destination absent and readable same-name file under `plugins/hermes-achievements/`. Existing destination always wins, even if unreadable or malformed. (2) Read **text**, write UTF-8 (universal newline semantics, not JSON round trip); retain old source. Missing/decode failure: leave unchanged. (3) Verify complete text per encoding variant. No stamp, lock, time, randomness, or cross-file dependency. Fixture BOM + `{ "extra":null }\r\n` → equivalent whitespace-preserving LF text on POSIX; BOM retained before 0.21.6, removed from 0.21.6. Invalid *JSON* but valid UTF-8 still copied by Hermes; see §7.

|First|Last|Delta/source|
|---|---|---|
|0.20.4|0.21.5|Read `utf-8`, write `utf-8`. `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164–174`|
|0.21.6|1.0.2|Read `utf-8-sig`, write `utf-8`; check `_data_file` not downstream JSON reader. `git show v0.21.6:plugins/hermes-achievements/dashboard/plugin_api.py`; Z:`plugins/hermes-achievements/dashboard/plugin_api.py:159–173`|

### desktop-lift-profile-plugins

Left for Hermes (D11): Preserve unresolved directories and collision losers at source without invented destinations or provenance. Discovery skips existing names and, from 0.23.4, launched roots. Unified halves require real eligible release material.

Left for Hermes (D10): Keep missing synced preferences absent and existing values intact. The client seeds only missing keys and an empty seed creates no store.

Left for Hermes (D09): Keep renderer today/pending aggregates and existing day keys separate from home metrics. The client preserves modern days and removes the aggregate only after day and metadata readback.

Left for Hermes (D07): Keep the legacy collapsed-workspace array and do not manufacture a modern key. The renderer consults the array only when the new preference is absent.

Left for Hermes (D05): Leave the Desktop journal aggregate, migration key and per-session keys untouched. The client splits an unclaimed aggregate into unexpired entries under remaining quota, protecting existing keys.

Left for Hermes (D02): Leave Desktop secret policy, profile override, headers and encrypted blobs unchanged. The client rewrites only an opted-out, not-yet-migrated store on startup.

Left for Hermes (D01): Leave Desktop v1 data, envelopes, registry, tokens and `importedFrom` untouched. The client imports only a missing userDataKey, merges into the registry and writes tokens before the receipt.

- R `profiles/*/desktop-plugins/` → R `desktop-plugins/`, Desktop root discovery. 0.21.2–1.0.2. (1) Enumerate **actual directory entries** (Node Dirent, not symlinks) in profile roots then child dirs, not just valid active profiles. Only where app root resolves inside installation. From 0.23.4 exclude launched/sandbox-owned profiles; this is a trust boundary, **not** simply “all processes stopped”. (2) If destination exists skip; otherwise rename entire directory, never copy across filesystems, ignore failed rename. (3) Remove now-empty scoped directory; file-only and colliding roots remain. Needed = eligible move or empty source root. Completion fixture: `p/desktop-plugins/a` moves intact, colliding `b` and loose notes stay; no global mark. If duplicate source IDs with no destination and enumeration winner unknowable, owe conflict rather than choosing alphabetically.

|First|Last|Delta/source|
|---|---|---|
|0.21.2|0.23.3|No launched predicate. `v2026.9.11:apps/desktop/electron/desktop-plugins-root.ts:81–136`, `fs-ipc.ts:86–119`; 0.22.6 lock wrapper not a stopped-home data variant.|
|0.23.4|1.0.2|Leave launched profile's whole root alone. `v0.23.4:apps/desktop/electron/desktop-plugins-root.ts:161–216`; Z:same:163–215.|

- Absorbs `0.21.1__0.21.2.md:L68`, `0.23.3__0.23.4.md:L35`, `0.23.4__0.23.5.md:L170`, `1.0.1__1.0.2.md:L287`. Materialized copies are independent, §6.

### setup-adopt-named-profile

Damaged input (H14): the release handles “Eligible hermes-setup directory, no setup role, unreadable or nonmapping metadata” as follows: 0.21.5 loader returns None; writer starts from an empty map, sets role and saves. See `v2026.9.24:hermes_cli/profiles.py:575–584,854–892`; the tool applies the target rule: Preserve original in rollback image. At that target only, reproduce role: setup even for parse failure; keep other keys on valid maps. If save fails do not invent role. Successful repair leaves no hold; held back: datum only on unresolved input (Profile only on write failure).

**Inputs (H14).** Installation data: profile.yaml and roster. Release constants: role. Machine facts: none beyond the shared writer. `v2026.9.24:hermes_cli/setup_profile.py:52` · `v0.21.6:hermes_cli/setup_profile.py:153` · `v1.0.2:hermes_cli/onboarding_run.py:83`. `v2026.9.24:hermes_cli/setup_profile.py:62-77` · `v2026.9.24:hermes_cli/profiles.py:575-584` · `v2026.9.24:hermes_cli/profiles.py:854-889`. If the target cannot resolve the affected input, preserve it and report the scoped H14 error, not a §4 notice.

Left for Hermes (D04): Preserve root `active_profile` and external choice. Startup seeds only missing choices or repairs heuristic `_migrated` selections. Explicit selection wins and does not prove session ownership.

- R `profiles/hermes-setup/profile.yaml`; Desktop onboarding ensure. 0.21.5 only. Needed when none of the profiles returned by TO's `list_profiles(lazy_skill_count=True)` has role `setup` **and** the literal named profile exists. (1) Return existing role owner (first by name) without any write. (2) Only for existing `hermes-setup`, write metadata with `role: setup`, preserving other keys. Do not clone or overwrite guide SOUL, memory or history. Preserve the rollback preimage; the tagged reader returns no map on failure, so recreate `role: setup` using the atomic metadata writer even then. Completion/fixture: `{description:x}` → `{description:x,role:setup}`; if another profile already has role, no change. `v2026.9.24:hermes_cli/setup_profile.py:52–78`, `0.21.4__0.21.5.md:L56`. At 0.21.6 matching name alone is no longer evidence; `.setup-profile.json` is identity. No retrospective adoption of later ordinary same-name profiles.

### setup-latch-returning-user

**Inputs (H15).** Installation data: guide marker, profile roster, recorded launch selection, raw onboarding config and sessions. Unavailable: Desktop launch. Release constants: the tagged rules below. Machine facts: none. `v0.21.7:hermes_cli/setup_profile.py:153` · `v1.0.2:hermes_cli/onboarding_run.py:83` · `v0.21.6:hermes_cli/setup_profile.py:153`. `v0.21.6:agent/onboarding.py:226-253`.

1. Resolve only persisted launch choice or a unique equivalent result; do not use the first directory. Read raw launch config. Coerce nonmaps onboarding and seen to {}, set setup_intro to boolean true only if not already true, atomic target config writer. Test no guide, one session without messages → true; no launch agreement → no mutation. Removed at 0.22.0. The initial `is_seen` gate tests truthiness; the inner writer tests `is True` (`v0.21.7:hermes_cli/setup_profile.py:153–171`).

Preserve undecidable rows and their dependent proof. Report `home-layout-intro-owner` only under PASSES.md §4.

- H launch `config.yaml`; onboarding.state RPC. 0.21.6–0.21.7 only. (1) Skip if setup profile found or latch set. (2) Check any ordinary named profile without `.setup-profile.json`, else if launch `state.db` exists test ≥1 session row (messages **not** required). (3) Only if positive mark `onboarding.seen.setup_intro` through TO's `mark_seen`; no guide creation, chat or reset. Do not treat a fresh empty DB, SOUL or anonymous auth as proof of prior use. Fixture launch home with one zero-message session and no guide → latch; no session and just empty skeleton → unchanged. Variant `v0.21.6:hermes_cli/setup_profile.py` (`git grep -n 'settle_returning_user\|_install_has_history' v0.21.6`); `v0.21.7:hermes_cli/setup_profile.py:146–188`. Cannot guess launch home from machine preference. 0.22.0 ignores latch; don't translate it into `onboarding.run`. Absorbs `0.21.6__0.21.7.md:L143`, `0.21.7__0.22.0.md:L58`.

### install-create-id

**Inputs.** Installation data: root `install_id`. Release constants: dashboard validator and temporary writer (`v2026.8.18:hermes_cli/web_server.py:3337–3377`). Machine facts: OS file semantics and fresh UUID entropy. Preserve read errors and report unavailable identity, not a notice. From 0.21.0 use only `install-publish-identity`.

- Datum / scope: `install_id` / root. Trigger: A dashboard lookup or another supported consumer actually requests installation identity.
- Introduced: 0.20.4. Last carried: 0.20.6. Needed: the trigger is proved and the target reader authorizes minting after a missing or malformed ID, not after a read error. A clock change alone never qualifies.
- Fresh content and generator: FRESH.md §3, Files and directories. Capture historical identity first and publish immediately before state-open, not after room decisions.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.4|0.20.6|Use the dashboard reader and temporary replacement.|`v2026.8.18:hermes_cli/web_server.py:3337–3368`|

1. Test the original inputs and each member’s level before staging. Treat locks as stale; report unknown inputs instead of substituting defaults.
2. Reuse a valid ID. On a proved mint branch publish the target private UUID file and reread it. Do not replace unreadable evidence or use a new ID to establish historical ownership.
3. Reopen and verify the specified content, mode and any indexes. The output itself is the completion marker, not an installation version. Compare generated times or IDs by format and stability on reread, not by fixture value.

Fixture: with the stated trigger and no output, expect the matching image from FRESH.md §3 (Files and directories) and no second write. Without the trigger expect no creation. This absorbs the FRESH.md §2 inventory entry for `install_id`. Verify the spans with `git show TAG:hermes_cli/web_server.py` at the cited generators.

### onboarding-latch-first-install

**Inputs.** Root raw and effective config, live profiles, `.env`, auth stores and messages. Assume no outside marker or other installation. `v0.22.0:hermes_cli/onboarding_run.py:32-67`, `v0.22.0:hermes_cli/install_state.py:92-102,324-479`.

Before settlement, unless effective `onboarding.run` is boolean or the root shows use (raw false, live named profile, non-auto provider, user key, login/manual credential, any message or unreadable evidence), set root `config.yaml` `onboarding.run: true` by raw atomic save, retaining comments. Report the external reservation once; never write it (Q6). Rerun leaves explicit values alone.

|First|Last|Delta|Source|
|---|---|---|---|
|0.22.0|0.22.2|Local Desktop serve; not the gateway starts at 0.22.1, 0.22.3 or 0.22.4.|v0.22.0:hermes_cli/free_tier_bootstrap.py:202-215|
|0.22.5|0.23.5|First accepted local Desktop connection supplies the activity gate; target-specific key catalogue.|v0.22.5:tui_gateway/methods_onboarding.py:108-127|
|0.23.6|1.0.0|Use uninterpolated dotenv bindings.|v0.23.6:agent/secret_scope.py:351-355|
|1.0.1|1.0.2|Stamp newly created config only.|v1.0.2:hermes_cli/onboarding_run.py:77-115|

### welcome-settle-reservation

**Inputs (H30).** Installation data: serve bootstrap context, reservation markers, profile/root Nous records and shared guest projection. Release constants: strict boolean. Machine facts: user home and platform. `v0.22.4:hermes_cli/welcome_trial.py:115` · `v0.22.5:hermes_cli/welcome_trial.py:111` · `v1.0.2:hermes_cli/free_tier_bootstrap.py:234` · `v1.0.2:hermes_cli/welcome_trial.py:142` · `v0.22.0:hermes_cli/welcome_trial.py:115` · `v1.0.2:hermes_cli/welcome_trial.py:152`. `v0.22.0:hermes_cli/install_state.py:145-164` · `v0.22.0:hermes_platform/resolver/known_dirs.py:36` · `v1.0.2:hermes_cli/install_state.py:145-164` · `v1.0.2:hermes_cli/welcome_trial.py:142-156`.

At serve bootstrap from 0.22.0 through 1.0.2, settle before any grandfather check. This slot does not require the Desktop-only gate. Resolve current guest state only from the actual home or an agreeing set of candidates; a qualifying shared guest suffices independently.

Q6: the OS-user marker is external and never read or written offline. Stock: absent; no interrupted reservation to settle. The following describes the release only (`v0.22.0:hermes_cli/install_state.py:145-168,207-217`).

1. Read `trial_reserved` across the target’s marker locations. A missing, unreadable or malformed marker does not itself establish a reservation (`v0.22.0:hermes_cli/install_state.py:164–168`). A guest is a mapping with `auth_method == "anonymous"`. Resolve current Nous state from the profile then the root per provider, testing the shared projection independently (`v0.22.0:hermes_cli/anon_auth.py:46,169–171,188–194,202`, `v0.22.0:hermes_cli/auth.py:826–844`, `v1.0.2:hermes_cli/auth.py:806–824`). Require exactly `{"trial":"reserved"}` at some candidate and `welcome_claim is True` on the current or shared guest. Write `{}` to the primary only. Test a false or absent key, no reservation, and a qualifying shared guest. Do not mint a grant or contact a service.

|First|Last|Delta|Source|
|---|---|---|---|
|0.22.0|1.0.2|Same reservation and strict guest predicate; separate from removed grandfather.|v0.22.0:hermes_cli/welcome_trial.py:115-129|

Absorbs: serve-boot reservation side effect; no separate pair entry identified.

No notice for an absent reservation or an unstamped guest. If selection is unresolved, retain the marker and report a scoped prerequisite error. A primary already containing `{}` is not dirty even when a secondary still has the reservation. A failed settlement prevents the coupled grandfather call (`v0.22.0:hermes_cli/free_tier_bootstrap.py:209–215`).

### welcome-mark-machine

**Inputs (H12).** Installation data: successful local claim and marker. Release constants: marker locations. Machine facts: user home and platform. `v0.22.4:hermes_cli/welcome_trial.py:132` · `v1.0.2:hermes_cli/anon_auth.py:632` · `v0.22.5:hermes_cli/welcome_trial.py:111` · `v1.0.2:hermes_cli/free_tier_bootstrap.py:234`. `v0.22.0:hermes_platform/resolver/known_dirs.py:36` · `v0.22.4:hermes_cli/install_state.py:109-112` · `v0.22.4:hermes_cli/install_state.py:149-161` · `v0.22.4:hermes_cli/welcome_trial.py:136-150`.

H12 is the mandatory success tail of H13. Under Q6 and ruling A, withhold both auth writes and the external marker together; report one determinate withheld claim, not a second marker notice. Release behaviour:

1. Use the root-coordinated OS-user marker resolved by `welcome-settle-reservation`. Require a successful grandfather transition in this invocation; never infer it from a guest flag alone. Write `{}` only to the primary, even over a reservation. A failed H13 causes no H12 write and does not reverse an independently completed H30. Test both outcomes with an existing reservation. From 0.22.5 grandfathering is absent.

|First|Last|Delta|Source|
|---|---|---|---|
|0.22.0|0.22.4|Only as the success tail of grandfathering; no call at next target.|v0.22.0:hermes_cli/welcome_trial.py:132-151|

Absorbs: `0.21.7__0.22.0.md:L28`, `0.22.2__0.22.1.files.md:L80` (coupled to guest claim).

An unchanged primary needs no rewrite. If the release resolves no candidate, it performs no marker write. If a required primary cannot participate, stop before the claim. An unresolved owner stays untouched under `credentials-welcome-owner`; H12 has no separate notice.

### install-publish-identity

**Inputs (H22).** Installation data: physical default root, `install_id`, `.install_id.lock`, and evidence of actual consumer demand. Release constants: validator. Machine facts: platform and random UUID. `v1.0.2:hermes_cli/install_identity.py:55` · `v1.0.2:gateway/platforms/helpers.py:502` · `v2026.9.7:hermes_cli/install_identity.py:66` · `v1.0.2:hermes_cli/install_identity.py:61`. `v2026.8.31:gateway/hosted_rooms.py:282` · `v2026.8.31:hermes_cli/install_identity.py:74-126` · `v2026.9.7:hermes_cli/install_identity.py:66-108` · `v2026.9.14:hermes_cli/install_identity.py:50-84` · `v2026.9.21:hermes_cli/install_identity.py:50-85` · `v0.21.6:hermes_cli/install_identity.py:50-86` · `v1.0.2:hermes_cli/install_identity.py:13-84` · `v1.0.2:gateway/hosted_rooms.py:158-164` · `v1.0.2:gateway/platforms/helpers.py:502-536`.

From 0.21.0 through 1.0.2 this is the sole shared publisher for root `install_id` on demand, in `install-identity` before state and room opens. Use FRESH.md §3, Identity. Freeze any former authority before staging.

1. One physical default root, install_id, not each profile. Demand only, not blanket new IDs. Validate and publish as follows; never treat new identity as old authority. Test absent, uppercase valid, bad UTF-8, BOM and malformed hex. No log salt merely for opening a room: the separate logging helper runs on log demand only.

2. Under staged publication re-read root/install_id as stripped lower-case, match `^[0-9a-f]{32}$`. A valid value is returned even on a read-only root without rewriting. FileNotFound or decodable malformed text → mint once after second read; I/O or Unicode error → unavailable, no overwrite. Use UUID4 hex plus LF and the target private mode. Validate the staged replacement by rereading it; verify the committed result as well: the pass flags `install_id` for the engine's verify-after-publish check (`HomeView.verify_published`), so the commit hashes the published file after its rename and compares it with the staged fingerprint before the operation is acknowledged (a mismatch fails the commit). Other operations are not re-hashed after publish. Failure gives no ephemeral identity; stop authority-dependent work. Preserve lock-file convention `.install_id.lock` (POSIX empty, Windows initial NUL when empty), no stale holder as identity. Compare equality across homes, not generated bytes. Existing matching ID suppresses mint. `v1.0.2:hermes_cli/install_identity.py:23-84`. No unrelated request for `log_hash_salt` (`v1.0.2:gateway/platforms/helpers.py:502-536`).

|First|Last|Delta|Source|
|---|---|---|---|
|0.21.0|0.21.0|UTF-8; explicit sibling tempfile, flush, fsync, replace, sync directory and reread.|v2026.8.31:hermes_cli/install_identity.py:74-126|
|0.21.1|0.21.2|Separate read result and mint permission; same publication invariant.|v2026.9.7:hermes_cli/install_identity.py:66-108|
|0.21.3|0.21.3|Atomic text helper, secure mode and directory sync.|v2026.9.14:hermes_cli/install_identity.py:61-84|
|0.21.4|0.21.5|Use Hermes directory creation policy.|v2026.9.21:hermes_cli/install_identity.py:61-85|
|0.21.6|1.0.2|Read UTF-8-sig, also on reread.|v0.21.6:hermes_cli/install_identity.py:50-86|

Shared publisher evidence: Use the shared reader and recheck under the publication locks. Hosted bindings can now request identity (`v2026.8.31:tui_gateway/hosted_room_service.py:161`). `v2026.8.31:hermes_cli/install_identity.py:74–127`.

Shared publisher evidence: Use `_read_existing` before and under publication locks. Mint only on a missing or malformed ID, never on a read error. `v2026.9.7:hermes_cli/install_identity.py:66–110`.

Shared publisher evidence: Use atomic text replacement with directory sync. `v2026.9.14:hermes_cli/install_identity.py:50–83`.

Absorbs: identity prerequisite of `0.22.5__0.22.6.stores.md:L73`; earlier identity calls are demand-only.

No notice for a nondemanded ID. Report unavailable identity as a dependency error and preserve unmatched historical rooms under G13. Do not equate lock-file presence with a live holder.

### models-create-root

- Datum / scope: `models/` / root. Trigger: the `models_dir().mkdir(parents=True, exist_ok=True)` of an enabled local runtime's start (`local_runtime.enabled` of the starting home). An unforced start reaches it only after `staged_models()` found a servable model in that directory (`v2026.9.7:hermes_cli/local_runtime/bootstrap.py:79–81,188–190,233–235`; `v0.21.6` same file `:136–138,419,455`; `v1.0.2` `:137–139,427,463`), so the directory exists there already: a **formal no-op**, nothing is created offline. A forced start is a request of the Local Models pane or the CLI, not a start of the data.
- Introduced: 0.21.1. Last carried: 1.0.2. Needed: never (the routine has no offline work). The directories adoption needs (`models/`, `models/assets/`, 0.21.6..) are made by `models-adopt-profile-ggufs` with `mkdir(parents=True, exist_ok=True)` inside its per-file try, before the rename (`v0.21.6:hermes_cli/local_runtime/bootstrap.py:109–130`); they belong to that datum, not to this one.
- Fresh content and generator: FRESH.md §3, Files and directories (the mode `models-adopt-profile-ggufs` gives a directory it makes).

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.1|1.0.2|Ensure the model directory on actual use: reached only with a staged model in it (formal no-op).|`v2026.9.7:hermes_cli/local_runtime/bootstrap.py:181–234`|

1. Test the original inputs and each member’s level before staging. Treat locks as stale; report unknown inputs instead of substituting defaults.
2. Create nothing: enabling the runtime alone is not enough, and a start with nothing staged returns before the mkdir. Never download or generate a preset (`v1.0.2:hermes_cli/local_runtime/bootstrap.py:114–121,422–427,462–463`).
3. Nothing to verify: no output of this routine exists.

Fixture: an enabled runtime with no `models/` and nothing to adopt: no creation, the step is skipped. An enabled runtime with an adoptable profile GGUF: `models/` (and `models/assets/` when an asset moves) are created by `models-adopt-profile-ggufs`. Without the trigger expect no creation. This absorbs the FRESH.md §2 inventory entry for `models/`. Verify the spans with `git show TAG:hermes_cli/local_runtime/bootstrap.py` at the cited generators.

### models-adopt-profile-ggufs

Left for Hermes (H10): Keep old files and identity on collision or cross-device failure. Never overwrite shared namesakes. Enabled startup retries sorted adoption before checking staged models.

- R `models/` and `models/assets/`; startup of **enabled** local runtime. 0.21.6–1.0.2. (1) In sorted named profiles skip dot-prefixed names, missing old models directory or missing `named_profile_has_identity`. Don't use a stricter deletion/name filter than this caller. (2) Visit old `models/` then `models/assets/`, sorted direct `*.gguf` only (not recursive; no completeness test). Rename by basename to corresponding shared directory iff destination absent. Never overwrite, download, hash for equivalence, or fall back to copy on EXDEV. Errors leave source. (3) Best-effort rmdir empty old assets then old models. Needed is an eligible same-device move or removable empty directory. Fixture profiles a,b with same basename: a wins by sort; b's stays; loose sidecars stay. No durable level mark. Compare bytes even for split parts. Never guess launch policy if not recoverable. `v0.21.6:hermes_cli/local_runtime/bootstrap.py:92–133,402–419`, `hermes_constants.py:318–327`; 0.21.7 type annotation only. Absorbs `0.21.5__0.21.6.files.md:L55`.

### skills-create-index

- Datum / scope: `.skills_prompt_snapshot.json` / each-home. Trigger: none offline (F2=A); a prompt build writes it.
- Introduced: 0.20.0. Last carried: 1.0.2. Needed: never. The target snapshot reader rejects a missing, invalid, wrong-version or stale snapshot and rebuilds it (`v2026.8.3:agent/prompt_builder.py:1415–1433`, `v1.0.2:agent/prompt_builder.py:1130–1141`). The version table below is kept as upstream fact (the reader each target applies), not as a write the tool performs.
- Fresh content and generator: none in the tool; FRESH.md §3 (Files and directories, Skills) describes what upstream writes on a real prompt build.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.21.4|Use snapshot version 2.|`v2026.8.3:agent/prompt_builder.py:1352–1447`|
|0.21.5|0.21.5|Use snapshot version 3.|`v2026.9.24:agent/prompt_builder.py:1122`|
|0.21.6|0.22.5|Use snapshot version 4.|`v0.21.6:agent/prompt_builder.py:1211`|
|0.22.6|1.0.2|Use snapshot version 5.|`v0.22.6:agent/prompt_builder.py:1082`|

Fixture: an absent, malformed or stale snapshot stays exactly as it is at every target; no creation, rewrite or deletion. This absorbs the FRESH.md §2 inventory entry for `.skills_prompt_snapshot.json` as a no-write slot. Verify the reader spans with `git show TAG:agent/prompt_builder.py` at the cited lines.

### bootstrap-record-result

- Datum / scope: `installs/<key>/bootstrap/<profile>.json` / root. Trigger: Installation bootstrap has produced actual results for the resolved installation and profile.
- Introduced: 0.21.6. Last carried: 1.0.2. Needed: the trigger is proved and a genuine bootstrap or retry produced an unpublished identity or result. Resolve the profile name or `default` via the installation record selector and preserve failed-step evidence (`v1.0.2:hermes_cli/boot_bootstrap.py:128–180`). A clock change alone never qualifies.
- Fresh content and generator: FRESH.md §3, Files and directories. Run last, after `gateway-create-directory` (`skills-create-index` performs no offline write, so nothing waits on it), and attest only work actually completed.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.6|1.0.2|Write the keyed bootstrap result.|`v0.21.6:hermes_cli/boot_bootstrap.py:105–134`|

1. Test the original inputs and each member’s level before staging. Treat locks as stale; report unknown inputs instead of substituting defaults.
2. Enumerate admitted installation/profile pairs. Select the key using `install_state_dir(project_root)` and the filename using `get_active_profile_name() or "default"` in the bound profile, not the upgrader process (`v0.21.6:hermes_cli/boot_bootstrap.py:105–112`). Persist the real identity and results only inside the root. Never impersonate a successful application bootstrap or close a pending retry.
3. Reopen and verify the specified content, mode and any indexes. The output itself is the completion marker, not an installation version. Compare generated times or IDs by format and stability on reread, not by fixture value.

Fixture: with the stated trigger and no output, expect the matching image from FRESH.md §3 (Files and directories) and no second write. Without the trigger expect no creation. This absorbs the FRESH.md §2 inventory entry for `installs/<key>/bootstrap/<profile>.json`. Verify the spans with `git show TAG:hermes_cli/boot_bootstrap.py` at the cited generators.

## 4. Order within the area

0. Freeze the original roster before `home-create-skeleton`.
1. Source build/update retries: `left-core-preserve-scope`, `left-core-record-existing-install` (same preimage, registry order). Catalog lookup on already-installed plugins: `plugins-nest-catalog-record` where invoked. H05 pending. With an authoritative target name inventory and proved package decisions, run only the independent subtraction: `skills-clean-bundled-provenance` on the active home then the applicable profile sweep. `v1.0.2:hermes_cli/{source_build.py:297–310,left_core_migration/migrate.py:273–326,515–549,update_cmd_maint.py:1290–1300}`.
2. Config pass (coordinate original stamp with config catalogue): config-owned `config-rung-38`, `config-rung-41`, config-owned split-use helper (first stamp, 52/55); from 1.0.1 apply successful deferred effects before YAML commit. Then `plugins-record-settled-defaults`, then post-update notices including `relay-convert-exporters` after dotenv handling. `v1.0.2:hermes_cli/{config_migrations.py:560,607–635,update_cmd_maint.py:1196–1204,1300–1320,relay_plugin_migrate.py:232}`.
3. Independent home/store starts: `soul-replace-stock`; historic `skills-import-sync-state`; `checkpoints-archive-legacy` before `checkpoints-refresh-excludes`. Dashboard: `achievements-relocate-snapshot`, `achievements-relocate-checkpoint`, `achievements-relocate-state` (actual calls on access; this is a valid linearization, not a mandatory cross-file barrier).
4. Desktop: `desktop-lift-profile-plugins`; historic `setup-adopt-named-profile`, `setup-latch-returning-user` belong at their respective onboarding/guest starts. Before state opens run `install-create-id` through 0.20.6 or `install-publish-identity` thereafter on a proved lookup. After auth and state opens, run `onboarding-latch-first-install` where carried, then `welcome-settle-reservation`, then the credentials grandfather check where carried, then `welcome-mark-machine` only on success. Enabled runtime: `models-create-root` then `models-adopt-profile-ggufs` **before** preset generation. Separate surfaces do not have a global Hermes scheduler ordering.
5. `skills-create-index` performs no offline write (F2=A). After `gateway-create-directory` run `bootstrap-record-result` only for real results.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|setup-latch-returning-user|state-schema existing sessions; config launch home|Read known profile roster and existing S after base if present; never create S to count rows. `v0.21.7:hermes_cli/setup_profile.py:146–188`.|
|left-core-preserve-scope, left-core-record-existing-install|config; credentials (.env/auth/platform secrets); cron provider selection on relevant rows|After original split-use evidence; evaluate both from same pre-write view before recording installed. Preserve profile-local cron and OAuth evidence. `v0.22.6:hermes_cli/left_core_migration.py:456–519,880–926`; `v1.0.2:hermes_cli/left_core_migration/migrate.py:211–326`.|
|plugins-record-settled-defaults|config lists + home-layout plugin migration/placement state|After known candidate inventory; don't convert catalog outage to positive install. Read both installer lists at targets that check both. `v0.23.5:hermes_cli/default_plugins.py:103–138,169–186`.|
|relay-convert-exporters|credentials dotenv|After dotenv preparation; only comment old bindings after successful compatible TOML validation. `v2026.9.21:hermes_cli/relay_plugin_migrate.py:160–210`.|

## 5. Membership table

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|left-core-preserve-scope|||||||||||||0.21.6|0.21.6|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.6|0.22.6|0.22.6|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|0.23.6|0.23.6|0.23.6|
|left-core-record-existing-install|||||||||||||0.21.6|0.21.7|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.5|0.22.6|0.22.6|0.22.6|0.23.1|0.23.1|0.23.1|0.23.1|0.23.5|0.23.6|1.0.0|1.0.0|1.0.0|
|relay-convert-exporters|||||||||||0.21.4|0.21.4|0.21.6|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|0.21.7|
|soul-replace-stock|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|
|skills-import-sync-state|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|||||||||||||||||||||
|checkpoints-archive-legacy|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|
|checkpoints-refresh-excludes|||||||||||||||||||||||0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|
|achievements-relocate-snapshot||||0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|achievements-relocate-checkpoint||||0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|achievements-relocate-state||||0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.20.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|desktop-lift-profile-plugins|||||||||0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|
|setup-adopt-named-profile||||||||||||0.21.5|||||||||||||||||||||
|setup-latch-returning-user|||||||||||||0.21.6|0.21.6|||||||||||||||||||
|models-adopt-profile-ggufs|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|plugins-record-settled-defaults|||||||||||||||||||||||||0.23.2|0.23.2|0.23.2|0.23.5|0.23.6|0.23.6|0.23.6|0.23.6|
|plugins-nest-catalog-record|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.23.5|0.23.5|0.23.5|0.23.5|0.23.5|
|skills-clean-bundled-provenance|0.20.0|0.20.0|0.20.0|0.20.0|0.20.5|0.20.5|0.20.5|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|home-create-skeleton|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|install-create-id||||0.20.4|0.20.4|0.20.4|||||||||||||||||||||||||||
|onboarding-latch-first-install|||||||||||||||0.22.0|0.22.0||||0.22.5|0.22.5|0.22.5|0.22.5|0.22.5|0.22.5|0.22.5|0.22.5|0.22.5|0.23.6|0.23.6|1.0.1|1.0.1|
|welcome-settle-reservation|||||||||||||||0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|0.22.0|
|welcome-mark-machine|||||||||||||||0.22.0|0.22.0|0.22.0|0.22.0|0.22.0||||||||||||||
|install-publish-identity|||||||0.21.0|0.21.1|0.21.1|0.21.3|0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|models-create-root||||||||0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|
|skills-create-index|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.5|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|bootstrap-record-result|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|

## 6. Left to Hermes

|Verdict / class|What TO does, acceptance at 1.0.2, consequence if not run / owed message|
|---|---|
|pull in · dropped reader|`skills-import-sync-state`: Z no longer reads/renames old local state; new plugin/server cannot be assumed to recover it. Last code `v2026.9.24:tools/skills_sync_client.py:259–290`. No Z consumer of either filename (`git grep -nF .sync_manifest v1.0.2 -- '*.py'`).|
|pull in · dropped adoption|`setup-adopt-named-profile`: 0.21.6 ignores old same-name trigger; Z need not preserve this discovery behavior. `v2026.9.24:hermes_cli/setup_profile.py:62–78`.|
|pull in · dropped latch|`setup-latch-returning-user`: guide state no longer interpreted in 0.22.0; Z has no such writer. Not needed for later config, but the two intermediate migrations owe the old write. `v0.21.7:hermes_cli/setup_profile.py:153–188`. See `home-layout-intro-owner`.|
|pull in · dropped guest claim|`nous-grandfather-welcome-guest`: missing-key guest no longer handled by this branch after 0.22.4. `git diff v0.22.4 v0.22.5 -- hermes_cli/welcome_trial.py`; absence of network doesn't justify fabricating a claim. See `credentials-welcome-owner`.|
|pull in · narrowed cleanup|`skills-clean-bundled-provenance`: Z no longer removes discontinued names when an active or archived copy survives. Run the older rule only when TO's authoritative bundle names are known and the datum is not from a later era. Otherwise preserve the manifest and leave H05 pending without claiming sync. `v0.21.6:tools/skills_sync.py:434–450`.|
|leave · catalog and defaults|`_adopt_legacy_sidecar` needs actual catalog name/repo, `pinned is True`, matching lowercased sidecar SHA, expected normalized repo. Archived holographic handoff additionally needs the successor entry since 0.21.7. An untrusted in-tree `.hermes-catalog.json` by itself is never authority for a verified plugin. Z:`hermes_cli/plugins_cmd_catalog.py:128–166`. Unknown default catalog/platform → no inferred completion, not `_default_plugins_installed`. Z:`hermes_cli/default_plugins.py:97–124`. Missing code may impair specific feature, not local record normalization.|
|leave · usage views and genuine use|`skills/.usage.json`: `get_record` returns a new/default-enriched **in-memory** mapping; no write on read. The usual mutator loads the existing map and invokes its mutator on the existing record or a fresh record. It does **not** universally save `get_record`'s defaults. Do not iterate every key assigning created_at/curator ownership, simulate a use event or bump clocks. F:`tools/skill_usage.py:705–764`; Z:`tools/skill_usage.py:350–375,405–450`; qualifies `1.0.1__1.0.2.md:L281`.|
|leave · opt-in profile rename|Checkpoint project identity rebinding is an explicit old→new profile rename/migrate operation, not evidence that similar-looking workdirs shared a former owner. Z:`agent/checkpoints/manager_profile_rename.py:79`, `hermes_cli/profile_identity.py:173–194`. No upgrade-time rename inferred.|
|leave · plugin installation|In-use split feature with no eligible installation: Apply row-specific disabled/removal and Labs policy; do not suggest automatic reinstallation of deliberate uninstall. Present but disabled: report still disabled. Z:`hermes_cli/left_core_migration/migrate.py:273–331`. Without it feature can be unavailable; data steps still work.|
|leave · memory provider|Z:`hermes_cli/memory_provider_migration.py:46,247–310,355–395`. Hindsight, Honcho, Mem0, Supermemory, OpenViking, RetainDB, ByteRover, holographic are catalog candidates; never upload history or imply an enable succeeded. Data-only install record for existing memory plugin is **not** a generic `_left_core_installed` row.|
|leave · release files|Name-only baselines and official optional provenance require actual bundled trees and hashes, not guessed ownership. At 0.21.6 cleanup narrows: retain removed-stock names still active/archived, skip cleanup on essential-only sync. Z still syncs, not identical to old eager cleanup. Never delete user skill because its name left a bundle. `v2026.9.24:tools/skills_sync.py:399–412`, `v0.21.6:tools/skills_sync.py:434–450`, Z:`tools/skills_sync.py:298–385`, `tools/skills_sync_optional.py:193–231`.|
|leave · external sync|F:`tools/skills_sync_client.py:1542–1577`, `v2026.9.24:tools/skills_sync_client.py:195–207`. Only enabled, curation-eligible, not already enabled; never disable by omission or infer opt-ins from `.sync_state`. Reader dropped at 0.21.6; Z cannot finish old pull, but local state import has no network dependency. See `home-layout-cloud-skills`.|
|leave · validator|Required when exact validator/component defaults cannot be reproduced. Z accepts old `.env` via `hermes_cli/relay_plugin_migrate.py:147–200` but legacy plugin runtime no longer reads it. See `home-layout-relay-selector`.|
|leave · host hardware|`runtimes/llamacpp/presets.ini` depends on hardware budget, platform, capabilities, resident models and actual filesystem paths. Z:`hermes_cli/local_runtime/{bootstrap.py:146,236–291,presets.py:366–410}`; `v0.22.2:hermes_cli/local_runtime/bootstrap.py:234–258`. Don't assume the inspection host will serve the models.|
|leave · Desktop external state|Actual active-profile migration reads R `active_profile` but writes outside R; preserve explicit choices, repair only heuristic `_migrated:true` choices. Z:`apps/desktop/electron/profile-migration.ts:66–81,168–209,237ff`; `0.20.0__0.20.1.files.md:L44`, `0.21.4__0.21.5.md:L63`, `0.21.7__0.22.0.md:L54`. External storage may be the only source for import into a new in-home registry. Consumer behavior across every retired renderer format UNKNOWN. Yes: `v1.0.2:apps/desktop/src/store/layout.ts:186–208` reads the old string array only absent a modern key; `v1.0.2:apps/desktop/src/store/keep-awake.ts:27–45,67–72` accepts an old boolean; `v1.0.2:apps/desktop/src/store/desktop-metrics.ts:837–875` accepts legacy `today`/`pending`, preserves existing days and only clears the old blob after day/meta readback. None supplies input to a home schema step. First-contact preference seeding is client-driven even when the destination is inside the home (`v1.0.2:hermes_cli/ui_preferences.py:302–346`). External v1 Desktop connections and attributable credential envelopes require the real client/keychain; retain the old file (`v2026.8.16:apps/desktop/electron/connection-registry.ts:610ff`; `v1.0.2:apps/desktop/electron/gateway-connections-store.ts:790–825`). Spec: `0.20.1__0.20.2.files.md:L42`. See `home-layout-desktop-secret`, `home-layout-desktop-drafts`.|
|leave · installed release files|Moving original profile folders does not synthesize release materialization metadata. Z:`apps/desktop/electron/desktop-plugins-root.ts:215ff`; `0.21.1__0.21.2.md:L217`. Without this some extensions are not available.|
|pull in · machine marker|Use `welcome-settle-reservation` and the successful `welcome-mark-machine` tail (`v0.22.0:hermes_cli/welcome_trial.py:132–152`). Z no longer grandfathers.|
|leave · normal use / provisioning|User-authored memory, skills, plans, instructions, channel history, exports, backups: neither missing directories nor an export allowlist authorizes seeding or moving content. Built-in memory reader still consumes floor text at Z:`tools/memory_tool.py` (`git grep -nF § v1.0.2 -- tools/memory_tool.py`). Z:`hermes_cli/profiles.py:270–278`. No later step depends on reseeding.|
|leave · operator action|Profile delete/rename creates/takes down tombstones; no scanning filesystem to *synthesize* a deletion from a missing profile. Z:`hermes_constants.py:447–526`. Preserve tombstones; resurrecting invalid profile directories would misroute writes.|
|leave · recovery/in-flight|Host `<OS-user lock dir>/host-<role>.json` plus token/locks are process rendezvous, **not install identity**. This is not a normal `state/` file in a profile: `host_state_dir()` delegates to `_get_lock_dir`, honoring `HERMES_GATEWAY_LOCK_DIR`, else an OS-user XDG state directory. Even if redirected into the supplied home, the role record remains runtime. Z:`gateway/host_rendezvous.py:164–169`, `gateway/status.py:320–338`. `bootEpoch` added 0.22.2, optional missing→empty on parse; new publisher writes its own epoch. Do not add investigator's boot time to an old record. `v0.22.2:gateway/host_rendezvous.py:120,151,247–306`; Z:same:122,153,218–229,249–308,637. No conversion depends on republishing dead roles.|
|pull in · installation identity; leave log salt|`install-create-id` through 0.20.6 or `install-publish-identity` from 0.21.0 generates `install_id` when identity is requested, not converted from another persistent representation. Retain valid ID; never align a cloned home with researcher host. Z:`hermes_cli/install_identity.py:55–85`. Same caution for `log_hash_salt`, Z:`gateway/platforms/helpers.py:502`. Spec: `0.22.1__0.22.3.files.md:L100`, `0.22.3__0.22.4.md:L77`, `0.22.4__0.22.5.md:L118`.|
|leave · receipts/recovery|`logs/update_receipts/`: root plus profile fallback for historical receipts, legacy kind accepted; do not replay an update, copy historical receipts into R, finalize pending fleet restarts or infer successful PM operations. Z:`hermes_cli/update_receipt.py:234–261,1131–1159,1222–1253`. No data routine requires a fabricated success.|
|leave · opt-in / sensitive backups|`backend_migration.json` plus `backend_migration/`: only actual `gateway migrate --backends --apply` and recovery/rollback may advance this manifest, not an ordinary upgrade. Z:`hermes_cli/backend_migration_marker.py:3–20`, `hermes_cli/gateway_migrate_backends_apply.py:229`. No backend launch or backup conversion.|
|leave · retention|Archive/checkpoint GC, `clear-legacy`, skill backup pruning, receipt rotation are not conversions. Z:`agent/checkpoints/maintenance.py:590`, `hermes_cli/update_receipt.py:1131`, `agent/curator_backup.py:142`. Old archives accepted; leaving a history file does not prevent §3.|
|leave · derived/runtime|§1 runtime families: leave process registries, caches, locks, virtualenvs, checkouts, package runtimes, logs and build proofs alone. Host-owned `portal-recovery/`, `lost+found/` explicitly excluded at Z:`hermes_cli/home_data_layout.py:10–25`. No step loads or executes contents.|

|Class|Final reader, oldest shape and dependencies|Verdict|
|---|---|---|
|optional skill artifact|Operator-invoked script writes `prefill.json` and may reference it in config. Preserve unchanged; do not execute the script, reset config or remove the file. Same optional workflow survives. No §3 routine needs its contents. `v1.0.2:optional-skills/security/godmode/scripts/auto_jailbreak.py:417–420,664–673,723–743`.|leave|
|Telephony state|The final reader still loads a JSON object and supplies a missing version in memory. Persisting happens on a separate skill operation. Preserve valid, malformed and absent artifacts alike; do not generate default state or place a call. `v1.0.2:optional-skills/productivity/telephony/scripts/telephony.py:148–167,341–346`.|leave|
|Runtime: Meet process pointer|`workspace/meetings/.active.json` identifies a process, not a credential. No home step or bot launch; final extracted reader compatibility UNKNOWN. `v2026.8.3:plugins/google_meet/process_manager.py:4,28–44`; `v0.22.0` same `:22–32`. See `home-layout-meet-pointer`.|leave|

The only user-facing notices for this area are `home-layout-desktop-secret`, `home-layout-relay-convert`, `home-layout-relay-selector`, `home-layout-meet-pointer`, `home-layout-desktop-drafts`, `home-layout-cloud-skills`, `home-layout-intro-owner` (PASSES.md §4). Apply the listed predicates, not mere file presence.

## 7. Capabilities and engine gaps

- No DDL, FTS, JSON SQL functions or writable_schema. Guest/latch checks need only engine `store_reader` on **existing** session stores; never create one to count rows. Auth source/shared projection belongs in one transaction.
- `HomeView` lacks lstat/is_symlink, readlink, original directory enumeration order, st_dev, empty-directory create, external-client trust classification, portable installation-visible absolute path, and a cross-home rename. `move` is intra-view: a root-relative source under `profiles/...` can denote the same object as another staged HomeView. Need guaranteed alias handling (including cross-device refusal) and directory moves/empty cleanup. See `engine/api.py:28–112`. Never bypass staging with filesystem subprocesses.
- `write_text` preserves BOM/newline; target Achievements and SOUL can deliberately remove BOM/normalize newline. `write_bytes` can encode correct output, but a newly created malformed JSON copied **as text** fails engine parse checks; `copy` exempts only verbatim copies. Don't erase an unreadable original to pass verification. From 1.0.1 the successful rung’s deferred file effects run before `commit_migration` (`v1.0.1:hermes_cli/config.py:1220–1226`); marks must not suppress their own scope conversion.
- Step.datum names one path; shared-auth publication, cross-profile roster, split env/TOML and relocations involve several. Need per-member level checks and access to original evidence; no blanket installation version marker. `Notice.applies` sees one home only; launch identity, host hardware, external userData, plugin validator and cross-home conflict may require `ctx.owe` or explicit operator input. `DESIGN.md:259–305,316–331`.

## 8. Unknowns

- Exhaustiveness of dynamic path constructors, external/optional plugin outputs and first/last **writer** release for all opaque and indirect path families is UNKNOWN. Anchor hits include readers and are not proof a path was written there; helper evidence is given separately. In particular historical per-client imports to the in-home connection/token/UI stores cannot be decided solely by finding those paths.
- Exact old bundled skill baseline hashes, release asset comparison, remote manifest contents, memory provider behavior after extraction and Relay validator/serializer results without the matching dependencies are UNKNOWN. Do not retire a legacy input on an unverified external result.
- Local Desktop launch context, one true auth source when multiple competing effective grants are plausible, managed/external dotenv and hardware facts, Electron enumeration winner, and launched-profile trust when external registry is unavailable are UNKNOWN without affirmative evidence. Preserve affected data and apply only PASSES.md §4 predicates. See the [target Machine facts and stock defaults](MACHINE-FACTS.md).
- The registry row table establishes introduction and writer boundaries, not that every effective-use predicate across all intermediate tags is identical. In particular per-provider alias/route subvariants and all changes to unfinished-install handling require further differential verification. Do not treat a broad registry span as license to apply Z's eligibility at earlier targets.
- On broken/cyclic persona symlinks, archive destination collisions, nonportable permissions, already malformed JSON or pre-v2 layouts whose archive move fails: preserve originals and report rather than inferring the target host's error outcome. Exhaustive spec-absorption and membership for conversions outside the identified producers are UNKNOWN.
