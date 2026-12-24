# Target-release conversion passes

## 1. Pass list

Normative input: the ten **current** catalogue membership tables (§5), not historical ORDER.md IDs. Slot presence describes TO code, not permission to run it. Test each real datum/member against its own later-level evidence, then each slot against its own predicate. A missing datum is required if the target creates it during update, boot, surface startup or a supported dependent open. Apply FRESH.md §§1–3. Absence alone does not enable a feature or imply a user action. A pass has one overlay owner and publishes at most one final image per changed datum; internal SQLite commits/savepoints and intermediate logical text saves are not commits to the live installation. See DESIGN.md §1 rule 6, §5 rules 8–9 and `engine/api.py:189–211,237–267`. Keep parsed target content and significant key order; use the tagged writer in WRITERS.md even when it discards user layout. Apply file modes to staged **inodes**, never to live originals.

Read this list together with the linked §3 entries: their variant-specific inputs, outputs, guards, external input policy and completion tests are part of each pass contract. For a single slot retain its original file/row plus that variant’s working state. For a group retain all first-add flags, original stamp and current staged rows until the entire group finishes. Ordinary passes finish when the single tagged traversal/initializer returns and its eligible output predicates hold. No commit for an unchanged image. For families, finish **each eligible member**, not just the first; missing evidence is owed, not successful conversion. Use installation data, the target’s tagged constants and the conversion-time machine facts it actually reads on the installation host. Do not substitute ambient launch settings, another machine’s facts or historical guesses. No network, servers, keychains, peers, notifier/worker claims or model calls. Multiple files participate only if each path and level can be admitted to the same engine transaction: preflight all, stage all, verify all, commit or recover as one migration. Otherwise leave all dependent writes owed. The OS-user marker for `welcome-guest` is external and excluded (Q6, §6). Administrator files outside the home (`/etc/hermes` or `$HERMES_MANAGED_DIR` under tagged resolution) are read-only inputs through `Machine.managed_input`; do not copy their contents into user data, logs, or reports. Where a tagged table rebuild discards undeclared columns, indexes, constraints or triggers, preserve exactly its declared projection; those objects disappear silently, not as a separate warning. This does not bypass a weaker opener’s otherwise applicable observer hold. Enumerate missing eligible destinations as well as existing files. Complete each required empty initializer, including parents, persistent headers, modes, seed rows and settlement; a touched path is not a completed store. Freeze the... [truncated]

**Offline trigger classes** ([PASS-BRIEF](../PASS-BRIEF.md#rulings-that-apply-to-every-pass), decided 2026-12-12): (a) START — reproduce a reached boot/open/sweep under the target's persisted enable, owner and other startup guards. A gateway or scheduler start must be established by installation data; never assume a default-home boot. (b) LIVE REQUEST — do not reproduce the caller’s action, selection, acknowledgement or claim, or substitute unavailable facts. (c) LAZY → EAGER — convert every eligible stored subject to the exact tagged result when it depends only on stored inputs, release constants and the machine facts the tagged operation actually reads, even if early conversion changes what a target reader sees. A request that merely reaches a deterministic conversion is not an input to it. Trace readers at TO and 1.0.2. File mode changes belong only to a modeled START that reaches them, even on complete stores; no request-only store creation. See [EAGER](EAGER.md) for the ruling crosswalk and pending implementation changes, and [other-stores §3](other-stores.md#3-routines) for declaration boundaries. The migration is the use: `machine.now()` and `machine.new_uuid_hex()` supply tagged timestamps, decision clocks and fresh IDs; reproduce the whole tagged conversion/save/constructor data unit, not selected halves. No save only to refresh a stamp; live actions stay out. See [PASS-BRIEF](../PASS-BRIEF.md#rulings-that-apply-to-every-pass).

The `Datum:` line identifies a fixed home-relative path, a family enumeration rule or a tree directory. Family and tree bindings enumerate independently level-checked members. For a fixed primary with companion writes, check all participant levels before applying the pass.

Source notation below: anchor rows identify a real matching tagged symbol, not proof it is safe to invoke an entire service. “Not carried” at the floor means no matching routine **in the floor code** when known; otherwise use UNKNOWN. The golden recipes in §5 are separate from implementation witnesses.

### Pass `left-core`
Datum: fixed config.yaml
**each-home** · yaml document · config.yaml  
**Trigger:** source-build/update; eligible startup retry. Read original per-profile plugin inventory, .env, auth, cron/provider selections before marking anything installed. Both slots share one raw config image.

**Operations / exact per-variant input, side effects and termination:** [left-core-preserve-scope](home-layout.md#left-core-preserve-scope), [left-core-record-existing-install](home-layout.md#left-core-record-existing-install).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/left_core_migration.py:42` (`_read_config`); `v1.0.2:hermes_cli/left_core_migration/migrate.py:211` (`_record_migration`).

### Pass `plugin-receipts`
Datum: fixed plugins/.install-metadata.json
**each-home** · json document · plugins/.install-metadata.json  
**Trigger:** catalog lookup. 

**Operations / exact per-variant input, side effects and termination:** [plugins-nest-catalog-record](home-layout.md#plugins-nest-catalog-record).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/plugins_cmd_git.py:37` (`_read_install_metadata`); `v1.0.2:hermes_cli/plugins_cmd_git.py:38` (`_read_install_metadata`).

### Pass `skills-stock`
Datum: fixed skills/.bundled_manifest
**each-home** · file tree · skills/.bundled_manifest  
**Trigger:** update bundled sync. H05 pending: read the complete tagged stock-name inventory and post-decision manifest or prove the removal independent of pending package operations. No stock payload or optional lock is installed by H06.

**Operations / exact per-variant input, side effects and termination:** [skills-clean-bundled-provenance](home-layout.md#skills-clean-bundled-provenance).

**Anchor witnesses:** `v2026.8.3:tools/skills_sync.py:113` (`_read_manifest`); `v0.22.0:tools/skills_sync.py:113` (`_read_manifest`); `v1.0.2:tools/skills_sync.py:116` (`_read_manifest`).

### Pass `seed-profile-env`
Datum: family profiles/<valid-name>/.env; enumerate real direct profile dirs per TO regex, exclude default. Key relative path.
**root** · file tree · FAMILY profiles/<valid-name>/.env; enumerate real direct profile dirs per TO regex, exclude default. Key relative path.  
**Trigger:** update sibling sweep. Read root .env BEFORE its sanitizer. Write only qualifying missing sibling files; no ambient secrets.

**Operations / exact per-variant input, side effects and termination:** [dotenv-seed-profile](credentials.md#dotenv-seed-profile).

**Anchor witnesses:** `v2026.8.3:hermes_cli/profiles.py:1229` (`backfill_profile_envs`); `v0.22.0:hermes_cli/profiles.py:1563` (`backfill_profile_envs`); `v1.0.2:hermes_cli/profiles.py:1489` (`backfill_profile_envs`).

### Pass `config-backups`
Datum: family config.yaml legacy backup siblings and backups/config/ as selected by config-backups-relocate; key relative file path.
**each-home** · file tree · FAMILY config.yaml legacy backup siblings and backups/config/ as selected by config-backups-relocate; key relative file path.  
**Trigger:** whole tagged `good` backup unit at each reached successful effective config load from 0.21.3, using staged source bytes and the migration clock. Include tagged sweep, sanitation, dedup, copy, security and prune in order. Exact load sequencing is a shared config call-graph contract. No automatic 0.21.2 backup, explicit backup request, failed load fallback or updater snapshot.

**Operations / exact per-variant input, side effects and termination:** [config-backups-relocate](config.md#config-backups-relocate), [config-backups-permissions](config.md#config-backups-permissions).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/config_backups.py:45` (`backup_config`); `v1.0.2:hermes_cli/config_backups.py:46` (`backup_config`).

### Pass `config-migration`
Datum: fixed config.yaml
**each-home** · yaml document · config.yaml  
**Trigger:** update config tail / boot config migration. Original stamp, explicit keys, merged view, raw YAML, deferred successful effects, failure prefix. Stage .env (sanitizer, 13,49; 52 only reads it), roster SOUL files (41), split-use evidence/notices and browser binding (first stamp,52,55); read plugin inventory, provider secrets and managed policy. Never use another home’s config to decide eligibility. See config §3 for exact ancillary paths and guards. Include actual first writers. Do not mint or save the OTLP `monitoring.install_id` from stored settings: the identity writer belongs to reached live exporter construction/use (config §3), not offline YAML migration. For the tagged pre-shrink backup hook see the save-path facts in config §4; no pass assignment is made by that inventory. See FRESH.md §3.

**Operations / exact per-variant input, side effects and termination:** [config-first-stamp](config.md#config-first-stamp), [dotenv-normalize-lines](credentials.md#dotenv-normalize-lines), [config-rung-12](config.md#config-rung-12), [config-rung-13](config.md#config-rung-13), [config-rung-14](config.md#config-rung-14), [config-rung-15](config.md#config-rung-15), [config-rung-16](config.md#config-rung-16), [config-rung-17](config.md#config-rung-17), [config-rung-21](config.md#config-rung-21), [config-rung-23](config.md#config-rung-23), [config-rung-25](config.md#config-rung-25), [config-rung-29](config.md#config-rung-29), [config-rung-31](config.md#config-rung-31), [config-rung-32](config.md#config-rung-32), [config-rung-33](config.md#config-rung-33), [config-rung-34](config.md#config-rung-34), [config-rung-35](config.md#config-rung-35), [config-rung-36](config.md#config-rung-36), [config-rung-37](config.md#config-rung-37), [config-rung-38](config.md#config-rung-38), [config-rung-39](config.md#config-rung-39), [config-rung-40](config.md#config-rung-40), [config-rung-41](config.md#config-rung-41), [config-rung-42](config.md#config-rung-42), [config-rung-43](config.md#config-rung-43), [config-rung-44](config.md#config-rung-44), [config-rung-45](config.md#config-rung-45), [config-rung-46](config.md#config-rung-46), [config-rung-47](config.md#config-rung-47), [config-rung-48](config.md#config-rung-48), [config-rung-49](config.md#config-rung-49), [config-rung-50](config.md#config-rung-50), [config-rung-51](config.md#config-rung-51), [config-rung-52](config.md#config-rung-52), [config-rung-53](config.md#config-rung-53), [config-rung-54](config.md#config-rung-54), [config-rung-55](config.md#config-rung-55), [config-rung-56](config.md#config-rung-56), [config-rung-57](config.md#config-rung-57), [config-mcp-disable-suspicious](config.md#config-mcp-disable-suspicious), [config-stamp-advance](config.md#config-stamp-advance), [config-turns-canonicalize](config.md#config-turns-canonicalize), [config-model-canonicalize](config.md#config-model-canonicalize).

**Anchor witnesses:** `v2026.8.3:hermes_cli/config.py:2150` (`migrate_config`); `v0.22.0:hermes_cli/config.py:1289` (`migrate_config`); `v1.0.2:hermes_cli/config.py:1160` (`migrate_config`).

### Pass `protected-model`
Datum: fixed config.yaml
**each-home** · yaml document · config.yaml  
**Trigger:** update-tail protected-model restore after config passes, using this home’s `config.yaml` at the start of this release pair as the preimage. Never read or write an updater snapshot for this pass; the tool neither creates nor prunes updater snapshots.

**Operations / exact per-variant input, side effects and termination:** [config-model-snapshot-restore](config.md#config-model-snapshot-restore).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/backup.py:2005` (`restore_config_model_settings_if_rewritten`); `v1.0.2:hermes_cli/backup.py:1706` (`restore_config_model_settings_if_rewritten`).

### Pass `plugin-defaults`
Datum: fixed config.yaml
**each-home** · yaml document · config.yaml  
**Trigger:** update tail/boot. 

**Operations / exact per-variant input, side effects and termination:** [plugins-record-settled-defaults](home-layout.md#plugins-record-settled-defaults).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:hermes_cli/default_plugins.py:103` (`default_entries`).

### Pass `multiplex-summary`
Datum: fixed .multiplex_opt_out_rewritten
**root** · file tree · .multiplex_opt_out_rewritten  
**Trigger:** update summary. 

**Operations / exact per-variant input, side effects and termination:** [multiplex-consume-notice](gateway.md#multiplex-consume-notice).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/gateway_multiplex_mode.py:208` (`consume_rewritten_notice`); `v1.0.2:hermes_cli/gateway_multiplex_mode.py:233` (`consume_rewritten_notice`).

### Pass `relay-exporters`
Datum: fixed relay-plugins.toml
**each-home** · file tree · relay-plugins.toml  
**Trigger:** post-update. Read and comment .env only after validating staged TOML; absent compatible validator leave both and owe.

**Operations / exact per-variant input, side effects and termination:** [relay-convert-exporters](home-layout.md#relay-convert-exporters).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/relay_plugin_migrate.py:152` (`migrate_profile_relay_env`); `v1.0.2:hermes_cli/relay_plugin_migrate.py:147` (`migrate_profile_relay_env`).

### Pass `dotenv-start`
Datum: fixed .env
**each-home** · dotenv lines · .env  
**Trigger:** credential startup. 

**Operations / exact per-variant input, side effects and termination:** [dotenv-repair-encoding](credentials.md#dotenv-repair-encoding).

**Anchor witnesses:** `v2026.8.3:hermes_cli/env_loader.py:355` (`_sanitize_env_file_if_needed`); `v0.22.0:hermes_cli/env_loader.py:384` (`_sanitize_env_file_if_needed`); `v1.0.2:hermes_cli/env_loader.py:800` (`_sanitize_env_file_if_needed`).

### Pass `stock-persona`
Datum: fixed SOUL.md
**each-home** · file tree · SOUL.md  
**Trigger:** ensure home. Seed missing SOUL.md as well as replacing known stock. See FRESH.md §3.

**Operations / exact per-variant input, side effects and termination:** [soul-replace-stock](home-layout.md#soul-replace-stock).

**Anchor witnesses:** `v2026.8.3:hermes_cli/config.py:840` (`_ensure_default_soul_md`); `v0.22.0:hermes_cli/config.py:526` (`_ensure_default_soul_md`); `v1.0.2:hermes_cli/config.py:511` (`_ensure_default_soul_md`).

### Pass `skill-sync`
Datum: fixed skills/.sync_state
**each-home** · json document · skills/.sync_state  
**Trigger:** local sync state read. Read old skills/.sync_manifest; destination wins.

**Operations / exact per-variant input, side effects and termination:** [skills-import-sync-state](home-layout.md#skills-import-sync-state).

**Anchor witnesses:** `v2026.8.3:tools/skills_sync_client.py:954` (`read_sync_state`); `v0.22.0`: not carried; `v1.0.2`: not carried.

### Pass `checkpoint-open`
Datum: tree checkpoints
**each-home** · file tree · checkpoints/  
**Trigger:** checkpoint manager open. Inspect and archive original children before creating any eligible store parents. Do not close an unresolved archive gate. See FRESH.md §3.

**Operations / exact per-variant input, side effects and termination:** [checkpoints-archive-legacy](home-layout.md#checkpoints-archive-legacy), [checkpoints-refresh-excludes](home-layout.md#checkpoints-refresh-excludes).

**Anchor witnesses:** `v2026.8.3:tools/checkpoint_manager.py:373` (`_migrate_legacy_store`); `v0.22.0:tools/checkpoint_manager.py:461` (`_migrate_legacy_store`); `v1.0.2`: no verified floor entry (not evidence it existed).

### Pass `container-intent`
Datum: fixed gateway_state.json
**root** · json document · gateway_state.json  
**Trigger:** supervised container boot. 

**Operations / exact per-variant input, side effects and termination:** [gateway-seed-container-intent](gateway.md#gateway-seed-container-intent).

**Anchor witnesses:** `v2026.8.3:hermes_cli/container_boot.py:214` (`_maybe_migrate_legacy_gateway_run_state`); `v0.22.0:hermes_cli/container_boot.py:157` (`_maybe_migrate_legacy_gateway_run_state`); `v1.0.2:hermes_cli/container_boot.py:175` (`_maybe_migrate_legacy_gateway_run_state`).

### Pass `gateway-intent`
Datum: fixed gateway_state.json
**each-home** · json document · gateway_state.json  
**Trigger:** gateway start, selected slot. 

**Operations / exact per-variant input, side effects and termination:** [gateway-persist-run-intent](gateway.md#gateway-persist-run-intent).

**Anchor witnesses:** `v2026.8.3:hermes_cli/container_boot.py:374` (`_read_desired_state`); `v0.22.0`: not carried; `v1.0.2:hermes_cli/container_boot.py:305` (`_read_desired_state`).

### Pass `multiplex-default`
Datum: fixed config.yaml
**root** · yaml document · config.yaml  
**Trigger:** gateway multiplex selection. 

**Operations / exact per-variant input, side effects and termination:** [multiplex-persist-default](gateway.md#multiplex-persist-default).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/gateway_multiplex_mode.py:124` (`implicit_multiplex_blocker`); `v1.0.2:hermes_cli/gateway_multiplex_mode.py:147` (`implicit_multiplex_blocker`).

### Pass `auth-open`
Datum: fixed auth.json
**each-home** · json document · auth.json  
**Trigger:** auth load/mutation. 

**Operations / exact per-variant input, side effects and termination:** [auth-normalize-envelope](credentials.md#auth-normalize-envelope), [auth-normalize-nous-url](credentials.md#auth-normalize-nous-url), [auth-normalize-suppression](credentials.md#auth-normalize-suppression).

**Anchor witnesses:** `v2026.8.3:hermes_cli/auth.py:1172` (`_load_auth_store`); `v0.22.0:hermes_cli/auth.py:739` (`_load_auth_store`); `v1.0.2:hermes_cli/auth.py:720` (`_load_auth_store`).

### Pass `custom-pool-key`
Datum: fixed auth.json
**each-home** · json document · auth.json  
**Trigger:** bound custom credential access. Read selected provider/address after config rungs.

**Operations / exact per-variant input, side effects and termination:** [pool-merge-custom-key](credentials.md#pool-merge-custom-key).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/auth_commands.py:94` (`_migrate_legacy_custom_pool_key`); `v1.0.2:hermes_cli/auth_commands.py:144` (`_migrate_legacy_custom_pool_key`).

### Pass `pool-open`
Datum: family auth.json#<provider>; enumerate existing provider pools and proven seed source providers, preserve ownership.
**root** · json document · FAMILY auth.json#<provider>; enumerate existing provider pools and proven seed source providers, preserve ownership.  
**Trigger:** Class (c): batch admitted owned sources, allocate only under tagged absent-ID branches, use the complete tagged merge/save including migration-clock cooldown decisions when an eligible save is due. No selection, refresh, sign-in or stamp-only save.

**Operations / exact per-variant input, side effects and termination:** [oauth-consolidate-forks](credentials.md#oauth-consolidate-forks), [pool-normalize-auth-type](credentials.md#pool-normalize-auth-type), [pool-strip-borrowed-secrets](credentials.md#pool-strip-borrowed-secrets), [pool-reconcile-seeds](credentials.md#pool-reconcile-seeds), [pool-seed-custom](credentials.md#pool-seed-custom), [pool-prune-borrowed-grants](credentials.md#pool-prune-borrowed-grants), [pool-normalize-priorities](credentials.md#pool-normalize-priorities).

**Anchor witnesses:** `v2026.8.3:agent/credential_pool.py:2960` (`load_pool`); `v0.22.0:agent/credential_pool.py:3064` (`load_pool`); `v1.0.2:agent/credential_pool.py:2778` (`load_pool`).

### Pass `custom-address`
Datum: fixed auth.json
**each-home** · json document · auth.json  
**Trigger:** bound endpoint access. 

**Operations / exact per-variant input, side effects and termination:** [pool-bind-custom-address](credentials.md#pool-bind-custom-address).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:agent/custom_entry_pool.py:42` (`entry_scoped_pool`).

### Pass `pairing-open`
Datum: family pairing/ and platforms/pairing/; direct regular JSON children keyed by basename.
**each-home** · file tree · pairing/ and platforms/pairing/; direct regular JSON children keyed by basename  
**Trigger:** gateway pairing store. Create the resolved active directory before merging, even without candidates. See FRESH.md §3.

**Operations / exact per-variant input, side effects and termination:** [pairing-merge-directories](credentials.md#pairing-merge-directories).

**Anchor witnesses:** `v2026.8.3:gateway/pairing.py:366` (`_migrate_split_pairing_dirs`); `v0.22.0:gateway/pairing.py:292` (`_migrate_split_pairing_dirs`); `v1.0.2:gateway/pairing.py:293` (`_migrate_split_pairing_dirs`).

### Pass `capture-client-evidence-open`
Datum: family mcp-tokens/<safe>.client-binding.json; enumerate actual enabled configured server and matching cache; key relative path.
**each-home** · json document · FAMILY mcp-tokens/<safe>.client-binding.json; enumerate actual enabled configured server and matching cache; key relative path.  
**Trigger:** MCP OAuth cache access. Read original registration/token/issuer evidence for this configured server only; do not register or refresh.

**Operations / exact per-variant input, side effects and termination:** [mcp-capture-client-evidence](credentials.md#mcp-capture-client-evidence).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:tools/mcp/auth/storage.py:493` (`HermesTokenStorage.record_configured_client_evidence`).

### Pass `normalize-client-method-open`
Datum: family mcp-tokens/<safe>.client.json; enumerate actual enabled configured server and matching cache; key relative path.
**each-home** · json document · FAMILY mcp-tokens/<safe>.client.json; enumerate actual enabled configured server and matching cache; key relative path.  
**Trigger:** MCP OAuth cache access. Read original registration/token/issuer evidence for this configured server only; do not register or refresh.

**Operations / exact per-variant input, side effects and termination:** [mcp-normalize-client-method](credentials.md#mcp-normalize-client-method).

**Anchor witnesses:** `v2026.8.3:tools/mcp_oauth.py:517` (`HermesTokenStorage.get_client_info`); `v0.22.0:tools/mcp_oauth.py:548` (`HermesTokenStorage.get_client_info`); `v1.0.2:tools/mcp/auth/storage.py:254` (`HermesTokenStorage`).

### Pass `bind-refresh-issuer-open`
Datum: family mcp-tokens/<safe>.json; enumerate actual enabled configured server and matching cache; key relative path.
**each-home** · json document · FAMILY mcp-tokens/<safe>.json; enumerate actual enabled configured server and matching cache; key relative path.  
**Trigger:** MCP OAuth cache access. Read original registration/token/issuer evidence for this configured server only; do not register or refresh.

**Operations / exact per-variant input, side effects and termination:** [mcp-bind-refresh-issuer](credentials.md#mcp-bind-refresh-issuer).

**Anchor witnesses:** `v2026.8.3:tools/mcp_oauth.py:376` (`_read_json`); `v0.22.0:tools/mcp_oauth_provider.py:400` (`HermesProviderMixin._initialize`); `v1.0.2:tools/mcp/auth/coordinator.py:127` (`_metadata_issuer`).

### Pass `vault-key`
Datum: fixed vault/vault.key
**each-home** · file tree · vault/vault.key  
**Trigger:** Class (a) only for mode repair: a modeled START reaches the existing encrypted vault file-key reader. Mere vault use or file presence does not authorize chmod or creation.

**Operations / exact per-variant input, side effects and termination:** [vault-file-key-mode](credentials.md#vault-file-key-mode).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:agent/vault_store.py:247` (`VaultStore._fernet`); `v1.0.2:agent/vault_store.py:305` (`VaultStore._fernet`).

### Pass `proxy-mode`
Datum: fixed proxy
**each-home** · file tree · proxy/  
**Trigger:** Class (a) only for mode repair and provisioning: a modeled START reaches the writable proxy state-directory helper. No status-only or request-only create/chmod.

**Operations / exact per-variant input, side effects and termination:** [proxy-directory-mode](credentials.md#proxy-directory-mode).

**Anchor witnesses:** `v2026.8.3:agent/proxy_sources/iron_proxy.py:365` (`_proxy_state_dir_ro`); `v0.22.0:agent/proxy_sources/iron_proxy.py:149` (`_proxy_state_dir_ro`); `v1.0.2:agent/proxy_sources/iron_proxy.py:149` (`_proxy_state_dir_ro`).

### Pass `state-open`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** writable SessionDB/conversation store open. Original schema/version, observed header, capability, column inventory, fresh branch, FTS stale/high-water and unique-index collision. Read target-effective journal mode and provable installation filesystem policy. For Q04 (unresolved policy or unverified optional-WAL header), defer the transition only: no journal sidecar removal or notice, rest of open proceeds; new DB uses SQLite default mode and an ordinary writer later re-evaluates. Known explicit DELETE/require-WAL errors remain tagged (state-schema §3). Keep one staged main and its private sidecars. UID and refusal scans drain candidates per their cursor/done protocol; no speculative resets. Include startup opens in FRESH.md §§2–3 even on an empty home. Do not require a pre-existing store or row. Include the schema reference cache on a miss from 0.20.1. Complete fresh seeds and reopen for empty FTS settlement as needed. See FRESH.md §3.

**Operations / exact per-variant input, side effects and termination:** [state-file-mode](state-schema.md#state-file-mode), [state-journal-mode](state-schema.md#state-journal-mode), [state-declared-schema](state-schema.md#state-declared-schema), [fts-retire-cjk](state-fts.md#fts-retire-cjk), [routing-heal-primary-key](gateway.md#routing-heal-primary-key), [state-usage-primary-key](state-schema.md#state-usage-primary-key), [sessions-reset-delegate-heal](state-backfills.md#sessions-reset-delegate-heal), [messages-null-active](state-backfills.md#messages-null-active), [fts-reconcile-search-schema](state-fts.md#fts-reconcile-search-schema), [state-fresh-version](state-schema.md#state-fresh-version), [state-rung-33](state-schema.md#state-rung-33), [state-rung-34](state-schema.md#state-rung-34), [state-rung-35](state-schema.md#state-rung-35), [messages-uid-backfill](state-backfills.md#messages-uid-backfill), [state-rung-30](state-schema.md#state-rung-30), [state-version-advance](state-schema.md#state-version-advance), [state-title-unique](state-schema.md#state-title-unique), [sessions-duplicate-titles](state-backfills.md#sessions-duplicate-titles), [fts-bound-tool-output](state-fts.md#fts-bound-tool-output), [fts-align-word-source](state-fts.md#fts-align-word-source), [fts-reconcile-cjk](state-fts.md#fts-reconcile-cjk), [fts-narrow-update-triggers](state-fts.md#fts-narrow-update-triggers), [fts-stamp-layout](state-fts.md#fts-stamp-layout), [messages-refusal-tail](state-backfills.md#messages-refusal-tail), [state-file-generation](state-schema.md#state-file-generation), [fts-finish-rebuild](state-fts.md#fts-finish-rebuild), [fts-finish-cjk-rebuild](state-fts.md#fts-finish-cjk-rebuild).

**Anchor witnesses:** `v2026.8.3:hermes_state.py:1791` (`SessionDB`); `v0.22.0:hermes_state.py:460` (`SessionDB`); `v1.0.2:persistence/sqlite/_holder.py:246` (`StoreHolder`).

### Pass `board-open`
Datum: family existing or startup-selected kanban.db or kanban/boards/<actual-slug>/kanban.db (create only in board-open); key = relative database path, not untrusted CLI overrides.
**root** · sqlite connection · FAMILY existing or startup-selected kanban.db or kanban/boards/<actual-slug>/kanban.db (create only in board-open); key = relative database path, not untrusted CLI overrides.
**Trigger:** Class (a), physically deduplicated databases (including missing eligible destinations) selected by the enabled, unpaused dispatcher in a proved launch; not every DB or served profile. Persisted local pin and shared root follow kanban §1; metadata derives DB paths, never supplies a free path. Apply full-family admission and preserve actual first-add receipts and the committed SQL prefix. Dashboard/notifier are not offline fallbacks.

**Operations / exact per-variant input, side effects and termination:** [kanban-declared-schema](kanban.md#kanban-declared-schema), [kanban-copy-failure-count](kanban.md#kanban-copy-failure-count), [kanban-copy-failure-error](kanban.md#kanban-copy-failure-error), [kanban-scheduled-deadlines](kanban.md#kanban-scheduled-deadlines), [kanban-notify-delivery-mode](kanban.md#kanban-notify-delivery-mode), [kanban-synthesize-running-run](kanban.md#kanban-synthesize-running-run), [kanban-event-kind-rename](kanban.md#kanban-event-kind-rename), [kanban-rebuild-drifted-ids](kanban.md#kanban-rebuild-drifted-ids), [kanban-non-heartbeat-index](kanban.md#kanban-non-heartbeat-index).

**Anchor witnesses:** `v2026.8.3:hermes_cli/kanban_db.py:2149` (`connect`); `v0.22.0:hermes_cli/kanban_db_connect.py:716` (`connect`); `v1.0.2:hermes_cli/kanban_db_connect.py:737` (`connect`).

### Pass `projects-open`
Datum: fixed projects.db
**each-home** · sqlite connection · projects.db  
**Trigger:** Class (c) for declarations in an existing admitted registry only; first creation is class (b), selected by a live session/cwd, Projects or workspace request, not idle start.

**Operations / exact per-variant input, side effects and termination:** [projects-declared-schema](kanban.md#projects-declared-schema).

**Anchor witnesses:** `v2026.8.3:hermes_cli/projects_db.py:155` (`connect`); `v0.22.0:hermes_cli/projects_db.py:114` (`connect`); `v1.0.2:hermes_cli/projects_db.py:114` (`connect`).

### Pass `executions-open`
Datum: fixed cron/executions.db
**each-home** · sqlite connection · cron/executions.db  
**Trigger:** Class (a), established scheduler-owning boot only under cron §3: existing execution ledger plus valid ticker marker and no stored veto. Incident DDL alone is class (c), on that ledger and only for an absent or tagged shape, independently of idle recovery. Apply J22 on authorized work; J23 is retired (§4, existing modes and failed openers).

**Operations / exact per-variant input, side effects and termination:** [executions-declared-schema](cron.md#executions-declared-schema), [executions-widen-status](cron.md#executions-widen-status), [executions-handoff-columns](cron.md#executions-handoff-columns), [executions-delivery-outcome](cron.md#executions-delivery-outcome), [executions-occurrence-column](cron.md#executions-occurrence-column), [executions-progress-column](cron.md#executions-progress-column).

**Anchor witnesses:** `v2026.8.3:cron/executions.py:32` (`_initialize_schema`); `v0.22.0:cron/executions.py:56` (`_initialize_schema`); `v1.0.2:cron/executions.py:69` (`_initialize_schema`).

### Pass `deliveries-open`
Datum: fixed cron/deliveries.db
**each-home** · sqlite connection · cron/deliveries.db  
**Trigger:** Class (c): declare/convert each existing admitted queue, including dormant stores, with original schema guards. Class (a): keep actual reached J15 creation/mode from 1.0.0 only under modeled START; do not settle an outcome here.

**Operations / exact per-variant input, side effects and termination:** [deliveries-widen-status](cron.md#deliveries-widen-status), [delivery-tombstones-widen-status](cron.md#delivery-tombstones-widen-status), [deliveries-declared-schema](cron.md#deliveries-declared-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:cron/delivery_queue.py:89` (`_initialize_schema`); `v1.0.2:cron/delivery_queue.py:89` (`_initialize_schema`).

### Pass `notepad-open`
Datum: fixed cron/notepad.db
**each-home** · sqlite connection · cron/notepad.db  
**Trigger:** Class (c): fixed declarations on existing admitted notes stores. No absent creation, chmod or CRUD.

**Operations / exact per-variant input, side effects and termination:** [notepad-declared-schema](cron.md#notepad-declared-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:cron/notepad.py:48` (`_initialize_schema`); `v1.0.2:cron/notepad.py:48` (`_initialize_schema`).

### Pass `api-compaction`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (a), enabled primary API startup publication; only target-eligible authorities. No terminal-hook replay or history-as-enable inference. See the routine for persisted keys and the partial-media damage rule.

**Operations / exact per-variant input, side effects and termination:** [admissions-compact-api-payload](state-backfills.md#admissions-compact-api-payload).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:gateway/session_api_media.py:70` (`compact_settled_api_payloads`).

### Pass `responses-open`
Datum: fixed response_store.db
**each-home** · sqlite connection · response_store.db  
**Trigger:** Class (c): complete tagged constructor data unit on each recognized existing response store (other-stores §3), with known effective bounds; no split. Class (a): existing START gates still decide absent creation and chmod. No API read/write, and no expansion of api-compaction eligibility.

**Operations / exact per-variant input, side effects and termination:** [response-schema](other-stores.md#response-schema), [response-replay-settlement](other-stores.md#response-replay-settlement), [response-admission-settlement](other-stores.md#response-admission-settlement), [response-constructor-retention](other-stores.md#response-constructor-retention).

**Anchor witnesses:** `v2026.8.3:gateway/platforms/api_server.py:768` (`ResponseStore`); `v0.22.0:gateway/platforms/api_server.py:695` (`ResponseStore`); `v1.0.2:gateway/platforms/api_server_response_store.py:33` (`ResponseStore`).

### Pass `idempotency-open`
Datum: fixed runs_idempotency.db
**each-home** · sqlite connection · runs_idempotency.db  
**Trigger:** Class (a), proved durable API constructor, before bind, known true target aiohttp. Successful reached constructor tightens mode even if schema is complete. Class (c) fixed DDL on existing admitted ledger only; retain committed ADD prefix on index failure (O18). Lazy group RPC is live class (b).

**Operations / exact per-variant input, side effects and termination:** [runs-idempotency-schema](other-stores.md#runs-idempotency-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/platforms/api_server_run_idempotency.py:65` (`RunIdempotencyStore.__init__`); `v1.0.2:gateway/platforms/api_server_run_idempotency.py:69` (`RunIdempotencyStore.__init__`).

### Pass `verification-open`
Datum: fixed verification_evidence.db
**each-home** · sqlite connection · verification_evidence.db  
**Trigger:** Class (c): declare missing stock objects and the absent version-1 marker in recognized partial existing ledgers only. Keep complete/absent stores byte-identical; no observations, chmod or same-value REPLACE.

**Operations / exact per-variant input, side effects and termination:** [verification-schema](other-stores.md#verification-schema).

**Anchor witnesses:** `v2026.8.3:agent/verification_evidence.py:101` (`_ensure_schema`); `v0.22.0:agent/verification_evidence.py:142` (`_ensure_schema`); `v1.0.2:agent/verification_evidence.py:149` (`_ensure_schema`).

### Pass `discord-open`
Datum: fixed gateway/discord_message_recovery.db
**each-home** · sqlite connection · gateway/discord_message_recovery.db  
**Trigger:** Class (c) for three fixed declarations in existing admitted ledgers only. No absent creation or mode change offline, even with enabled startup. The first call needs live Discord readiness or traffic (other-stores §3).

**Operations / exact per-variant input, side effects and termination:** [discord-recovery-schema](other-stores.md#discord-recovery-schema).

**Anchor witnesses:** `v2026.8.3:plugins/platforms/discord/recovery.py:55` (`DiscordRecoveryStore._initialize`); `v0.22.0:plugins/platforms/discord/recovery.py:55` (`DiscordRecoveryStore._initialize`); `v1.0.2:plugins/platforms/discord/recovery.py:53` (`DiscordRecoveryStore._initialize`).

### Pass `holographic-open`
Datum: family memory_store.db or proven configured in-home db_path.
**each-home** · sqlite connection · memory_store.db or proven configured in-home db_path  
**Trigger:** bundled memory plugin open. 

**Operations / exact per-variant input, side effects and termination:** [holographic-schema](other-stores.md#holographic-schema).

**Anchor witnesses:** `v2026.8.3:plugins/memory/holographic/store.py:170` (`MemoryStore._init_db`); `v0.22.0`: not carried; `v1.0.2`: not carried.

### Pass `retain-open`
Datum: fixed retaindb_queue.db
**each-home** · sqlite connection · retaindb_queue.db  
**Trigger:** bundled memory queue open. 

**Operations / exact per-variant input, side effects and termination:** [retaindb-queue-schema](other-stores.md#retaindb-queue-schema).

**Anchor witnesses:** `v2026.8.3:plugins/memory/retaindb/__init__.py:359` (`_WriteQueue.__init__`); `v0.22.0:plugins/memory/retaindb/__init__.py:187` (`_WriteQueue.__init__`); `v1.0.2`: not carried.

### Pass `metrics-open`
Datum: fixed telemetry/shared_metrics/metrics.sqlite3
**each-home** · sqlite connection · telemetry/shared_metrics/metrics.sqlite3  
**Trigger:** Class (c) fixed DDL and tagged v1 carry on existing admitted stores only under observer guard. From 0.21.6 only the proved pending-install consent probe is modeled as startup; other live opener paths are listed in other-stores §3. Use tagged explicit stamp SQL, including same-value write on a reached opener; no synthesized telemetry.

**Operations / exact per-variant input, side effects and termination:** [metrics-schema](other-stores.md#metrics-schema), [metrics-counter-resource-key](other-stores.md#metrics-counter-resource-key).

**Anchor witnesses:** `v2026.8.3:hermes_cli/observability/shared_metrics.py:197` (`SharedMetricsStore._ensure_schema`); `v0.22.0:hermes_cli/observability/shared_metrics.py:503` (`SharedMetricsStore._ensure_schema`); `v1.0.2:hermes_cli/observability/shared_metrics.py:547` (`SharedMetricsStore._ensure_schema`).

### Pass `metrics-compact`
Datum: fixed telemetry/shared_metrics/metrics.sqlite3
**each-home** · sqlite connection · telemetry/shared_metrics/metrics.sqlite3  
**Trigger:** Class (b), tagged export-and-prune caller only. This slot is no-write offline; do not extract one UPDATE from the prune transaction.

**Operations / exact per-variant input, side effects and termination:** [metrics-exported-body-compaction](other-stores.md#metrics-exported-body-compaction).

**Anchor witnesses:** `v2026.8.3:hermes_cli/observability/shared_metrics.py:119` (`SharedMetricsStore.create_and_export_package_if_due`); `v0.22.0:hermes_cli/observability/shared_metrics.py:448` (`SharedMetricsStore.create_and_export_package_if_due`); `v1.0.2:hermes_cli/observability/shared_metrics.py:492` (`SharedMetricsStore.create_and_export_package_if_due`).

### Pass `metrics-latch`
Datum: fixed telemetry/shared_metrics/metrics.sqlite3
**each-home** · sqlite connection · telemetry/shared_metrics/metrics.sqlite3  
**Trigger:** Class (c): carry recognized stored unsuffixed bases and their dependent UTC cutoff together; do not produce today’s observation or prune unrelated bases.

**Operations / exact per-variant input, side effects and termination:** [metrics-daily-latch-keys](other-stores.md#metrics-daily-latch-keys).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:hermes_cli/observability/shared_metrics.py:352` (`SharedMetricsStore.record_counter_once_per_day`).

### Pass `welcome-guest`
Datum: family root config.yaml and report-only guest eligibility; independent level gates.
**root** · coordinated documents · root config.yaml; read-only launch/root history and guest stores
**Trigger:** Stock local Desktop boot latches first install before settlement. Never write the external reservation or machine marker. Withhold the coupled grandfather stamp and report once on a determinate positive; on disagreement report only the owner notice.

**Operations / exact per-variant input, side effects and termination:** [onboarding-latch-first-install](home-layout.md#onboarding-latch-first-install), [welcome-settle-reservation](home-layout.md#welcome-settle-reservation), [nous-grandfather-welcome-guest](credentials.md#nous-grandfather-welcome-guest), [welcome-mark-machine](home-layout.md#welcome-mark-machine).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/welcome_trial.py:132` (`grandfather_existing_guest`); latch and settlement remain at `v1.0.2:hermes_cli/free_tier_bootstrap.py:220–234`.

### Pass `resume-import`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** TUI resume miss on known request. Read donor session graph and destination lookup; the tagged live request copies only the proven requested lineage and retires the donor in the same operation. D1 does not synthesize the request; D2 does not create its request-only Projects registry offline.

**Operations / exact per-variant input, side effects and termination:** [sessions-stranded-lineage](state-backfills.md#sessions-stranded-lineage).

**Anchor witnesses:** `v2026.8.3:tui_gateway/methods_session.py:15` (`_`); `v0.22.0:tui_gateway/methods_session.py:485` (`_`); `v1.0.2:tui_gateway/methods_session.py:385` (`_`).

### Pass `owner-boot`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Desktop enumeration; later gateway authority initialization. No reset-marker sweep in `owner-boot`: Desktop fills provenance, and from 0.22.1 gateway authority init backfills ownership/restores persisted local receipts without reopening their ended transcript; first admitted local turn may reopen its tip. If startup preparation reaches the tagged routing loader, that actual reopen uses `route-load`’s per-parent boundary, not a second write here (`v0.22.1:gateway/session_authority.py:1067–1086`, `gateway/session_local_recovery.py:131–149,167–178`; `v1.0.2:gateway/session_authority.py:1879–1896`, `gateway/session_local_startup.py:167–183`, `gateway/session_local_recovery.py:467–486`). Read serving identity, scoped routing and verified local ownership receipt. Do not clear an ended root or invent an identity.

**Operations / exact per-variant input, side effects and termination:** [sessions-owner-profile](state-backfills.md#sessions-owner-profile), [sessions-compression-source](state-backfills.md#sessions-compression-source), [gateway-release-handed-off-receipts](gateway.md#gateway-release-handed-off-receipts), [gateway-displace-superseded-bot-title](gateway.md#gateway-displace-superseded-bot-title), [local-adopt-untracked-compression](gateway.md#local-adopt-untracked-compression), [gateway-forget-finished-closes](gateway.md#gateway-forget-finished-closes).

**Anchor witnesses:** `v2026.8.3:gateway/config.py:272` (`Platform`); `v0.22.0:hermes_state_sessions.py:330` (`SessionSessionsMixin._own_profile_name`); `v1.0.2:gateway/session_authority.py:1824` (`backfill_legacy_session_owners`).

### Pass `reset-reopen`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (b), selected session reopen; no standalone offline write. `route-load` owns the per-parent freeze only inside an actual reproduced startup reopen.

**Operations / exact per-variant input, side effects and termination:** [sessions-reset-child-marker](state-backfills.md#sessions-reset-child-marker).

**Anchor witnesses:** `v2026.8.3:hermes_state.py:3510–3517` (floor: clears parent only); `v2026.8.13:hermes_state.py:5156–5181` (first child stamping before parent clear); `v0.22.0:hermes_state_sessions.py:562` (`SessionSessionsMixin.reopen_session`); `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:506` (`reopen_session`).

### Pass `route-load`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (a), gateway SessionStore hydration under the startup caller’s lock. When (and only when) stale recovery actually reopens a selected owner, apply the exact per-parent reset freeze in its transaction before clearing end fields. See gateway §3 `routing-heal-ended-peer` for all spans and receipt-only repoints. Read sessions/sessions.json and current DB before merge, retain held routes, original keys, captures and fences. Same snapshot for normalize/origin; write eligible routing rows and stripped mirror together.

**Operations / exact per-variant input, side effects and termination:** [routing-import-mirror](gateway.md#routing-import-mirror), [routing-normalize-entry](gateway.md#routing-normalize-entry), [routing-restore-origin](gateway.md#routing-restore-origin), [routing-restore-captured-owner](gateway.md#routing-restore-captured-owner), [routing-heal-ended-peer](gateway.md#routing-heal-ended-peer), [routing-strip-retired-mirror](gateway.md#routing-strip-retired-mirror).

**Anchor witnesses:** `v2026.8.3:gateway/session.py:1284` (`SessionStore._routing_scope`); `v0.22.0:gateway/session_persistence.py:214` (`SessionPersistenceMixin._ensure_loaded`); `v1.0.2:gateway/session_persistence.py:392` (`SessionPersistenceMixin._ensure_loaded`).

### Pass `slack-adoption`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (b), no offline write. A live Slack route lookup or (from 0.21.4) a scoped pending-handoff watcher can reach adoption. Live transport, thread and scope choose the claimant.

**Operations / exact per-variant input, side effects and termination:** [routing-adopt-slack-peer](gateway.md#routing-adopt-slack-peer).

**Anchor witnesses:** `v2026.9.21:gateway/run_startup.py:1421–1438,1534–1536,1613–1644,1684–1694`; `v1.0.2:gateway/run_startup.py:1612–1632,1790–1861,1930–1937`, `gateway/run_adapters.py:552–635`, `gateway/run_topics.py:287–300`, `gateway/session.py:1033–1042`.

### Pass `native-adoption`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (b), live native actor selects the legacy session and claims authority. No offline write by D1.

**Operations / exact per-variant input, side effects and termination:** [local-adopt-legacy-session](gateway.md#local-adopt-legacy-session).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:gateway/session_local_migration.py:286` (`adopt_legacy_session`).

### Pass `telegram-open`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (c): on each recognized existing topic family reproduce the tagged schema conversion (including the old direct-read era). Actual enable/bind and absent family creation remain class (b). Preserve tagged already-profiled short circuits.

**Operations / exact per-variant input, side effects and termination:** [telegram-topics-v2](gateway.md#telegram-topics-v2), [telegram-topics-v3](gateway.md#telegram-topics-v3).

**Anchor witnesses:** `v2026.8.13:hermes_state.py:10717–10728,10830,11075`; `v0.21.7:hermes_state_telegram.py:97–135,175,311`; `v1.0.2:persistence/sqlite/gateway/routing.py:68–85,306–316,390–397`, `_routes.py:364–402`.

### Pass `delivery-ledger`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Datum evidence:** `state.db:delivery_obligations` is dated independently of the physical file.
**Trigger:** Class (a), enabled gateway boot sweep, once per proved launch home, not every served profile. See gateway §3 `delivery-create-base` for persisted topology selection and the journal setup even on a settled ledger.

**Operations / exact per-variant input, side effects and termination:** [delivery-create-base](gateway.md#delivery-create-base), [delivery-add-adapter-profile](gateway.md#delivery-add-adapter-profile).

**Anchor witnesses:** `v2026.8.3:gateway/delivery_ledger.py:78` (`_connect`); `v0.22.0:gateway/delivery_ledger.py:179` (`_connect`); `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:33` (`_ensure_obligations_table`).

### Pass `room-open`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** Run the tagged authority/schema and standalone import under their existing placement guards. Separately declare fixed router claims DDL where scheduled on each admitted existing hosted store; no routing claim/release, no feature-only file creation.

**Operations / exact per-variant input, side effects and termination:** [rooms-reconcile-authority](gateway.md#rooms-reconcile-authority), [rooms-import-pre-isolation](gateway.md#rooms-import-pre-isolation), [rooms-router-claims-schema](gateway.md#rooms-router-claims-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/hosted_rooms.py:373` (`_initialize_schema`); `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:256` (`_initialize_store`).

### Pass `room-handoff`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** root gateway authority handoff. Root coordinator enumerates each eligible physical placement once. Only the root standalone opener consumes pre-isolation import; never import into a named home. Imports read source canonical rows, destination schema and receipts; handoff writes both root databases and reads existing install identity. Replay advances only eligible rooms through their proven persisted cursor; no synthetic remote event.

**Operations / exact per-variant input, side effects and termination:** [rooms-handoff-standalone](gateway.md#rooms-handoff-standalone).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:gateway/hosted_rooms_gateway_import.py:89` (`import_standalone_rooms`).

### Pass `room-driver`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** Class (c): fixed driver DDL and tagged task CHECK rebuild on admitted existing hosted stores; no worker lease or request-only DB creation.

**Operations / exact per-variant input, side effects and termination:** [rooms-driver-schema](gateway.md#rooms-driver-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/hosted_room_driver.py:216` (`_initialize_schema`); `v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154` (`_initialize_schema`).

### Pass `room-replica`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** Class (c): fixed replica DDL on admitted existing hosted stores; do not fetch, step or commit replica work.

**Operations / exact per-variant input, side effects and termination:** [rooms-replica-schema](gateway.md#rooms-replica-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/hosted_room_replicas.py:37` (`_initialize_replica_schema`); `v1.0.2:persistence/sqlite/gateway/hosted_room_replicas.py:50` (`_initialize_replica_schema`).

### Pass `room-policy`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** Class (c): fixed declarations on admitted existing hosted stores. Keep capacity changes under their separately proved inputs; no guessed caller budget or request-only creation.

**Operations / exact per-variant input, side effects and termination:** [rooms-policy-schema](gateway.md#rooms-policy-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/hosted_room_policy_checkpoint.py:106` (`HostedRoomPolicyCheckpoint.__init__`); `v1.0.2:gateway/hosted_room_policy_checkpoint.py:23` (`HostedRoomPolicyCheckpoint.__init__`).

### Pass `room-replay`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** Class (c): replay all eligible local projections against complete stored events with proved placement and policy bound; no new remote page, acknowledgement, command, or lease.

**Operations / exact per-variant input, side effects and termination:** [rooms-policy-replay](gateway.md#rooms-policy-replay).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/hosted_room_policy_checkpoint.py:282` (`HostedRoomPolicyCheckpoint.sync`); `v1.0.2:gateway/hosted_room_policy_checkpoint.py:30` (`HostedRoomPolicyCheckpoint.sync`).

### Pass `room-attachments`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** Class (c): on existing admitted families do tagged column/add-only fill/index sequence, no upload, blob/TTL grant action or new physical store.

**Operations / exact per-variant input, side effects and termination:** [rooms-attachment-schema](gateway.md#rooms-attachment-schema).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:62` (`_initialize`).

### Pass `room-work`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** Class (c): on existing admitted families do tagged source/pending/authority variants; no capture, send or claim. 1.0.1+ do not migrate pending.

**Operations / exact per-variant input, side effects and termination:** [rooms-work-source-schema](gateway.md#rooms-work-source-schema), [rooms-work-pending-schema](gateway.md#rooms-work-pending-schema), [rooms-work-authority-v3](gateway.md#rooms-work-authority-v3).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2:persistence/sqlite/gateway/_hosted_work.py:46` (`initialize`).

### Pass `room-adopt`
Datum: family used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**root** · sqlite connection · FAMILY used or startup-opened hosted placements (child gates independent): root state.db (early), root shared-state.db once, and each eligible canonical home state.db. Key <home-relative-db>#<room-id> for per-room work; file path for DDL.
**Trigger:** matching room create request. Root coordinator enumerates each eligible physical placement once. Only the root standalone opener consumes pre-isolation import; never import into a named home. Imports read source canonical rows, destination schema and receipts; handoff writes both root databases and reads existing install identity. Replay advances only eligible rooms through their proven persisted cursor; no synthetic remote event.

**Operations / exact per-variant input, side effects and termination:** [rooms-adopt-legacy-authority](gateway.md#rooms-adopt-legacy-authority).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/hosted_rooms.py:857` (`create_room`); `v1.0.2:gateway/hosted_rooms.py:380` (`create_room`).

### Pass `mail-drain`
Datum: family cron/bot_chat_pending/*.json; key relative record path.
**each-home** · file tree · FAMILY cron/bot_chat_pending/*.json; key relative record path.  
**Trigger:** Tagged cron pre-dispatch housekeeping; currently no offline write pending the shared launch resolver for a reached scheduler tick. Evaluate J21 independently from stored evidence. No claim, send or terminal outcome replay. The release’s deterministic dispositions and per-record suppression settlement remain documented in cron §3.

**Operations / exact per-variant input, side effects and termination:** [cron-mail-disposition](cron.md#cron-mail-disposition), [cron-mail-settle-suppression](cron.md#cron-mail-settle-suppression).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:gateway/warning_notifications.py:90` (`warning_notifications_enabled`); `v1.0.2:cron/bot_chat_legacy.py:138` (`drain_legacy_pending`).

### Pass `jobs-load`
Datum: fixed cron/jobs.json
**each-home** · json document · cron/jobs.json  
**Trigger:** jobs loader. Ensure cron/output independently before reading; do not seed JSON. See FRESH.md §3.

**Operations / exact per-variant input, side effects and termination:** [jobs-container](cron.md#jobs-container), [jobs-repeat-completed](cron.md#jobs-repeat-completed).

**Anchor witnesses:** `v2026.8.3:cron/jobs.py:1013` (`load_jobs`); `v0.22.0:cron/jobs.py:1356` (`load_jobs`); `v1.0.2:cron/jobs.py:1386` (`load_jobs`).

### Pass `jobs-scan`
Datum: fixed cron/jobs.json
**each-home** · json document · cron/jobs.json  
**Trigger:** cron due scan without dispatch. Keep raw and normalized records and one current aware scan instant. Apply the target’s scoped timezone and local fallback with mutually exclusive early returns. Use the exact target-pinned evaluator in cron §3. No live dispatch.

**Operations / exact per-variant input, side effects and termination:** [jobs-legacy-id](cron.md#jobs-legacy-id), [jobs-schedule-object](cron.md#jobs-schedule-object), [jobs-invalid-run-times](cron.md#jobs-invalid-run-times), [jobs-honor-pause](cron.md#jobs-honor-pause), [jobs-missing-next-slot](cron.md#jobs-missing-next-slot), [jobs-offset-reanchor](cron.md#jobs-offset-reanchor), [jobs-expression-reanchor](cron.md#jobs-expression-reanchor).

**Anchor witnesses:** `v2026.8.3:cron/jobs.py:2173` (`_get_due_jobs_locked`); `v0.22.0:cron/jobs.py:3319` (`_get_due_jobs_locked`); `v1.0.2:cron/jobs.py:3272` (`_get_due_jobs_locked`).

### Pass `jobs-desktop`
Datum: fixed cron/jobs.json
**each-home** · json document · cron/jobs.json  
**Trigger:** Class (b), no offline write. Only a mounted Desktop Routines pane requests the owner-scoped list and sends qualifying pause requests. Scheduler startup never sends them; no persisted data proves a request or its owner.

**Operations / exact per-variant input, side effects and termination:** [jobs-pause-legacy-bot-routines](cron.md#jobs-pause-legacy-bot-routines).

**Anchor witnesses:** `v2026.8.16.2:apps/desktop/src/plugins/hermes-bots/plugin.js:5248–5291,5843`; `v0.22.0:apps/desktop/src/plugins/hermes-bots/cron.tsx:105–151,174–191,1218`; `v1.0.2:apps/desktop/src/plugins/hermes-bots/cron.tsx:105–151,174–191,1203–1218`, `routing.ts:244–281`.

### Pass `jobs-redact`
Datum: fixed cron/jobs.json
**each-home** · json document · cron/jobs.json  
**Trigger:** Class (c): scrub stored retained fields in target order under J13; on changed content save the whole existing jobs document with fresh tagged updated_at. No actual run outcome.

**Operations / exact per-variant input, side effects and termination:** [jobs-scrub-retained-errors](cron.md#jobs-scrub-retained-errors).

**Anchor witnesses:** `v0.23.2:cron/jobs.py:2522–2525`; `v0.23.6:cron/jobs.py:2523–2525`; `v1.0.2:cron/jobs.py:2557–2560` (retained-error scrub loop).

### Pass `suggestions-save`
Datum: fixed cron/suggestions.json
**each-home** · json document · cron/suggestions.json  
**Trigger:** live mutation save; list/load only wraps in memory. Reserve the existing slot; no fabricated suggestion write.

**Operations / exact per-variant input, side effects and termination:** [suggestions-list-envelope](cron.md#suggestions-list-envelope).

**Anchor witnesses:** `v2026.8.3:cron/suggestions.py:76` (`_load_raw`); `v0.22.0:cron/suggestions.py:55` (`_load_raw`); `v1.0.2:cron/suggestions.py:55` (`_load_raw`).

### Pass `notify-identity`
Datum: family existing or startup-selected kanban.db or kanban/boards/<actual-slug>/kanban.db (create only in board-open); key = relative database path, not untrusted CLI overrides.
**root** · sqlite connection · FAMILY existing or startup-selected kanban.db or kanban/boards/<actual-slug>/kanban.db (create only in board-open); key = relative database path, not untrusted CLI overrides.
**Trigger:** Class (b), matching platform subscription supplies the authoritative identity. No offline write.

**Operations / exact per-variant input, side effects and termination:** [kanban-notify-identity-fill](kanban.md#kanban-notify-identity-fill).

**Anchor witnesses:** `v2026.8.3:hermes_cli/kanban_db.py:9615` (`add_notify_sub`); `v0.22.0:hermes_cli/kanban_db_notify.py:67` (`add_notify_sub`); `v1.0.2:hermes_cli/kanban_db_notify.py:67` (`add_notify_sub`).

### Pass `tui-reclaim`
Datum: family existing or startup-selected kanban.db or kanban/boards/<actual-slug>/kanban.db (create only in board-open); key = relative database path, not untrusted CLI overrides.
**root** · sqlite connection · FAMILY existing or startup-selected kanban.db or kanban/boards/<actual-slug>/kanban.db (create only in board-open); key = relative database path, not untrusted CLI overrides.
**Trigger:** Class (b), no offline discovery in the pass and no write. Only a nonfinalized live session poll supplies a receiver; the independent K13 witness uses settled lineage, ordinary explicit slug and available local families.

**Operations / exact per-variant input, side effects and termination:** [kanban-tui-subscription-reclaim](kanban.md#kanban-tui-subscription-reclaim).

**Anchor witnesses:** `v0.23.1:tui_gateway/session_notifications.py:462–525`; `v1.0.2:tui_gateway/session_notifications.py:485–548,566–595`.

### Pass `worker-retag`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (b), a selected default worker spawn reaches a pre-subprocess, dispatcher-scoped sweep through 0.22.2. No offline write or synthetic receipt; evaluate S01 independently, including extinct named-board directories under tagged prefix matching. All later targets lack a production caller and may list untouched `cli` workers among chats.

**Operations / exact per-variant input, side effects and termination:** [sessions-kanban-worker-source](state-backfills.md#sessions-kanban-worker-source).

**Anchor witnesses:** `v2026.8.3:hermes_state.py:8433` (`SessionDB.retag_kanban_worker_sessions`); `v0.22.0:hermes_cli/kanban_db_dispatch.py:2828` (`_default_spawn`); `v1.0.2`: not carried.

### Pass `acp-cwd`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** ACP session manager open; class (c) whole-store promotion from stored session fields (EAGER).

**Operations / exact per-variant input, side effects and termination:** [sessions-acp-cwd](state-backfills.md#sessions-acp-cwd).

**Anchor witnesses:** `v2026.8.3:acp_adapter/session.py:390` (`SessionManager._get_db`); `v0.22.0:hermes_state_sessions.py:959` (`SessionSessionsMixin.backfill_acp_session_cwd`); `v1.0.2:acp_adapter/session.py:392` (`SessionManager._get_db`).

### Pass `project-roots`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (b), writable Projects refresh with live Git evidence. No offline write, including for a matching cwd on a previously filled row.

**Operations / exact per-variant input, side effects and termination:** [sessions-project-root](state-backfills.md#sessions-project-root).

**Anchor witnesses:** `v2026.8.3:tui_gateway/git_probe.py:137` (`common_repo_root`); `v0.22.0:tui_gateway/git_probe.py:101` (`common_repo_root`); `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612` (`backfill_repo_roots`).

### Pass `display-read`
Datum: fixed state.db
**each-home** · sqlite connection · state.db  
**Trigger:** Class (c): enumerate every eligible incomplete stored display session and apply the target’s writable history repair. Do not select or reopen a session. Preserve S09/S10/S22.

**Operations / exact per-variant input, side effects and termination:** [messages-display-slots](state-backfills.md#messages-display-slots).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_state_messages.py:1184` (`SessionMessagesMixin._display_dedupe_key`); `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1261` (`_ensure_display_order`).

### Pass `setup-adopt`
Datum: fixed profiles/hermes-setup/profile.yaml
**root** · file tree · profiles/hermes-setup/profile.yaml  
**Trigger:** Desktop onboarding ensure. 

**Operations / exact per-variant input, side effects and termination:** [setup-adopt-named-profile](home-layout.md#setup-adopt-named-profile).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2`: not carried.

### Pass `returning-user`
Datum: fixed config.yaml
**each-home** · file tree · config.yaml  
**Trigger:** Desktop onboarding state. 

**Operations / exact per-variant input, side effects and termination:** [setup-latch-returning-user](home-layout.md#setup-latch-returning-user).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: not carried; `v1.0.2`: not carried.

### Pass `desktop-lift`
Datum: tree desktop-plugins
**root** · file tree · desktop-plugins/  
**Trigger:** Desktop plugin-root discovery. 

**Operations / exact per-variant input, side effects and termination:** [desktop-lift-profile-plugins](home-layout.md#desktop-lift-profile-plugins).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0`: no verified floor entry (not evidence it existed); `v1.0.2`: no verified floor entry (not evidence it existed).

### Pass `model-files`
Datum: tree models
**root** · file tree · models/ and models/assets/  
**Trigger:** enabled local runtime. Include a proven enabled constructor or startup probe, not just historical use; credentials or config alone do not prove a successful remote action. Ensure the model root on the actual startup branch; adopt GGUF files only from 0.21.6. See FRESH.md §3.

**Operations / exact per-variant input, side effects and termination:** [models-create-root](home-layout.md#models-create-root), [models-adopt-profile-ggufs](home-layout.md#models-adopt-profile-ggufs).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:hermes_cli/local_runtime/bootstrap.py:92` (`adopt_legacy_models`); `v1.0.2:hermes_cli/local_runtime/bootstrap.py:93` (`adopt_legacy_models`).

### Pass `dashboard-scan-snapshot`
Datum: fixed plugin-data/hermes-achievements/scan_snapshot.json
**each-home** · json document · plugin-data/hermes-achievements/scan_snapshot.json  
**Trigger:** dashboard first access. Read legacy plugins/hermes-achievements/scan_snapshot.json only if destination absent.

**Operations / exact per-variant input, side effects and termination:** [achievements-relocate-snapshot](home-layout.md#achievements-relocate-snapshot).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:plugins/hermes-achievements/dashboard/plugin_api.py:161` (`_data_file`); `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161` (`_data_file`).

### Pass `dashboard-scan-checkpoint`
Datum: fixed plugin-data/hermes-achievements/scan_checkpoint.json
**each-home** · json document · plugin-data/hermes-achievements/scan_checkpoint.json  
**Trigger:** dashboard first access. Read legacy plugins/hermes-achievements/scan_checkpoint.json only if destination absent.

**Operations / exact per-variant input, side effects and termination:** [achievements-relocate-checkpoint](home-layout.md#achievements-relocate-checkpoint).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:plugins/hermes-achievements/dashboard/plugin_api.py:161` (`_data_file`); `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161` (`_data_file`).

### Pass `dashboard-state`
Datum: fixed plugin-data/hermes-achievements/state.json
**each-home** · json document · plugin-data/hermes-achievements/state.json  
**Trigger:** dashboard first access. Read legacy plugins/hermes-achievements/state.json only if destination absent.

**Operations / exact per-variant input, side effects and termination:** [achievements-relocate-state](home-layout.md#achievements-relocate-state).

**Anchor witnesses:** `v2026.8.3`: no verified floor entry (not evidence it existed); `v0.22.0:plugins/hermes-achievements/dashboard/plugin_api.py:161` (`_data_file`); `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161` (`_data_file`).

### Pass `home-ensure`
Datum: tree .
**each-home** · file tree · .
**Trigger:** An admitted home reaches ordinary home initialization. Use the consumer’s original evidence. Ensure the release's whole skeleton: cron, sessions, logs, logs/curator, memories, pairing, hooks, image_cache, audio_cache and skills (owner ruling D2, 2026-12-16); the runtime directories (logs, logs/curator, image_cache, audio_cache) are created empty, as the release creates them. Respect shared policy and managed provisioning failures. A held home below a subtree ACL grant is excluded from it (D7); an entry whose DACL cannot be read, written or parsed losslessly is reported once as an `acl-grant` notice and never fails or strands the commit (D4; the release only warns, `v0.22.3:hermes_cli/hermes_dir_acl.py:275-310`).

**Operations / exact per-variant input, side effects and termination:** [home-create-skeleton](home-layout.md#home-create-skeleton).

**Anchor witnesses:** `v2026.8.3:hermes_cli/config.py:867–934`. See FRESH.md §3, Files and directories.

### Pass `install-identity`
Datum: fixed install_id
**root** · file tree · install_id
**Trigger:** A modeled START reaches installation identity lookup; request-only creation is not reproduced. Use the consumer’s original evidence. Reuse a valid ID. On a proved mint branch publish the target private UUID file and reread it. Do not replace unreadable evidence or use a new ID to establish historical ownership.

**Operations / exact per-variant input, side effects and termination:** [install-create-id](home-layout.md#install-create-id), [install-publish-identity](home-layout.md#install-publish-identity).

**Anchor witnesses:** `v2026.8.18:hermes_cli/web_server.py:3337–3368`. See FRESH.md §3, Files and directories.

### Pass `prompt-index`
Datum: fixed .skills_prompt_snapshot.json
**each-home** · json document · .skills_prompt_snapshot.json
**Trigger:** none offline: class (b), the pass never writes (owner ruling F2=A). `.skills_prompt_snapshot.json` is written only when a prompt build reaches the snapshot write (an agent turn, a compression rebuild, a CLI/TUI resume, a live-session identity change or an operator prompt refresh: `v2026.8.3:agent/prompt_builder.py:1433–1447`; `v1.0.2:agent/prompt_builder.py:1458`, callers `agent/turn_context.py:1354`, `agent/conversation_loop.py:811–937`, `agent/prompt_refresh.py:88–103`, `tui_gateway/server.py:1113–1135`). No start reaches it. Every tag validates the envelope version and manifest and rescans on a miss (v2 0.20.0–0.21.4, v3 0.21.5, v4 0.21.6–0.22.5, v5 0.22.6–1.0.2; description limit from 0.23.4), so an absent, old or stale snapshot is never read as current. Do not create, rewrite or delete it. No notice.

**Operations / exact per-variant input, side effects and termination:** [skills-create-index](home-layout.md#skills-create-index).

**Anchor witnesses:** `v2026.8.3:agent/prompt_builder.py:1352–1447`. See FRESH.md §3, Files and directories.

### Pass `channel-index`
Datum: fixed channel_directory.json
**each-home** · json document · channel_directory.json
**Trigger:** Gateway discovery reaches publication with resolved adapter lists, sessions and labels. Use the consumer’s original evidence. Build the directory from actual discovery results. Unavailable remote lists are unknown, not empty.

**Operations / exact per-variant input, side effects and termination:** [gateway-create-directory](gateway.md#gateway-create-directory).

**Anchor witnesses:** `v2026.8.3:gateway/channel_directory.py:142–209`. See FRESH.md §3, Files and directories.

### Pass `boot-record`
Datum: family installs/<key>/bootstrap/<profile>.json for each admitted installation and profile.
**root** · json document · installs/<key>/bootstrap/<profile>.json
**Trigger:** Installation bootstrap has produced actual results for the resolved installation and profile. Use the consumer’s original evidence. Enumerate admitted installation/profile pairs. Persist the real identity and results only inside the root. Never impersonate a successful application bootstrap or close a pending retry.

**Operations / exact per-variant input, side effects and termination:** [bootstrap-record-result](home-layout.md#bootstrap-record-result).

**Anchor witnesses:** `v0.21.6:hermes_cli/boot_bootstrap.py:105–134`. See FRESH.md §3, Files and directories.

### Companion data and retained state by trigger

The default for a slot is **no outside write**; a read-only selector does not acquire ownership of that selector. The exceptions below supplement the pass records. Use the linked variant rather than a blanket list of every datum ever used by the final release.

| Pass(es) | Other reads, ordered inputs, and published output |
|---|---|
| `config-migration`, `config-backups`, `protected-model` | Select active home, managed backend, original explicit paths and TO defaults. #13/#49 may edit `.env`; #52 reads it without deleting browser assignments. Historical #23 creates `logs/curator` when eligible. #41 uses roster-wide SOUL, **not** just the iterated profile. #52/first stamp can append `cache/left-core-notices.jsonl`. #55 records use on the YAML candidate itself. Backups and protected values depend on this update’s preimage; no backup search across unrelated runs. See config §1/§3 and `v1.0.2:hermes_cli/config_migrations.py:249–265,408–425,607–634,731–752`. |
| `seed-profile-env`, `auth-open`, `pool-open`, `custom-address`, `custom-pool-key` | Enumerate only bound/actual home and provider; keep root read fallback distinct from the writable owner. A profile heal may replace root **and** profile `auth.json` and each `.anthropic_oauth.json`, plus a signature/clean mark only for proved committed identities (A07); deduplicate same-file identities. The coordinator revisits root seeding when adoption changes effective root evidence. Endpoint and eligibility use settled config; only captured external seed input is allowed. No grant refresh. Credentials §3 `oauth-consolidate-forks`, `pool-reconcile-seeds`. |
| `room-open`, `room-handoff` | Root `shared-state.db` forward import reads sibling `state.db` **read only**, captures existing target room IDs, receipting even legitimate zero; handoff is a different direction and writes the source fence and receipt **and** destination claimed-event/ownership. Need `install_id` and actual destination service readiness. Use H22 on demand and the current OS subject for G12. Never fabricate a match to a former identity. `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:249–263`; `v1.0.2:gateway/hosted_rooms_gateway_import.py:53–144`. |
| `room-driver`, `room-replica`, `room-policy`, `room-replay`, `room-attachments`, `room-work`, `room-adopt` | Use the actual DB placement. Child DDL follows its own opener even without rooms. Row work needs real identity, events, projection cursor or a matching actor request. No attachment-file write, remote claims/leases or synthetic events. For work/replay do not carry a cursor across rooms. Gateway §3, particularly `rooms-policy-replay` and `rooms-work-pending-schema`. |
| `route-load`, `owner-boot`, `slack-adoption`, `native-adoption`, `reset-reopen` | Use scoped original persisted routes/held map, message origins, ownership receipts, retired fences and target profile identity. Apply the per-parent marker writer only inside the tagged startup reopen that clears that parent. No other home’s directory is proof of ownership. Actual routing reads can themselves hydrate; where pre/post views differ see §6. |
| `board-open`, `notify-identity`, `tui-reclaim`, `worker-retag` | Only `board-open` discovers writable startup candidates: default first, sorted normalized and validated named slugs, tagged metadata/explicit-pin rules, deduplicate in-scope resolved entries. Hold out-of-scope/unavailable families and distinct hardlinks; preserve commits and first-add evidence. `notify-identity` and `tui-reclaim` have no offline member discovery/writes; the latter’s separate K13 notice reads settled lineage and local ordinary-poll boards. Worker retag stays no-write with S01 guard. |
| `jobs-load`, `jobs-scan`, `jobs-desktop`, `jobs-redact`, `mail-drain` | Carry stable raw-id→row correspondence, target-local timezone/clock, interval anchor and actual control context where consumed. `jobs-desktop` has no offline control context and writes nothing; J12 is live behaviour only. |
| `project-roots`, `acp-cwd`, `display-read`, `api-compaction`, `responses-open` | ACP writes cwd only when proven. Project roots are no-write; only the real Projects refresh uses a live Git cwd→root map. Display retains the actual per-session page boundary; no read-only renderer write. API compaction leaves retained media files and digests untouched; response settlement reads same-home session admissions / tombstones and writes only the response store. |
| `setup-adopt`, `returning-user`, `welcome-guest`, `desktop-lift`, `model-files` | Use actual root/profile roster, role/identity and known original Desktop or enabled runtime; only guest reads history from H/R and writes only root config; no `.machine` or shared auth writes. No Electron keychain, generated preset or downloaded model. Root movers enumerate recorded local children; collisions and source retention follow their separate §3 variants. |
| `metrics-open`, `metrics-compact`, `metrics-latch`, `holographic-open`, `retain-open`, `verification-open` | Read proven selector/usage and bound in-home `db_path` or effective config when applicable. Telemetry counter migration reads the entry metadata version; compaction must not manufacture an exported package file; latch cleanup uses only legitimate day context. No token exchange, telemetry send, memory upload, or verification run. Other-stores §3. |

## 2. Sequences

Read each line left to right with TO’s guards. Phases of one ID use the same membership variant. Never run a slot merely because it appears.

| Pass | Phase semantics |
|---|---|
| config-migration | `entry` handles missing config and pre-stamp evidence; `outgoing` runs only on the first actually stamped outgoing document. `qualify` captures eligibility at the original rung; `effect` applies its successful side effect inline through 1.0.0, or drains it from the queued successful effects before stamp from 1.0.1. `save-N` means apply canonicalization **only if** rung N would persist; represent sparse reread on the staged working document before the next rung. `final` applies only to a real final save. This does not manufacture a YAML write for a file-only rung. |
| state-open | `before/sidecars` secure actual files before/after journal choice. `base/columns/deferred` are initial tables, column reconciliation and final triggers/indexes. `detach/ensure` are the incapable/stale and capable FTS arms. `attempt/retry` bracket conditional title-conflict repair. Fresh seed and existing ladder are exclusive. `initial` stamps in the tagged ladder or post-init slot; `reprobe` follows a claimed rebuild whose completion enables post-init settlement. Where the initial stamp belongs to the existing-version ladder, repeat the open on the newly initialized image to settle empty FTS, without reseeding fresh markers. Drain applicable UID, refusal and claimed W/T work without resetting existing markers; F07 suppresses only duplicate T chunks after a proved same-invocation rung-30 rebuild. Native C is unavailable offline; evaluate F05 independently. F06 checks only a cursor the reached consumer reads, after any full rebuild that supersedes it. Historical empty alignment follows the two-open settled reference (state-fts §3). Generation records holder initialization, not queue completion. |
| board-open | `base`, `worker-pid`, `tasks`, `indexes-notify`, `rest` partition TO declarations at actual first-add fills. Keep which columns this connection added. No fill on a previously existing NULL/default. |
| executions-open | `base` first CREATE, `indexes` post-widen indexes, `tail` dependent indexes only after the relevant columns, `incidents` separate incidents initializer on the same staged DB if used. Not a second widen. |
| metrics-open | `bootstrap` creates telemetry_state and reads entry version; `finish` applies remaining declarations and final stamp after the counter rung. |
| route-load | `early` before stale evaluation through 1.0.0. From 1.0.1 use `locked` before stale evaluation. Gateway startup owns the store lock. For each stale entry the captured-owner slot excludes local receipt targets; use the receipt verdict before testing capture, then generic peer fallback (§6). All import/normalize/origin slots share DB, held rows and the same mirror snapshot. |
| room-handoff | `start` fences/copies/receipts eligible root rooms; `ready` repeats only unresolved work after the destination is ready. Both use the same staged source/destination pair, not two copies of a room (`v0.22.6:gateway/hosted_rooms_gateway_import.py:49–97,120–183`). |
| room-attachments | `columns` installs declarations remembering whether catalog_name was added; `first-add-fill` folds names in 512-row pages only on that addition; `indexes` installs the remaining indexes (`v0.22.1:gateway/hosted_room_attachments.py:354–414`). |
| pool-open | `probe` detects bad ranks without losing original raw type or token; `persist` densely ranks the final owner set after pruning, conditional on actual target save. |

```sequence pass=left-core
0.21.6..1.0.2: left-core-preserve-scope left-core-record-existing-install
```

```sequence pass=plugin-receipts
0.21.6..1.0.2: plugins-nest-catalog-record
```

```sequence pass=skills-stock
0.20.1..1.0.2: skills-clean-bundled-provenance
```

```sequence pass=seed-profile-env
0.20.1..1.0.2: dotenv-seed-profile
```

```sequence pass=config-backups
0.21.2..0.23.1: config-backups-relocate
0.23.2..1.0.2: config-backups-relocate config-backups-permissions
```

```sequence pass=config-migration
0.20.1: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-15 config-turns-canonicalize/save-15 config-model-canonicalize/save-15 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.20.2..0.20.4: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-15 config-turns-canonicalize/save-15 config-model-canonicalize/save-15 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.20.5: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-15 config-turns-canonicalize/save-15 config-model-canonicalize/save-15 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.20.6..0.21.0: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.21.1: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.21.2: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.21.3: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.21.4: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-13 config-turns-canonicalize/save-13 config-model-canonicalize/save-13 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-21 config-turns-canonicalize/save-21 config-model-canonicalize/save-21 config-rung-23 config-turns-canonicalize/save-23 config-model-canonicalize/save-23 config-rung-25 config-turns-canonicalize/save-25 config-model-canonicalize/save-25 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-31 config-turns-canonicalize/save-31 config-model-canonicalize/save-31 config-rung-32 config-turns-canonicalize/save-32 config-model-canonicalize/save-32 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.21.5: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.21.6..0.22.2: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-rung-47 config-turns-canonicalize/save-47 config-model-canonicalize/save-47 config-rung-48 config-turns-canonicalize/save-48 config-model-canonicalize/save-48 config-rung-49 config-turns-canonicalize/save-49 config-model-canonicalize/save-49 config-rung-50 config-turns-canonicalize/save-50 config-model-canonicalize/save-50 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.22.1..0.22.5: dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-rung-47 config-turns-canonicalize/save-47 config-model-canonicalize/save-47 config-rung-48 config-turns-canonicalize/save-48 config-model-canonicalize/save-48 config-rung-49 config-turns-canonicalize/save-49 config-model-canonicalize/save-49 config-rung-50 config-turns-canonicalize/save-50 config-model-canonicalize/save-50 config-rung-51 config-turns-canonicalize/save-51 config-model-canonicalize/save-51 config-mcp-disable-suspicious config-stamp-advance config-turns-canonicalize/final config-model-canonicalize/final
0.22.6..0.23.0: config-first-stamp/entry dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-rung-47 config-turns-canonicalize/save-47 config-model-canonicalize/save-47 config-rung-48 config-turns-canonicalize/save-48 config-model-canonicalize/save-48 config-rung-49 config-turns-canonicalize/save-49 config-model-canonicalize/save-49 config-rung-50 config-turns-canonicalize/save-50 config-model-canonicalize/save-50 config-rung-51 config-turns-canonicalize/save-51 config-model-canonicalize/save-51 config-rung-52 config-turns-canonicalize/save-52 config-model-canonicalize/save-52 config-mcp-disable-suspicious config-stamp-advance config-first-stamp/outgoing config-turns-canonicalize/final config-model-canonicalize/final
0.23.1..0.23.2: config-first-stamp/entry dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-rung-47 config-turns-canonicalize/save-47 config-model-canonicalize/save-47 config-rung-48 config-turns-canonicalize/save-48 config-model-canonicalize/save-48 config-rung-49 config-turns-canonicalize/save-49 config-model-canonicalize/save-49 config-rung-50 config-turns-canonicalize/save-50 config-model-canonicalize/save-50 config-rung-51 config-turns-canonicalize/save-51 config-model-canonicalize/save-51 config-rung-52 config-turns-canonicalize/save-52 config-model-canonicalize/save-52 config-rung-53 config-turns-canonicalize/save-53 config-model-canonicalize/save-53 config-mcp-disable-suspicious config-stamp-advance config-first-stamp/outgoing config-turns-canonicalize/final config-model-canonicalize/final
0.23.3..0.23.5: config-first-stamp/entry dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-rung-47 config-turns-canonicalize/save-47 config-model-canonicalize/save-47 config-rung-48 config-turns-canonicalize/save-48 config-model-canonicalize/save-48 config-rung-49 config-turns-canonicalize/save-49 config-model-canonicalize/save-49 config-rung-50 config-turns-canonicalize/save-50 config-model-canonicalize/save-50 config-rung-51 config-turns-canonicalize/save-51 config-model-canonicalize/save-51 config-rung-52 config-turns-canonicalize/save-52 config-model-canonicalize/save-52 config-rung-53 config-turns-canonicalize/save-53 config-model-canonicalize/save-53 config-rung-54 config-turns-canonicalize/save-54 config-model-canonicalize/save-54 config-mcp-disable-suspicious config-stamp-advance config-first-stamp/outgoing config-turns-canonicalize/final config-model-canonicalize/final
0.23.6: config-first-stamp/entry dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-rung-47 config-turns-canonicalize/save-47 config-model-canonicalize/save-47 config-rung-48 config-turns-canonicalize/save-48 config-model-canonicalize/save-48 config-rung-49 config-turns-canonicalize/save-49 config-model-canonicalize/save-49 config-rung-50 config-turns-canonicalize/save-50 config-model-canonicalize/save-50 config-rung-51 config-turns-canonicalize/save-51 config-model-canonicalize/save-51 config-rung-52 config-turns-canonicalize/save-52 config-model-canonicalize/save-52 config-rung-53 config-turns-canonicalize/save-53 config-model-canonicalize/save-53 config-rung-54 config-turns-canonicalize/save-54 config-model-canonicalize/save-54 config-rung-55 config-turns-canonicalize/save-55 config-model-canonicalize/save-55 config-rung-56 config-turns-canonicalize/save-56 config-model-canonicalize/save-56 config-mcp-disable-suspicious config-stamp-advance config-first-stamp/outgoing config-turns-canonicalize/final config-model-canonicalize/final
1.0.0: config-first-stamp/entry dotenv-normalize-lines config-rung-12 config-turns-canonicalize/save-12 config-model-canonicalize/save-12 config-rung-14 config-turns-canonicalize/save-14 config-model-canonicalize/save-14 config-rung-16 config-turns-canonicalize/save-16 config-model-canonicalize/save-16 config-rung-17 config-turns-canonicalize/save-17 config-model-canonicalize/save-17 config-rung-29 config-turns-canonicalize/save-29 config-model-canonicalize/save-29 config-rung-33 config-turns-canonicalize/save-33 config-model-canonicalize/save-33 config-rung-34 config-turns-canonicalize/save-34 config-model-canonicalize/save-34 config-rung-35 config-turns-canonicalize/save-35 config-model-canonicalize/save-35 config-rung-36 config-turns-canonicalize/save-36 config-model-canonicalize/save-36 config-rung-37 config-turns-canonicalize/save-37 config-model-canonicalize/save-37 config-rung-38 config-turns-canonicalize/save-38 config-model-canonicalize/save-38 config-rung-39 config-turns-canonicalize/save-39 config-model-canonicalize/save-39 config-rung-40 config-turns-canonicalize/save-40 config-model-canonicalize/save-40 config-rung-41/qualify config-rung-41/effect config-turns-canonicalize/save-41 config-model-canonicalize/save-41 config-rung-42 config-turns-canonicalize/save-42 config-model-canonicalize/save-42 config-rung-43 config-turns-canonicalize/save-43 config-model-canonicalize/save-43 config-rung-44 config-turns-canonicalize/save-44 config-model-canonicalize/save-44 config-rung-45 config-turns-canonicalize/save-45 config-model-canonicalize/save-45 config-rung-46 config-turns-canonicalize/save-46 config-model-canonicalize/save-46 config-rung-47 config-turns-canonicalize/save-47 config-model-canonicalize/save-47 config-rung-48 config-turns-canonicalize/save-48 config-model-canonicalize/save-48 config-rung-49 config-turns-canonicalize/save-49 config-model-canonicalize/save-49 config-rung-50 config-turns-canonicalize/save-50 config-model-canonicalize/save-50 config-rung-51 config-turns-canonicalize/save-51 config-model-canonicalize/save-51 config-rung-52 config-turns-canonicalize/save-52 config-model-canonicalize/save-52 config-rung-53 config-turns-canonicalize/save-53 config-model-canonicalize/save-53 config-rung-54 config-turns-canonicalize/save-54 config-model-canonicalize/save-54 config-rung-55 config-turns-canonicalize/save-55 config-model-canonicalize/save-55 config-rung-56 config-turns-canonicalize/save-56 config-model-canonicalize/save-56 config-rung-57 config-turns-canonicalize/save-57 config-model-canonicalize/save-57 config-mcp-disable-suspicious config-stamp-advance config-first-stamp/outgoing config-turns-canonicalize/final config-model-canonicalize/final
1.0.1..1.0.2: config-first-stamp/entry dotenv-normalize-lines config-rung-12 config-rung-14 config-rung-16 config-rung-17 config-rung-29 config-rung-33 config-rung-34 config-rung-35 config-rung-36 config-rung-37 config-rung-38 config-rung-39 config-rung-40 config-rung-41/qualify config-rung-42 config-rung-43 config-rung-44 config-rung-45 config-rung-46 config-rung-47 config-rung-48 config-rung-49/qualify config-rung-50 config-rung-51 config-rung-52 config-rung-53 config-rung-54 config-rung-55 config-rung-56 config-rung-57 config-mcp-disable-suspicious config-rung-41/effect config-rung-49/effect config-stamp-advance config-first-stamp/outgoing config-turns-canonicalize/final config-model-canonicalize/final
```

```sequence pass=protected-model
0.21.1..1.0.2: config-model-snapshot-restore
```

```sequence pass=plugin-defaults
0.23.2..1.0.2: plugins-record-settled-defaults
```

```sequence pass=multiplex-summary
0.21.5..1.0.2: multiplex-consume-notice
```

```sequence pass=relay-exporters
0.21.4..1.0.2: relay-convert-exporters
```

```sequence pass=dotenv-start
0.20.1..1.0.2: dotenv-repair-encoding
```

```sequence pass=stock-persona
0.20.1..1.0.2: soul-replace-stock
```

```sequence pass=skill-sync
0.20.1..0.21.5: skills-import-sync-state
```

```sequence pass=checkpoint-open
0.20.1..0.22.7: checkpoints-archive-legacy
0.23.0..1.0.2: checkpoints-archive-legacy checkpoints-refresh-excludes
```

```sequence pass=container-intent
0.20.1..1.0.2: gateway-seed-container-intent
```

```sequence pass=gateway-intent
0.23.6..1.0.2: gateway-persist-run-intent
```

```sequence pass=multiplex-default
0.21.5..1.0.2: multiplex-persist-default
```

```sequence pass=auth-open
0.20.1..1.0.2: auth-normalize-envelope auth-normalize-nous-url auth-normalize-suppression
```

```sequence pass=custom-pool-key
0.20.6..1.0.2: pool-merge-custom-key
```

```sequence pass=pool-open
0.20.1..0.21.0: pool-normalize-auth-type pool-strip-borrowed-secrets pool-reconcile-seeds pool-seed-custom pool-prune-borrowed-grants pool-normalize-priorities
0.21.1..1.0.0: oauth-consolidate-forks pool-normalize-auth-type pool-strip-borrowed-secrets pool-reconcile-seeds pool-seed-custom pool-prune-borrowed-grants pool-normalize-priorities
1.0.1..1.0.2: oauth-consolidate-forks pool-normalize-priorities/probe pool-normalize-auth-type pool-strip-borrowed-secrets pool-reconcile-seeds pool-seed-custom pool-prune-borrowed-grants pool-normalize-priorities/persist
```

```sequence pass=custom-address
0.23.2..1.0.2: pool-bind-custom-address
```

```sequence pass=pairing-open
0.20.1..1.0.2: pairing-merge-directories
```

```sequence pass=capture-client-evidence-open
1.0.1..1.0.2: mcp-capture-client-evidence
```

```sequence pass=normalize-client-method-open
0.20.2..1.0.2: mcp-normalize-client-method
```

```sequence pass=bind-refresh-issuer-open
0.21.3..1.0.2: mcp-bind-refresh-issuer
```

```sequence pass=vault-key
0.21.2..1.0.2: vault-file-key-mode
```

```sequence pass=proxy-mode
0.20.1..1.0.2: proxy-directory-mode
```

```sequence pass=state-open
0.20.1..0.21.0: state-journal-mode state-declared-schema/base state-declared-schema/columns routing-heal-primary-key state-usage-primary-key state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version fts-stamp-layout/initial state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-reconcile-search-schema/ensure fts-reconcile-cjk fts-narrow-update-triggers fts-finish-rebuild fts-finish-cjk-rebuild
0.21.1..0.21.2: state-journal-mode state-declared-schema/base state-declared-schema/columns routing-heal-primary-key state-usage-primary-key state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version state-rung-30 fts-stamp-layout/initial state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-bound-tool-output fts-reconcile-search-schema/ensure fts-reconcile-cjk fts-narrow-update-triggers state-file-generation fts-finish-rebuild fts-finish-cjk-rebuild
0.21.3: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base state-declared-schema/columns routing-heal-primary-key state-usage-primary-key state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version state-rung-30 fts-stamp-layout/initial state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-bound-tool-output fts-reconcile-search-schema/ensure fts-reconcile-cjk fts-narrow-update-triggers state-file-generation fts-finish-rebuild fts-finish-cjk-rebuild
0.21.4..0.21.5: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base state-declared-schema/columns routing-heal-primary-key state-usage-primary-key state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version state-rung-30 fts-stamp-layout/initial state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-align-word-source fts-reconcile-search-schema/ensure fts-reconcile-cjk fts-narrow-update-triggers state-file-generation fts-finish-rebuild fts-finish-cjk-rebuild
0.21.6..0.22.1: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base state-declared-schema/columns routing-heal-primary-key state-usage-primary-key state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version messages-uid-backfill state-rung-30 fts-stamp-layout/initial state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-align-word-source fts-reconcile-search-schema/ensure fts-reconcile-cjk fts-narrow-update-triggers state-file-generation fts-finish-rebuild fts-finish-cjk-rebuild
0.22.3..0.23.0: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base state-declared-schema/columns routing-heal-primary-key state-usage-primary-key state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version messages-uid-backfill state-rung-30 state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-align-word-source fts-reconcile-search-schema/ensure fts-reconcile-cjk fts-narrow-update-triggers fts-stamp-layout/initial state-file-generation fts-finish-rebuild fts-finish-cjk-rebuild fts-stamp-layout/reprobe
0.23.1: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base fts-retire-cjk state-declared-schema/columns routing-heal-primary-key state-usage-primary-key state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version state-rung-33 messages-uid-backfill state-rung-30 state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-align-word-source fts-reconcile-search-schema/ensure fts-narrow-update-triggers fts-stamp-layout/initial messages-refusal-tail state-file-generation fts-finish-rebuild fts-stamp-layout/reprobe
0.23.2..0.23.5: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base fts-retire-cjk state-declared-schema/columns routing-heal-primary-key state-usage-primary-key sessions-reset-delegate-heal state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version state-rung-33 messages-uid-backfill state-rung-30 state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-align-word-source fts-reconcile-search-schema/ensure fts-narrow-update-triggers fts-stamp-layout/initial messages-refusal-tail state-file-generation fts-finish-rebuild fts-stamp-layout/reprobe
0.23.6: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base fts-retire-cjk state-declared-schema/columns routing-heal-primary-key state-usage-primary-key sessions-reset-delegate-heal state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version state-rung-33 state-rung-34 messages-uid-backfill state-rung-30 state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-align-word-source fts-reconcile-search-schema/ensure fts-narrow-update-triggers fts-stamp-layout/initial messages-refusal-tail state-file-generation fts-finish-rebuild fts-stamp-layout/reprobe
1.0.0..1.0.2: state-file-mode/before state-journal-mode state-file-mode/sidecars state-declared-schema/base fts-retire-cjk state-declared-schema/columns routing-heal-primary-key state-usage-primary-key sessions-reset-delegate-heal state-declared-schema/deferred messages-null-active fts-reconcile-search-schema/detach state-fresh-version state-rung-33 state-rung-34 state-rung-35 messages-uid-backfill state-rung-30 state-version-advance state-title-unique/attempt sessions-duplicate-titles state-title-unique/retry fts-align-word-source fts-reconcile-search-schema/ensure fts-narrow-update-triggers fts-stamp-layout/initial messages-refusal-tail state-file-generation fts-finish-rebuild fts-stamp-layout/reprobe
```

```sequence pass=board-open
0.20.1..0.23.6: kanban-declared-schema/base kanban-copy-failure-count kanban-declared-schema/worker-pid kanban-copy-failure-error kanban-declared-schema/tasks kanban-declared-schema/indexes-notify kanban-notify-delivery-mode kanban-declared-schema/rest kanban-synthesize-running-run kanban-event-kind-rename kanban-rebuild-drifted-ids
1.0.0..1.0.2: kanban-declared-schema/base kanban-copy-failure-count kanban-declared-schema/worker-pid kanban-copy-failure-error kanban-declared-schema/tasks kanban-scheduled-deadlines kanban-declared-schema/indexes-notify kanban-notify-delivery-mode kanban-declared-schema/rest kanban-synthesize-running-run kanban-event-kind-rename kanban-rebuild-drifted-ids kanban-non-heartbeat-index
```

```sequence pass=projects-open
0.20.1..1.0.2: projects-declared-schema
```

```sequence pass=executions-open
0.20.1..0.21.0: executions-declared-schema/base executions-declared-schema/indexes executions-declared-schema/tail executions-declared-schema/incidents
0.21.1: executions-declared-schema/base executions-handoff-columns executions-declared-schema/indexes executions-occurrence-column executions-declared-schema/tail executions-declared-schema/incidents
0.21.2..0.21.5: executions-declared-schema/base executions-handoff-columns executions-declared-schema/indexes executions-delivery-outcome executions-occurrence-column executions-declared-schema/tail executions-declared-schema/incidents
0.21.6..0.22.5: executions-declared-schema/base executions-handoff-columns executions-declared-schema/indexes executions-delivery-outcome executions-occurrence-column executions-progress-column executions-declared-schema/tail executions-declared-schema/incidents
0.22.6..1.0.2: executions-declared-schema/base executions-widen-status executions-handoff-columns executions-declared-schema/indexes executions-delivery-outcome executions-occurrence-column executions-progress-column executions-declared-schema/tail executions-declared-schema/incidents
```

```sequence pass=deliveries-open
0.21.1..0.21.3: deliveries-declared-schema
0.21.4..1.0.2: deliveries-widen-status delivery-tombstones-widen-status deliveries-declared-schema
```

```sequence pass=notepad-open
0.20.1..1.0.2: notepad-declared-schema
```

```sequence pass=api-compaction
0.22.1..1.0.2: admissions-compact-api-payload
```

```sequence pass=responses-open
0.20.1..0.22.2: response-schema
0.22.1..1.0.2: response-schema response-replay-settlement response-admission-settlement response-constructor-retention
```

```sequence pass=idempotency-open
0.21.0..1.0.2: runs-idempotency-schema
```

```sequence pass=verification-open
0.20.1..1.0.2: verification-schema
```

```sequence pass=discord-open
0.20.1..1.0.2: discord-recovery-schema
```

```sequence pass=holographic-open
0.20.1..0.21.6: holographic-schema
```

```sequence pass=retain-open
0.20.1..0.23.5: retaindb-queue-schema
```

```sequence pass=metrics-open
0.20.1..1.0.2: metrics-schema/bootstrap metrics-counter-resource-key metrics-schema/finish
```

```sequence pass=metrics-compact
0.21.6..1.0.2: metrics-exported-body-compaction
```

```sequence pass=metrics-latch
1.0.0..1.0.2: metrics-daily-latch-keys
```

```sequence pass=welcome-guest
0.22.0..0.22.2: onboarding-latch-first-install welcome-settle-reservation nous-grandfather-welcome-guest welcome-mark-machine
0.22.1..0.22.4: welcome-settle-reservation nous-grandfather-welcome-guest welcome-mark-machine
0.22.5..1.0.2: onboarding-latch-first-install welcome-settle-reservation
```

```sequence pass=resume-import
0.20.6..1.0.2: sessions-stranded-lineage
```

```sequence pass=owner-boot
0.20.6..0.22.1: sessions-owner-profile
0.22.3..0.22.5: sessions-owner-profile sessions-compression-source local-adopt-untracked-compression
0.22.6..0.23.5: sessions-owner-profile sessions-compression-source gateway-release-handed-off-receipts gateway-displace-superseded-bot-title local-adopt-untracked-compression
0.23.6..1.0.2: sessions-owner-profile sessions-compression-source gateway-release-handed-off-receipts gateway-displace-superseded-bot-title local-adopt-untracked-compression gateway-forget-finished-closes
```

```sequence pass=reset-reopen
0.20.1..1.0.2: sessions-reset-child-marker
```

```sequence pass=route-load
0.20.1..0.22.1: routing-import-mirror routing-normalize-entry routing-heal-ended-peer
0.22.3..0.22.5: routing-import-mirror routing-normalize-entry routing-strip-retired-mirror/early routing-heal-ended-peer
0.22.6..0.23.5: routing-import-mirror routing-normalize-entry routing-restore-origin routing-strip-retired-mirror/early routing-heal-ended-peer
0.23.6..1.0.0: routing-import-mirror routing-normalize-entry routing-restore-origin routing-strip-retired-mirror/early routing-restore-captured-owner routing-heal-ended-peer
1.0.1..1.0.2: routing-import-mirror routing-normalize-entry routing-restore-origin routing-strip-retired-mirror/locked routing-restore-captured-owner routing-heal-ended-peer
```

```sequence pass=slack-adoption
0.20.1..1.0.2: routing-adopt-slack-peer
```

```sequence pass=native-adoption
0.22.1..1.0.2: local-adopt-legacy-session
```

```sequence pass=telegram-open
0.20.1..0.21.0: telegram-topics-v2
0.21.1..1.0.2: telegram-topics-v3
```

```sequence pass=delivery-ledger
0.20.1..0.20.5: delivery-create-base
0.20.6..1.0.2: delivery-create-base delivery-add-adapter-profile
```

```sequence pass=room-open
0.21.0..0.21.3: rooms-reconcile-authority
0.21.4..0.22.7: rooms-reconcile-authority rooms-import-pre-isolation
0.23.0..1.0.2: rooms-reconcile-authority rooms-import-pre-isolation rooms-router-claims-schema
```

```sequence pass=room-handoff
0.22.6..1.0.2: rooms-handoff-standalone/start rooms-handoff-standalone/ready
```

```sequence pass=room-driver
0.21.0..1.0.2: rooms-driver-schema
```

```sequence pass=room-replica
0.21.0..1.0.2: rooms-replica-schema
```

```sequence pass=room-policy
0.21.0..1.0.2: rooms-policy-schema
```

```sequence pass=room-replay
0.21.0..1.0.2: rooms-policy-replay
```

```sequence pass=room-attachments
0.22.1..1.0.2: rooms-attachment-schema/columns rooms-attachment-schema/first-add-fill rooms-attachment-schema/indexes
```

```sequence pass=room-work
0.22.1..1.0.0: rooms-work-source-schema rooms-work-pending-schema
1.0.1..1.0.2: rooms-work-source-schema rooms-work-authority-v3
```

```sequence pass=room-adopt
0.21.0..1.0.2: rooms-adopt-legacy-authority
```

```sequence pass=mail-drain
0.21.4..0.23.6: cron-mail-disposition
1.0.0..1.0.2: cron-mail-disposition cron-mail-settle-suppression
```

```sequence pass=jobs-load
0.20.1..0.21.5: jobs-container
0.21.6..1.0.2: jobs-container jobs-repeat-completed
```

```sequence pass=jobs-scan
0.20.1..0.20.5: jobs-legacy-id jobs-schedule-object jobs-invalid-run-times jobs-honor-pause jobs-missing-next-slot jobs-offset-reanchor
0.20.6..1.0.2: jobs-legacy-id jobs-schedule-object jobs-invalid-run-times jobs-honor-pause jobs-missing-next-slot jobs-offset-reanchor jobs-expression-reanchor
```

```sequence pass=jobs-desktop
0.20.3..1.0.2: jobs-pause-legacy-bot-routines
```

```sequence pass=jobs-redact
0.23.2..1.0.2: jobs-scrub-retained-errors
```

```sequence pass=suggestions-save
0.20.1..1.0.2: suggestions-list-envelope
```

```sequence pass=notify-identity
0.20.1..1.0.2: kanban-notify-identity-fill
```

```sequence pass=tui-reclaim
0.23.1..1.0.2: kanban-tui-subscription-reclaim
```

```sequence pass=worker-retag
0.20.1..0.22.2: sessions-kanban-worker-source
```

```sequence pass=acp-cwd
0.21.4..1.0.2: sessions-acp-cwd
```

```sequence pass=project-roots
0.20.1..1.0.2: sessions-project-root
```

```sequence pass=display-read
0.21.2..1.0.2: messages-display-slots
```

```sequence pass=setup-adopt
0.21.5: setup-adopt-named-profile
```

```sequence pass=returning-user
0.21.6..0.21.7: setup-latch-returning-user
```

```sequence pass=desktop-lift
0.21.2..1.0.2: desktop-lift-profile-plugins
```

In `model-files`, `models-create-root` is a formal no-op at every target: an unforced start reaches
`models_dir().mkdir` only after `staged_models()` found a servable model in that very directory, so it
exists already (`v2026.9.7:hermes_cli/local_runtime/bootstrap.py:79–81,188–190,233–235`; `v0.21.6` same
file `:136–138,419,455`; `v1.0.2` `:137–139,427,463`). From 0.21.6 the directories `models/` and
`models/assets/` that adoption needs are made by `models-adopt-profile-ggufs` itself, inside its per-file
try and before the rename (`v0.21.6:hermes_cli/local_runtime/bootstrap.py:109–130`), not by this routine.

```sequence pass=model-files
0.21.1..0.21.5: models-create-root
0.21.6..1.0.2: models-create-root models-adopt-profile-ggufs
```

```sequence pass=dashboard-scan-snapshot
0.20.4..1.0.2: achievements-relocate-snapshot
```

```sequence pass=dashboard-scan-checkpoint
0.20.4..1.0.2: achievements-relocate-checkpoint
```

```sequence pass=dashboard-state
0.20.4..1.0.2: achievements-relocate-state
```

```sequence pass=home-ensure
0.20.1..1.0.2: home-create-skeleton
```

```sequence pass=install-identity
0.20.4..0.20.6: install-create-id
0.21.0..1.0.2: install-publish-identity
```

```sequence pass=prompt-index
0.20.1..1.0.2: skills-create-index
```

```sequence pass=channel-index
0.20.1..1.0.2: gateway-create-directory
```

```sequence pass=boot-record
0.21.6..1.0.2: bootstrap-record-result
```

## 3. Pass order

Step-major order across homes: finish all selected homes for A before B. Root-scoped coordinators traverse only the named family, once; root first, then sorted named homes when the target resolver does not specify another order. Independent accesses have no real global scheduler; their ordering here breaks ties, not proof Hermes starts every surface. `each-home` includes root; do not visit the root shared DB again for each profile. Before targeting a multi-datum pass with a later-level input, test **each output**; reading an ahead datum is not permission to rewrite it.

```order
0.20.1: home-ensure skills-stock seed-profile-env config-migration dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open pool-open pairing-open proxy-mode state-open board-open projects-open executions-open notepad-open responses-open verification-open discord-open holographic-open retain-open metrics-open reset-reopen route-load slack-adoption telegram-open delivery-ledger jobs-load jobs-scan suggestions-save notify-identity worker-retag project-roots prompt-index channel-index
0.20.2: home-ensure skills-stock seed-profile-env config-migration dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open pool-open pairing-open normalize-client-method-open proxy-mode state-open board-open projects-open executions-open notepad-open responses-open verification-open discord-open holographic-open retain-open metrics-open reset-reopen route-load slack-adoption telegram-open delivery-ledger jobs-load jobs-scan suggestions-save notify-identity worker-retag project-roots prompt-index channel-index
0.20.3: home-ensure skills-stock seed-profile-env config-migration dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open pool-open pairing-open normalize-client-method-open proxy-mode state-open board-open projects-open executions-open notepad-open responses-open verification-open discord-open holographic-open retain-open metrics-open reset-reopen route-load slack-adoption telegram-open delivery-ledger jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag project-roots prompt-index channel-index
0.20.4..0.20.5: home-ensure skills-stock seed-profile-env config-migration dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open pool-open pairing-open normalize-client-method-open proxy-mode install-identity state-open board-open projects-open executions-open notepad-open responses-open verification-open discord-open holographic-open retain-open metrics-open reset-reopen route-load slack-adoption telegram-open delivery-ledger jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag project-roots dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index
0.20.6: home-ensure skills-stock seed-profile-env config-migration dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open custom-pool-key pool-open pairing-open normalize-client-method-open proxy-mode install-identity state-open board-open projects-open executions-open notepad-open responses-open verification-open discord-open holographic-open retain-open metrics-open resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag project-roots dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index
0.21.0: home-ensure skills-stock seed-profile-env config-migration dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open custom-pool-key pool-open pairing-open normalize-client-method-open proxy-mode install-identity state-open board-open projects-open executions-open notepad-open responses-open idempotency-open verification-open discord-open holographic-open retain-open metrics-open resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag project-roots dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index
0.21.1: home-ensure skills-stock seed-profile-env config-migration protected-model dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open custom-pool-key pool-open pairing-open normalize-client-method-open proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open holographic-open retain-open metrics-open resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag project-roots dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state model-files prompt-index channel-index
0.21.2: home-ensure skills-stock seed-profile-env config-backups config-migration protected-model dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open custom-pool-key pool-open pairing-open normalize-client-method-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open holographic-open retain-open metrics-open resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag project-roots display-read desktop-lift dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state model-files prompt-index channel-index
0.21.3: home-ensure skills-stock seed-profile-env config-backups config-migration protected-model dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open holographic-open retain-open metrics-open resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag project-roots display-read desktop-lift dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state model-files prompt-index channel-index
0.21.4: home-ensure skills-stock seed-profile-env config-backups config-migration protected-model relay-exporters dotenv-start stock-persona skill-sync checkpoint-open container-intent auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open holographic-open retain-open metrics-open resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag acp-cwd project-roots display-read desktop-lift dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state model-files prompt-index channel-index
0.21.5: home-ensure skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona skill-sync checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open holographic-open retain-open metrics-open resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag acp-cwd project-roots display-read setup-adopt desktop-lift dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state model-files prompt-index channel-index
0.21.6: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open holographic-open retain-open metrics-open metrics-compact resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag acp-cwd project-roots display-read returning-user desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.21.7: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open retain-open metrics-open metrics-compact resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag acp-cwd project-roots display-read returning-user desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.22.0..0.22.2: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open responses-open idempotency-open verification-open discord-open retain-open metrics-open metrics-compact welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity worker-retag acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.22.1..0.22.4: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open retain-open metrics-open metrics-compact welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.22.5: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open retain-open metrics-open metrics-compact welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.22.6..0.23.0: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open retain-open metrics-open metrics-compact welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-handoff room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.23.1: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open retain-open metrics-open metrics-compact welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-handoff room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop suggestions-save notify-identity tui-reclaim acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.23.2..0.23.5: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model plugin-defaults multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent multiplex-default auth-open custom-pool-key pool-open custom-address pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open retain-open metrics-open metrics-compact welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-handoff room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop jobs-redact suggestions-save notify-identity tui-reclaim acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
0.23.6: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model plugin-defaults multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent gateway-intent multiplex-default auth-open custom-pool-key pool-open custom-address pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open metrics-open metrics-compact welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-handoff room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop jobs-redact suggestions-save notify-identity tui-reclaim acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
1.0.0: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model plugin-defaults multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent gateway-intent multiplex-default auth-open custom-pool-key pool-open custom-address pairing-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open metrics-open metrics-compact metrics-latch welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-handoff room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop jobs-redact suggestions-save notify-identity tui-reclaim acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
1.0.1..1.0.2: home-ensure left-core plugin-receipts skills-stock seed-profile-env config-backups config-migration protected-model plugin-defaults multiplex-summary relay-exporters dotenv-start stock-persona checkpoint-open container-intent gateway-intent multiplex-default auth-open custom-pool-key pool-open custom-address pairing-open capture-client-evidence-open normalize-client-method-open bind-refresh-issuer-open vault-key proxy-mode install-identity state-open board-open projects-open executions-open deliveries-open notepad-open api-compaction responses-open idempotency-open verification-open discord-open metrics-open metrics-compact metrics-latch welcome-guest resume-import owner-boot reset-reopen route-load slack-adoption native-adoption telegram-open delivery-ledger room-open room-handoff room-driver room-replica room-policy room-replay room-attachments room-work room-adopt mail-drain jobs-load jobs-scan jobs-desktop jobs-redact suggestions-save notify-identity tui-reclaim acp-cwd project-roots display-read desktop-lift model-files dashboard-scan-snapshot dashboard-scan-checkpoint dashboard-state prompt-index channel-index boot-record
```

### Constraints and input timing

- **delivery-ledger** — Run the enabled sweep initializer only in the proved process-home placement, after state and optional Telegram opens. For the direct opener apply persistent journal setup before CREATE and the additive profile repair, even on an already settled table. A sweep does not require existing obligations (`v2026.8.3:gateway/run.py:10242`, `v2026.8.3:gateway/delivery_ledger.py:92–114,259`, `v2026.8.27:gateway/delivery_ledger.py:113–136`).
- **model-files** — Resolve enabled runtime before ensuring directories. Only the later adoption branch moves files (`v2026.9.7:hermes_cli/local_runtime/bootstrap.py:181–234`, `v0.21.6:hermes_cli/local_runtime/bootstrap.py:408–455`).
- **boot-record** — Run last, after channel-index (prompt-index performs no offline write, so nothing waits on it), and attest only work actually completed. `v0.21.6:hermes_cli/boot_bootstrap.py:105–134`.
- **channel-index** — Run after route resolution, before any final receipt. Prompt completion is a tie-breaker, not a source of channel data. `v2026.8.3:gateway/channel_directory.py:142–209`.
- **prompt-index** — No offline write (F2=A): the slot is kept so the membership and version spans stay visible; it stages nothing, produces no receipt and never assumes a stock file was installed. `v2026.8.3:agent/prompt_builder.py:1352–1447`.
- **install-identity** — Capture historical identity first and publish on actual demand immediately before state-open, not after room decisions. The shared helper succeeds the dashboard at `v2026.8.31:hermes_cli/install_identity.py:74–126`. `v2026.8.18:hermes_cli/web_server.py:3337–3368`.
- **home-ensure** — Freeze the original roster and legacy paths before ensuring directories; run this before update writers. `v2026.8.3:hermes_cli/config.py:867–934`.
- **config-migration** — config-first-stamp, config-rung-52, config-rung-55: credentials dotenv, gateway platform config; split-use registry | After appropriate dotenv preparation; read original config/eligibility **before** publishing a stamp, not result of left-core installation. `v0.22.6:hermes_cli/config_migrations_browser.py:12–201`; `v1.0.2:hermes_cli/left_core_migration/migrate.py:130–143`. ([config §4](config.md)).
- **config-migration** — config-rung-13, config-rung-49, config-stamp-advance: credentials dotenv | After dotenv-normalize-lines at the tagged migration-entry position. #13 empties, #49 deletes; #49 effects precede final commit from 1.0.1. `v2026.8.3:hermes_cli/config_migrations.py:146–163`; `v1.0.2` same `:731–752`; `v1.0.1:hermes_cli/config.py:1218–1226`. ([config §4](config.md)).
- **config-migration** — config-rung-21, config-rung-45: home-layout discovered plugin trees/toolsets | Use known original installed metadata; never run third-party code or seed plugins. `v2026.8.3:hermes_cli/config_migrations.py:311–380`; `v1.0.1:hermes_cli/config_migrations.py:637ff`. ([config §4](config.md)).
- **config-migration** — config-rung-41: home-layout profile identity and SOUL | After qualifying original config rung gate, before stamp, no ordering with sibling's own stamp. `v1.0.1:hermes_cli/config_migrations.py:607–634`. ([config §4](config.md)).
- **protected-model** — config-model-snapshot-restore: home-layout update snapshot | After config pass; must be this update's preimage, not newest arbitrary snapshot. `v1.0.2:hermes_cli/backup.py:1647–1678,1706–1786`. ([config §4](config.md)).
- **pool-open** — pool-reconcile-seeds: config: provider preference/eligibility; credential and environment evidence | After dotenv preparation and known effective provider config for the original session. Never substitute launch preferences for a session snapshot. `git show cb54b6bcd6b -- agent/credential_pool.py`; `v1.0.2:agent/credential_pool.py:2351–2405,2547–2575,2662–2703`. ([credentials §4](credentials.md)).
- **welcome-guest** — nous-grandfather-welcome-guest: sessions/messages H and R; auth authority | After base/auth-normalize-envelope, preserving true source and shared identity; no generic session backfill needed merely to find a prior message. `v0.22.0:hermes_cli/welcome_trial.py:132–168`. ([credentials §4](credentials.md)). Where carried, latch before settlement (`v0.22.0:hermes_cli/free_tier_bootstrap.py:202–215`, `v1.0.2:hermes_cli/free_tier_bootstrap.py:220–234`); only through 0.22.4 is the grandfather check present.
- **custom-address, custom-pool-key, pool-open** — pool-merge-custom-key, pool-seed-custom, pool-bind-custom-address: config provider identity/URL | After eligible config-rung-12 and config-model-canonicalize; address binding after ordinary pool reconciliation; no implicit operator auth-add. `v1.0.2:agent/credential_pool.py:2730–2810`; `git grep -nE 'def (_migrate_legacy_custom_pool_key\ | entry_scoped_pool)' v1.0.2 -- '*.py'`. ([credentials §4](credentials.md)).
- **bind-refresh-issuer-open, capture-client-evidence-open, normalize-client-method-open** — mcp-capture-client-evidence, mcp-normalize-client-method, mcp-bind-refresh-issuer: config OAuth server selection or client settings | After config-rung-46 / config-mcp-disable-suspicious for configured enabled servers; capture original client evidence before any registration/wipe of that file. No network. `v1.0.1:tools/mcp/auth/storage.py:276–296,472–542`; `v1.0.2:tools/mcp/auth/storage.py:272–332`. ([credentials §4](credentials.md)).
- **mail-drain** — cron-mail-disposition: config warning policy of target home, existence of its S | After target configuration and required state opens, test actual state existence. Never create state solely to resolve mail. Execution-outcome columns before recording any proven outcome. `v1.0.2:cron/bot_chat_legacy.py:87–115`; `v1.0.2:gateway/warning_notifications.py:95`; `v1.0.0:cron/bot_chat_legacy.py:138–162`. ([cron §4](cron.md)).
- **multiplex-default** — multiplex-persist-default: config: raw root topology setting and per-profile settings; credentials: override evidence | Use effective home roster and config pass before deciding. Never turn unknown service/override status into authorization to write the default. `v1.0.2:hermes_cli/gateway_multiplex_mode.py:61–75,147–243,253–283`. ([gateway §4](gateway.md)).
- **gateway-intent** — gateway-persist-run-intent: config: multiplex and standalone topology | After applicable root seed and known topology; never synthesize an s6 slot. `v0.23.6:hermes_cli/container_boot.py:105–157,314–348`. ([gateway §4](gateway.md)).
- **route-load** — routing-restore-captured-owner: state-backfills and ladder session provenance in routed home | After sessions-owner-profile, sessions-reset-child-marker where reopening, state-rung-34 handoff marker, mirror import and origin restore; before generic peer fallback. `v0.23.6:gateway/session.py:1012–1039,1142–1160`; `v1.0.2:gateway/session_recovery.py:38–94`. ([gateway §4](gateway.md)).
- **owner-boot** — local-adopt-untracked-compression: state-backfills compression children, state-schema revisions | After base, sessions-owner-profile and sessions-compression-source, and matching local binding; before invalidating stale lineage. `v1.0.2:gateway/session_local_adoption.py:26–80`; `v1.0.2:persistence/sqlite/authority/_local.py:263–352`. ([gateway §4](gateway.md)).
- **owner-boot** — gateway-forget-finished-closes: local-adopt-untracked-compression | After adoption (which selects a receipt by its stored close and may move its tip), before any receipt restore. `v0.23.6:gateway/session_local_startup.py:127–133`; `v1.0.2:gateway/session_local_startup.py:125–131`. ([gateway §4](gateway.md)).
- **native-adoption** — local-adopt-legacy-session: core session rows and owning native profile | After base/owner provenance; only known authorized caller and unrouted session. `git grep -n 'def adopt_legacy_session' v1.0.2 -- persistence gateway`. ([gateway §4](gateway.md)).
- **route-load, slack-adoption** — routing-heal-ended-peer, routing-restore-origin, routing-adopt-slack-peer: state-schema/backfills: session identity, origin, end reasons | After base, applicable sessions-owner-profile and route import; heal-ended-peer after captured-owner repair. `v1.0.2:gateway/session_recovery.py:195–239,298–357,423–453`; `v0.23.6:gateway/session.py:1012–1039`. ([gateway §4](gateway.md)).
- **room-handoff** — rooms-handoff-standalone: home-layout durable install identity | On real demand use `install-publish-identity` before handoff. A new ID cannot authorize a former room or fence. Room schema/import precedes handoff. `v0.22.6:gateway/hosted_rooms_legacy_import.py` (`git grep -n handoff_gateway_id v0.22.6 -- gateway`); `v1.0.2:hermes_cli/install_identity.py:55–85`. ([gateway §4](gateway.md)).
- **returning-user** — setup-latch-returning-user: state-schema existing sessions; config launch home | Read known profile roster and existing S after base if present; never create S to count rows. `v0.21.7:hermes_cli/setup_profile.py:146–188`. ([home-layout §4](home-layout.md)).
- **left-core** — left-core-preserve-scope, left-core-record-existing-install: config; credentials (.env/auth/platform secrets); cron provider selection on relevant rows | After original split-use evidence; evaluate both from same pre-write view before recording installed. Preserve profile-local cron and OAuth evidence. `v0.22.6:hermes_cli/left_core_migration.py:456–519,880–926`; `v1.0.2:hermes_cli/left_core_migration/migrate.py:211–326`. ([home-layout §4](home-layout.md)).
- **plugin-defaults** — plugins-record-settled-defaults: config lists + home-layout plugin migration/placement state | After known candidate inventory; don't convert catalog outage to positive install. Read both installer lists at targets that check both. `v0.23.5:hermes_cli/default_plugins.py:103–138,169–186`. ([home-layout §4](home-layout.md)).
- **relay-exporters** — relay-convert-exporters: credentials dotenv | After dotenv preparation; only comment old bindings after successful compatible TOML validation. `v2026.9.21:hermes_cli/relay_plugin_migrate.py:160–210`. ([home-layout §4](home-layout.md)).
- **tui-reclaim** — no offline write or discovery; the live poll uses its own lineage and wins only its tagged destination, not any all-homes owner election.
- **verification-open** — verification-schema: config: `agent.verify_on_stop` and env override | After effective home config/env are determined where the gate applies; an absent store does not prove enabled. `v2026.9.11:agent/verification_evidence.py:110–129`; `v2026.9.11:agent/verification_stop.py:50–70`. ([other-stores §4](other-stores.md)).
- **responses-open** — response-admission-settlement: same-home S authority: session_admissions and state_meta tombstones | base, then response-schema and response-replay-settlement; no traversal to root shared-state.db. No terminal proof → leave unsettled. `v1.0.2:gateway/platforms/api_server_response_store.py:157–199`; `v1.0.2:persistence/sqlite/authority/_admission_owner.py:341–354`. ([other-stores §4](other-stores.md)).
- **resume-import** — sessions-stranded-lineage: kanban: destination projects.db (from 1.0.0); gateway retirement fences | projects-declared-schema and destination base before import; re-evaluate affected destination consumers after import, not done-key resets. `v1.0.0:persistence/sqlite/housekeeping/_portability.py:345–404`; `v0.22.3:hermes_state_portability.py:681–759`. ([state-backfills §4](state-backfills.md)).
- **project-roots** — no offline write; live Git refresh only. No `projects.db` input to the tagged stamp.
- **worker-retag** — no offline write; default-spawn preparation only, through 0.22.2. Read-only residual evaluated independently.
- **state-open** — sessions-reset-delegate-heal: state-fts layout and progress/high-water; state-schema | After base, fts-retire-cjk, routing-heal-primary-key and state-usage-primary-key; **before** deferred schema, not after full FTS bootstrap. `v1.0.2:persistence/sqlite/_schema.py:1038–1059,1084–1105`. ([state-backfills §4](state-backfills.md)).
- **state-open** — messages-null-active: state-schema | Deferred DDL before NULL-active heal; `v1.0.2:persistence/sqlite/_schema.py:1113–1136`. ([state-backfills §4](state-backfills.md)).
- **state-open** — messages-uid-backfill: state-schema UID writer, ladder | After declarations and applicable state-rung-33/34/35; before state-rung-30/version advance. `v1.0.2:persistence/sqlite/_schema.py:1264–1323`. ([state-backfills §4](state-backfills.md)).
- **display-read** — messages-display-slots: state-schema display triggers/columns | After target declarations, messages-null-active and applicable messages-uid-backfill, before claiming history settled; `v0.22.3:hermes_state_messages.py:1104–1116,1171–1208`. ([state-backfills §4](state-backfills.md)).
- **state-open** — messages-refusal-tail: core declarations, indexes/FTS triggers | After open/FTS commit. `v1.0.2:persistence/sqlite/_schema.py:1162–1168`. ([state-backfills §4](state-backfills.md)).
- **state-open** — sessions-duplicate-titles: state-schema unique index | After applicable ladder/version; conditional on schema-owned CREATE collision, before retry. `v1.0.2:persistence/sqlite/_schema.py:1160–1165,1417–1460`. ([state-backfills §4](state-backfills.md)).
- **state-open** — fts-reconcile-search-schema, fts-stamp-layout: state-schema canonical session/message projections | After row and schema ladder and unique-title index at Z; before post-commit refusal scan. Earlier layout-stamp placement differs (see state-schema §4). `v1.0.2:persistence/sqlite/_schema.py:1160–1168`; `v2026.9.7:hermes_state_schema.py:926–961`. ([state-fts §4](state-fts.md)).
- **state-open** — state-journal-mode: config and installation/host WAL policy | Read known effective setting before opening for write; no guessed filesystem or host-default conversion. `v0.23.2:hermes_state_wal.py:210–231,317–409`. ([state-schema §4](state-schema.md)).
- **state-open** — state-rung-30, state-version-advance: FTS objects, probe and rung completion | After messages-uid-backfill when carried. Stamp only on actual eligibility and successful/recognized skip; no dependency on optional whole-store optimization. `v1.0.2:persistence/sqlite/_schema.py:1316–1348`. ([state-schema §4](state-schema.md)).
- **state-open** — state-usage-primary-key: gateway routing PK repair in same store-open sequence | After routing-heal-primary-key, before sessions-reset-delegate-heal; this is a call-order edge, not a join on routing rows. `v1.0.2:persistence/sqlite/_schema.py:1094–1101`. ([state-schema §4](state-schema.md)).

- `seed-profile-env < config-migration` because the former copies the root original, not a sanitized result (`v2026.8.3:hermes_cli/update_cmd.py:4423`; `v1.0.2:hermes_cli/config.py:1160–1177`).
- `left-core < config-migration < protected-model < plugin-defaults < multiplex-summary < relay-exporters` where carried: use original plugin-use proof before writing installation state, restore scoped snapshots after the sibling sweep, then default decisions and update notices (`v1.0.2:hermes_cli/source_build.py:296–310`; `v1.0.2:hermes_cli/update_cmd_maint.py:1290–1319`).
- `state-open < owner-boot < route-load`: read settled session identity/lineage. `reset-reopen < route-load` is an inert retained order edge; apply the reset routine *inside* the `route-load` startup reopen, if selected. Use read-only original routed identity where authority scope needs it. See gateway §3.
- `state-open < tui-reclaim` and `owner-boot < tui-reclaim` remain inert offline order edges. Only an actual live poll consumes the applicable lineage; no cross-home election.
- `room-open < room-handoff < room-replay`: make both used placements ready, import original rows before fencing/handoff; replay from actual recipient events. `v0.22.6:gateway/hosted_rooms_gateway_import.py:49–97`; gateway §3.
- `executions-open` and applicable `deliveries-open` precede `mail-drain < jobs-load < jobs-scan`: prepare outcome column, drain proven local dispositions, scan jobs without firing (`v1.0.2:cron/scheduler_tick.py:83–97,133–140`).
- `acp-cwd < project-roots` is retained but has no observable offline effect; the next owning Projects refresh can use the promoted cwd (`v1.0.2:tui_gateway/methods_projects.py:303–339`).

## 4. Notices

This is the complete notice registry. For `predicate` rows (the default), evaluate stored evidence read-only before the round, even for an unchanged datum or when the related pass has no sequence at this target. The span identifies the candidate window in DATA order; also test a surviving incompatible input outside that window. Capture original evidence before stamping or removal. Deduplicate by ID and physical scope, suppress resolved findings, and never infer an unavailable service or diagnostic from absence. Use only the registered templates. The only substitution syntax is `{name}` (ASCII identifier `[A-Za-z_][A-Za-z0-9_]*`) for a declared stored integer, not a bool, float, or string. One exception, by coordinator ruling of 2026-12-22: `gateway-lane-title` names its conversation by session ID as `{session_id}`: a typed `SessionId` rendered by `lib/rowid.py`, never an arbitrary string, and refused for any other notice ID (`NoticePredicate(names_session=True)`). No conversions, format specifiers, field lookup or other string substitutions; no guessed defaults on absent or invalid input. Report a missing required value as an unresolved input, not a rendered notice with braces. C58 template is proposed separately pending framework implementation. Do not expose paths, credentials, IDs (other than that one), payloads or exceptions. Persisted notices written by Hermes itself are separate data. For `save-result`, never export/evaluate a preimage predicate: the owning pass declares the ID in `Binding(result_notice_ids=(...))` and queues it using `PassState.notice(id)` only for the corresponding successful save result. Publish only if the release pair commits; an attempted/held save or rolled-back pair does not emit it. Generated `NOTICES` keep their legacy six fields; the additive `NOTICE_TRIGGERS` map is keyed by notice ID and omits the default (`get(id, "predicate")`). The committed-result framework is a separate integration.

Kind (a) also occurs on an ordinary update. Kind (b) describes a difference from an ordinary update: usually conditional on the older caller reaching the work with its missing input, but directly established when the target startup selection and the tool’s scope boundary differ (K10). K10 cannot be (a): an ordinary update does not exclude that proven destination. The other (b) predicates do not prove the counterfactual. D03 and D06 require persisted installation-side diagnostics. H07 and O16 require affirmative pending evidence. For G04 startup fixes the cold path (§6); only conflicting scope choices can remain. C55 covers the browser split from 0.22.6 and Labs only from 0.23.6. S04 applies each refusal only from its own introduction: retirements at 0.22.3 and control characters at 1.0.1 (`v0.22.3:hermes_state_portability.py:813–817`, `v1.0.1:persistence/sqlite/housekeeping/_portability.py:310–321`). J09 includes the original claimed writer (`v2026.9.21:cron/bot_chat_delivery.py:127`). See LEFT-TO-HERMES-TRIAGE.md §§2,5 by audit ID.

| Notice ID | Audit | Related pass | Target span | Condition | Final text | Kind | Trigger |
|---|---|---|---|---|---|---|---|
| `credentials-grant-era` | A08 | `pool-open` | 0.21.1 | Unmatched distinct OAuth candidates where the 0.21.1 fallback alone would discard one and eligibility cannot be dated | Two sign-ins were preserved. Verify which account each profile should use. | (a) | predicate |
| `credentials-mcp-proof` | A19 | `capture-client-evidence-open` | 1.0.1..1.0.2 | Configured MCP client with tokens, no valid issuer proof and malformed binding or colliding basename | A saved MCP sign-in could not be verified. Reconnect that server before use. | (a) | predicate |
| `credentials-adapter-grants` | A26 | `left-core` | 0.23.6..1.0.2 | Known extracted adapter has retained grant or approval data and no verified successor import receipt. Deliberately non-firing (coordinator ruling on SK08): no tagged successor writes an import receipt the home could show, and no tagged reader separates a meaningful grant from unrelated content in the retained adapter files; a plugin directory or installer record is not proof of import. | Integration sign-in data was preserved. Check access with the replacement plugin. | (a) | predicate |
| `credentials-whatsapp-session` | A28 | `auth-open` | 0.20.1..1.0.2 | Nonempty WhatsApp session tree at the retained path and no confirmed successor migration | WhatsApp session files were retained. Check the linked device in the client. | (a) | predicate |
| `credentials-copilot-cache` | A29 | `auth-open` | 0.22.6..1.0.2 | Retired Copilot cache exists and Copilot remains selected without a known current grant | The old Copilot cache is not used. Sign in again if prompted. | (a) | predicate |
| `home-layout-desktop-secret` | D03 | `desktop-lift` | 0.20.6..1.0.2 | Only a persisted installation-side Desktop failure report for an unreadable legacy secret; without one no offline predicate | Desktop could not transfer a saved secret. Unlock the system store and enter it again. | (a) | predicate |
| `home-layout-relay-convert` | H08 | `relay-exporters` | 0.21.4..1.0.2 | Eligible active legacy exporter lines: a nonblank legacy assignment, a true ATIF or ATOF enable and an empty or absent selector (exact-key parse) | Relay exporter settings were not converted. Run hermes migrate relay with the Relay plugin installed. | (a) | predicate |
| `home-layout-relay-selector` | H09 | `relay-exporters` | 0.21.4..1.0.2 | Blank selector plus generated Relay file and migrated legacy lines, or eligible active legacy lines with that blank selector | The Relay exporter file may not be selected. Set HERMES_NEMO_RELAY_PLUGINS_TOML to the intended file. | (a) | predicate |
| `home-layout-meet-pointer` | H29 | `left-core` | 0.23.6..1.0.2 | Retired Meet active pointer present with a nonempty meeting reference | The old meeting cannot be resumed from its saved pointer. Start a new meeting if needed. | (a) | predicate |
| `home-layout-desktop-drafts` | D06 | `desktop-lift` | 0.20.2..1.0.2 | Only installation-side explicit client diagnostic of rejected aggregate entries; otherwise suppress | Some Desktop drafts could not be recovered. Check saved conversations. | (a) | predicate |
| `cron-drift-alert` | J06 | `jobs-load` | 0.20.1..1.0.2 | Saved drift_alerted on a job still differing from its saved settings | A retired schedule warning is still recorded. Review the job’s settings. | (a) | predicate |
| `cron-routing-snapshot` | J07 | `jobs-load` | 0.21.4..1.0.2 | Enabled unpinned job with old routing snapshot and differing effective defaults | A scheduled job now follows current defaults. Pin its model and provider if required. | (a) | predicate |
| `cron-claimed-delivery` | J09 | `mail-drain` | 0.21.4..1.0.2 | Claimed legacy record without definitive matching send receipt | Delivery is uncertain. Check the destination before sending again. | (a) | predicate |
| `cron-missing-outcome` | J16 | `mail-drain` | 1.0.0..1.0.2 | Terminal disposition and matching execution still queued with no reconstructible settlement evidence | A delivery result is missing. Check the destination and run history; no resend was attempted. | (a) | predicate |
| `state-backfills-rejected-import` | S04 | `resume-import` | 0.22.3..1.0.2 | Persisted pending cross-home import with retired or rejected identifiers | Some conversations remain in the original profile. Review them there. | (a) | predicate |
| `state-backfills-worker-edge` | S06 | `owner-boot` | 0.23.6..1.0.2 | Unadopted worker child below nonworker parent with a still-unresolved continuation or subscription across that edge | Worker history remains separate. Check the conversation and its subscription. | (a) | predicate |
| `state-fts-retired-tokenizer` | F05 | `state-open` | 0.20.1..0.23.0 | At a carried target through 0.23.0 with native tokenizer unavailable and an admitted external word layout: viable native claim (positive integer high-water and runnable integer cursor) the worker cannot finish, or this pass detached native triggers and wrote their native stale marker. Exclude inline-only and malformed or nonpositive frontiers; suppress after clean retirement. | The native CJK search index still needs work. To finish it on Hermes 0.23.0 or earlier, run `hermes sessions optimize-storage` with the native tokenizer installed. Hermes 0.23.1 or later retires this index instead. | (a) | predicate |
| `state-schema-umask-store-mode` | Q09 | `state-open` | 0.20.1..0.21.2 | POSIX modes, no `state.db` to open, and the file-creation umask removes owner read from SQLite's 0644 (umask with 0400), so the fresh store keeps owner read (Q09) | The file-creation umask removes owner read. The new session database was created with owner read kept; review the umask. | (a) | predicate |
| `state-schema-umask-cache` | Q08 | `state-open` | 0.20.1..1.0.2 | A committed state-open open on POSIX modes with no usable schema cache file where the release's mkstemp would write `schema_columns.json` (owner write and search on `cache/`, existing or as its mkdir creates it under the umask) and its final `os.replace` could replace the entry at that path, but its 0600 under the umask lacks owner read (umask with 0400), so the file is not written (Q08); none on a skipped rerun, an unwritable `cache/` (0500), a new 000 `cache/` (umask 0777), a directory at `cache/schema_columns.json` or another user's entry there in a sticky `cache/` the user does not own, where the release publishes no file either, nor where that entry cannot be inspected (an error such as EACCES or EIO leaves the destination unproven; the open still commits and the entry is left as found) | The file-creation umask removes owner read. The session schema cache file was not written; Hermes rebuilds it in memory. Review the umask. | (a) | save-result |
| `other-stores-matrix-keys` | O09 | `auth-open` | 0.20.1..1.0.2 | Legacy Matrix crypto_store.pickle present without proof of equivalent migrated keys | Old Matrix encryption keys cannot be imported here. Back up the original store and verify the device. | (a) | predicate |
| `other-stores-holographic-shards` | O10 | `holographic-open` | 0.20.1..0.21.6 | Selected Holographic provider with unrecognized shards or facts demonstrably missing required vectors | Holographic data was kept. Verify the store with its matching provider. | (a) | predicate |
| `other-stores-honcho-pin` | O12 | `left-core` | 0.20.1..0.21.5 | Honcho block with pinPeerName but no corresponding current pin | Review the old Honcho peer selection with the installed provider. | (a) | predicate |
| `other-stores-hindsight-mode` | O15 | `left-core` | 0.20.1..0.21.4 | Selected Hindsight (effective `memory.provider: hindsight`) whose profile `hindsight/config.json`, the first source the tagged reader uses, says exactly the legacy `mode: local` (`v2026.9.21:plugins/memory/hindsight/__init__.py:258–266,691–695`). Replacement settings are checked where the home can show them: setup offers only `cloud`, `local_embedded` and `local_external` and merges them into that same file (`:404–409,417`), so any of those there suppresses the notice. An empty or corrupt profile file falls through to the user-global `~/.hindsight/config.json` and the env-only branch is reached only after it; neither is read (outside the home), so those cases do not fire, and the absence of settings the successor keeps outside the home is not claimed. | Review the old Hindsight configuration and mode in the replacement provider. | (a) | predicate |
| `other-stores-plugin-version` | O16 | `plugin-receipts` | 0.20.1..1.0.2 | Identified plugin-owned database with explicit pending vendor migration or incompatible-version marker, not merely a database extension | A plugin store needs its own migration. Follow that plugin’s upgrade instructions. | (a) | predicate |
| `config-connections` | C45 | `config-migration` | 0.21.4..1.0.2 | Eligible explicit list with no static witness but an unresolved plugin key and no recorded decline | A plugin tool list could not be checked. Review Connections for that platform. | (b) | predicate |
| `config-browser-paths` | C52 | `config-migration` | 0.22.6..1.0.2 | Undecided destination with relative profile or executable needing unknown cwd, or locally recorded unresolved reference to a launch-only value | Browser settings were not fully transferred. Check the browser profile and executable before use. Remaining config migrations were left for Hermes to run at startup. | (b) | predicate |
| `config-split-use` | C55 | `config-migration` | 0.22.6..1.0.2 | Pre-split eligible row with unresolved referenced credential or overlay that can flip the use test after all vetoes | Use of a former built-in integration could not be verified. Check its plugin settings. | (b) | predicate |
| `credentials-plugin-grant` | A09 | `pool-open` | 0.23.6..1.0.2 | Distinct candidate stores with matching forkable OAuth material for a provider whose single-use declaration cannot be established | A plugin sign-in could not be reconciled. Check both profiles before refreshing. | (b) | predicate |
| `credentials-welcome-owner` | H13 | `welcome-guest` | 0.22.0..0.22.4 | Anonymous state lacks claim key, qualifying conversation and compatible shared state exist but possible local launch selections disagree | Earlier guest eligibility could not be confirmed. Check the original Desktop account. | (b) | predicate |
| `home-layout-cloud-skills` | H07 | `skill-sync` | 0.20.1..0.21.5 | Sync configured with local sync state and pending manifest adoption indicator or recorded outstanding remote choices; no success evidence | Cloud skill choices could not be recovered. Check installed skills against the original account. | (b) | predicate |
| `home-layout-intro-owner` | H15 | `returning-user` | 0.21.6..0.21.7 | Returning-user check positive with no guide and unset intro, but possible launch profiles would write different files | The earlier setup introduction could not be assigned to a profile. | (b) | predicate |
| `home-layout-owner-ids` | H31 | `home-ensure` | 0.20.1..1.0.2 | HERMES_UID or HERMES_GID set for the target's start (not Windows), the home initialized unmanaged and at least one skeleton directory secured by the walk (owner ruling D1, 2026-12-16); also when no directory work is pending | Directory ownership was not changed. Start Hermes once with HERMES_UID and HERMES_GID set to apply it. | (a) | predicate |
| `cron-historical-slot` | J11 | `jobs-scan` | 0.20.1..0.22.5 | Surviving enabled off-zone cron row with evidence of a former mismatch, unresolved original zone or missed guarded slot, and no completion/manual/hold explanation | A previous schedule adjustment could not be reconstructed. Check the next run and time zone. | (b) | predicate |
| `gateway-routing-scope` | G04 | `route-load` | 0.20.1..1.0.2 | Two viable scope selections under the lock-held startup loader give different output for overlapping mirror and DB entries with no persisted discriminator | Routing history has conflicting locations. Check the original gateway profile before resuming. | (b) | predicate |
| `gateway-lane-identity` | G09 | `owner-boot` | 0.22.6..1.0.2 | Otherwise valid handed-off local receipt targeting a plugin-only source with unresolved registration | A messaging handoff was preserved. Check the original platform plugin before using that conversation. | (b) | predicate |
| `gateway-lane-title` | G09 | `owner-boot` | 0.23.1..1.0.2 | Without such a receipt, a local-created `Bot Chat` title held on a source that was a messaging lane at 0.22.6 and needs a registration at the target, whose route names another live conversation. The index is read as the last release that handled the lane loads it (0.23.5 for the six lanes): the launch scope's `gateway_routing` row, or, for a key without one or with one that release rejects, its admitted `sessions.json` entry unless the tagged retirement predicate (scope and expiry included) retires it. A row held for an unregistered platform keeps precedence and gives no notice; a row of any other scope never counts, and an unreadable store or unresolved route gives no notice | The title of conversation {session_id} was left as it is because this release no longer renames it for that route. | (b) | predicate |
| `kanban-external-board` | K10 | `board-open` | 0.20.1..1.0.2 | A board-open startup selection uses a persisted board database pin whose resolved physical destination is outside the installation; no ambient override or external board read is evidence | A configured Kanban board was left untouched because it is outside this installation. Back it up and upgrade it separately. | (b) | predicate |
| `state-backfills-worker-prefix` | S01 | `worker-retag` | 0.20.1..0.22.2 | Recognizable CLI worker candidates with at least one matching workspace prefix not receipted as done in that store; evaluate even if no pass runs, and do not suppress on a pin alone | Some worker conversations could not be distinguished from chats. Check the original board workspace. | (b) | predicate |
| `other-stores-retaindb-replay` | O11 | `retain-open` | 0.20.1..0.23.5 | RetainDB enabled with pending replay rows and an eligible former provider open | Pending RetainDB messages were not sent. Check the provider queue before retrying. | (b) | predicate |
| `other-stores-honcho-history` | O13 | `left-core` | 0.20.1..0.21.0 | Eligible Honcho session with nonempty prior_history.txt and no migration success indicator. Deliberately non-firing (coordinator ruling on SK08): no local success indicator exists; `prior_history.txt` is only the name of an upload payload (`v2026.8.31:plugins/memory/honcho/session.py:1050–1080`), never a file in the home. | Old Honcho conversation history was not uploaded. Check the original workspace. | (b) | predicate |
| `other-stores-honcho-memory` | O14 | `left-core` | 0.20.1..0.21.5 | Honcho configured with eligible matching owner, nonempty eligible memory files and no recorded transfer for that material. Deliberately non-firing (coordinator ruling on SK08): the tagged uploader records no transfer locally (`v2026.9.24:plugins/memory/honcho/session_migration.py:21–75`, `__init__.py:365–379`: cached session, declared owner peer only); file presence cannot prove non-delivery. | Local memory was not uploaded to Honcho. Check the original peer before transferring anything. | (b) | predicate |
| `state-display-unscannable-slots` | S22 | `display-read` | 0.21.4..1.0.2 | An active or compacted message in an admitted store has SQLite integer id ≤ 0 and SQL NULL display_order or display_identity; both slot columns are declared | Some legacy messages could not receive display ordering. Review the original transcript. | (b) | predicate |
| `state-reset-excluded-children` | S23 | `reset-reopen` | 0.21.4..1.0.2 | On stored pre-reopen evidence in one admitted store, the 0.21.3 marker selector matches a writable child but the 0.21.4 selector excludes it for a branch/delegate marker, tool source or an earlier start than the parent; unreadable proof is not a match | Some older reset children no longer qualify for automatic lineage marking. Check the original conversation before resuming. | (b) | predicate |
| `gateway-ledger-multiplex-pending` | G28 | `delivery-ledger` | 0.21.5..1.0.2 | The shared persisted launch selection proves a named profile is multiplex-served from a different physical home, and its own distinct admitted ledger contains pending, attempting or failed obligations | Undelivered replies remain in a profile ledger that the multiplexed gateway no longer reads. Check that profile before retrying. | (b) | predicate |
| `kanban-tui-reclaim-narrowed` | K13 | `tui-reclaim` | 0.23.6..1.0.2 | An available in-installation board selected by the ordinary explicit-slug poll has a case-insensitive tui subscription with an exact chat ID in the old-but-not-new delegate-descendant set of the same positively evidenced stored seed. Require the actual created_source column, tagged preferred chains and a stored delegate marker or marked physical-child relationship. Before any board copy or open, every present SQLite family member must be a regular in-scope file with no leaf symlink | Some Kanban notifications may remain tied to an older TUI session. This release no longer reclaims those subscriptions when you resume the former chat. The upgrade left the subscriptions and their cursors unchanged. | (b) | predicate |
| `cron-retired-local-fallback` | J21 | `mail-drain` | 0.22.1..1.0.2 | Still-queued old-format Bot Chat mail object with nonempty string id, home and content, a string profile (including empty), present sequence, and object job; no matching local canonical admission or definitive refusal receipt under cron §3 J21 | An older queued Bot Chat result now waits for a live owner of its chat. The former local fallback sender is no longer available. | (a) | predicate |
| `gateway-multiplex-rewritten` | G29 | `multiplex-summary` | 0.21.5..1.0.2 | The update summary's unlink of an existing root `.multiplex_opt_out_rewritten` committed (gateway §3, multiplex-consume-notice); none for a marker that is kept because its removal is not proved possible | gateway.multiplex_profiles: false is retired and was rewritten to true; one gateway per host serves every profile. A per-profile gateway is `gateway.standalone: true` in that profile's config (temporary shim) or `--force`. | (a) | save-result |
| `config-browser-backend-off` | C57 | `config-migration` | 0.22.6..1.0.2 | Successful browser conversion save produced the tagged removed backend-off result (boolean false or trimmed case-insensitive off); no result on an unresolved or unsaved branch | Browser automation was off under the stored backend setting. That setting was removed. To keep browsing off, disable the `browser` toolset in `hermes tools`. | (a) | save-result |
| `config-below-supported-floor` | C58 | `config-migration` | 0.20.1..1.0.2 | A forced run admits a home, but its raw `config.yaml` has an explicit supported stamp syntax with an integer value below 33; withhold the entire ladder including stamp-independent steps and stamp advance | The `config.yaml` version stamp is older than the supported floor (33). The config was left unchanged. | (b) | predicate |

**Retired audit ID:** J24 (single-library compatibility hold); do not reuse. The checkers need no retired-ID stub or registry entry: this was a scoped report, not a routine or §4 notice.

These accepted audit reports are not `NOTICES` rows; they cannot be emitted by a read-only predicate that only suspects a write, and they do not carry string template substitutions:

| Audit | Pass | Span | Trigger and report scope |
|---|---|---|---|
| A31 | `auth-open`, `pool-open` | 0.20.1..1.0.2 | Absent applicable sign-in store and owed seed not proved by modeled START; one report per physical home/store, no material. Do not report unused optional stores. |
| A33 | `pool-open` | carried cross-home grant variants | Unknown visit order with unproved order independence: hold interacting component only and name provider once. |
| A32 | `pool-open` | 0.21.1 | A proved same-account fold actually commits; name only the affected provider. No result for a held/no-op/rolled-back fold. A08 stays separate. |

Input errors are not notices. Consult the owning §3 damaged-input rules and §6 before changing any gate. A successful tagged repair holds nothing back.

**All SQLite writer passes (Q07 — pre-existing store damage).** After establishing pending work, before the first writing statement, validate the original admitted SQLite family with the engine’s integrity check. This is the single whole-store-read exception to normal narrow inspection. A failing original check or a non-database at the store path is left exactly as found, including sidecars and modes; report the path once (no SQL/data/exception payload), skip every write to that store and continue other stores and homes. Where the release would write on, this is a declared deviation; do not treat it as a new FK-check rule or confuse an engine failure with original corruption. A genuinely absent store follows its creation gate. `state.db` keeps Q01–Q06 and its tagged quarantine and related recovery; this general rule does not replace them.

**Existing modes and failed openers.** Where the tagged opener cannot write the store under its stored permissions, keep it unchanged and report one failed opener by path; do not use stage writability as grant. Preserve a reached tagged permission repair and avoid assuming mode alone proves every statement fails. One rule for every store (owner decision; the former cron J23 private-copy exception is retired for executions, deliveries and notepad alike): a store whose opener is refused is never upgraded on a private copy. The refusal is the engine's platform-neutral opener fact on the original (POSIX mode and ownership; Windows read-only attribute and the account's effective ACL), never an unknown mode read as writable. Q07 applies first. A look at the original that fails (an entry's type or mode, the main file's header) is unknown: never "absent", never "rollback mode". If the write depends on it, the store stays unchanged and is reported once by path, and the pair goes on; -wal/-shm beside a store proved to be in rollback mode are not looked at. Failures of the engine's own copies, stages and writes still roll the pair back. A cron store (executions, deliveries, notepad) that exists but cannot be read, by its stored modes or by an I/O error while it is planned, is one failed opener too: untouched, reported once by path and never called damaged; a notice that needs it treats it as unavailable evidence. The error raised where the original is read decides that (`engine.home.StoreUnreadableError`), never an SQLite error code: SQLite opens only the tool's private copy (`store_reader(key, private=True)`), and making it reads every byte of the main and of the companions the store uses. An error after that is the tool's own and rolls the pair back, damage (Q07) excepted. So does a failed look at a store or directory this pair has already staged or created, by an opener or by a notice (the ledger and the queue the mail notices read included), and a read grant that could not be made: neither says anything about the original. A companion the store does not use (a finished `-journal` beside a WAL-mode store, any companion when the `-wal` and `-journal` are empty) is neither copied nor read, apart from the first byte of a `-journal`, which shows that it is finished.

The refusal follows what the reached write does, not the header the store has now (`other_store_boundary.write_refusal`, one predicate for every binding, compared with SQLite 3.55.0 for every combination of companions). A write in rollback mode goes through an existing `-journal`, also an empty one, so it needs write access; so does the write that switches the store to WAL, and from that switch the `-wal` and `-shm` need it too. A WAL-mode store ignores an empty or finished `-journal`. Beside an absent or empty main SQLite unlinks a nonempty `-wal` or `-journal` without reading it: the tool retires it unread when the unlink is proved possible, else the opener is refused. An entry the opener never opens stays as found. Where a reached constructor repairs modes before it opens (`metrics-open`), the repair comes first and the repaired original is judged; a best-effort chmod that cannot be made is left out, and a store left for its damage (Q07) keeps its mode.

A reached constructor is modelled as its ordered steps (`metrics-open`: mkdir and chmod of the root, mkdir and chmod of the outbox, chmod of the main, open, schema; `v1.0.2:hermes_cli/observability/shared_metrics.py:195-218`). The step that fails ends the open: what the steps before it did stays (a mode repair, a created outbox), nothing after it happens, and the one report names the path that refused. A refused directory therefore never reaches the store and is not reported as a damaged database. A directory is made only when the right to make it is proved; an unknown answer ends the open there too, with its own report. Not modelled: the empty main that `touch` leaves when an absent store refuses its schema write.

**Companions, and databases with a link or several names.** A companion (`-wal`, `-shm`, `-journal`) that the opener uses and that is not a regular file is a failed opener: keep the whole family as found and report the member once. The refusal is decided from the entry's type before any reader opens the store, for every binding. Which entries those are depends on SQLite's VFS when the store path is a link to the database. As observed, SQLite 3.55.0 on Linux resolves the link and uses the entries beside the database; SQLite 3.50.4 on Windows uses the entries beside the name it was given. Replacing the main without the `-wal` that holds committed changes, or the `-journal` that holds the pages to undo an unfinished change, corrupts the store. So one engine rule (`engine.home.linked_fault`) decides before a store is staged, probed or opened, and again right before staging. It compares the store names of every home (`engine/stores.py`: the fixed names, the boards, and a memory store or board location configured inside the home), examined once per plan.

- **POSIX.** A `-wal` or `-journal` that is not empty, is not a regular file or cannot be examined, beside any link that leads to the database, refuses the store under every store name that reaches it, in any home. With the links clean, the entries beside the database are the ones SQLite uses, so a WAL there is recovered as for any store. A `-shm` alone holds no data and refuses nothing under this rule.
- **Windows.** Nothing is predicted. A database is shared when a store name reaches it through a link (a symbolic link, or a symbolic link or junction in the path below the home), or when two store names of any homes lead to the same file, hard links included. A shared database is upgraded only if no `-wal`, `-shm` or `-journal` entry of any kind, empty ones included, exists beside any of its names, beside any link or beside the file; a cleanly closed database has none. A file identity that cannot be read, or more hard links than known names, refuses too. A database that is not shared follows the ordinary rules above, `-shm` included.

A refused store stays as found with its links and companions. A pass with its own refusal reports the member once per store name and siblings continue; otherwise the pair is refused before the commit intent with a message naming the store. On Windows the message says what to do: close Hermes, then open and close the database once or replace the link with the database itself, and run again. Clean hard links are upgraded name by name, and each name is then a file of its own.

Known limit: a symbolic link from outside the installation, or from a name inside it that is no store name, cannot be seen from the database. If Hermes or another program used the database through such a link on Windows and did not close it cleanly, its `-wal` lies beside that link and the upgrade does not know of it.

Two further refusals are this tool's deliberate preservation rule, not SQLite failures: a `-wal` or `-journal` link to a nonempty file beside an empty or absent database, which SQLite would unlink as the remnant of a deleted store, and a `-journal` link to an empty or missing file beside a WAL-mode database, which SQLite would ignore. The tool neither removes nor works around a user's link; the store stays un-upgraded until the user removes it.

## 5. Golden driver entry points

Fresh throwaway process **at TO**, isolated HOME and HERMES_HOME, profile explicitly bound, temporary cwd, no inherited credentials or deployment variables, no network, no running Hermes service. Supply only proven fixture inputs. `path` is the fixture datum, `conn` an isolated writable SQLite connection (row factory/foreign keys as required by the tagged opener). Never point at a user installation. Close connections, reopen read-only and check the variant completion predicates in §1. A driver invocation is not evidence that production should start a server. A matching source function that also performs provisioning, remote actions, claims or sends is **not** certified as an exact driver. Each line below covers consecutive targets sharing a callable; when none can be certified the scope is UNKNOWN. Lines marked VERIFIED BY READING are source checks, not executed tests.

### left-core
- **0.21.6..0.23.5** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/left_core_migration.py:_read_config(home: Path)`; not authorization to call the enclosing service. `v0.21.6:hermes_cli/left_core_migration.py:39`; `v0.23.5:hermes_cli/left_core_migration.py:60`
- **0.23.6..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/left_core_migration/migrate.py:_record_migration(home: Path, feature: LeftCoreFeature)`; not authorization to call the enclosing service. `v0.23.6:hermes_cli/left_core_migration/migrate.py:185`; `v1.0.2:hermes_cli/left_core_migration/migrate.py:211`

### plugin-receipts
- **0.21.6..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/plugins_cmd_git.py:_read_install_metadata()`; not authorization to call the enclosing service. `v0.21.6:hermes_cli/plugins_cmd_git.py:37`; `v1.0.2:hermes_cli/plugins_cmd_git.py:38`

### skills-stock
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `tools/skills_sync.py:_read_manifest()`; not authorization to call the enclosing service. `v2026.8.13:tools/skills_sync.py:113`; `v1.0.2:tools/skills_sync.py:116`

### seed-profile-env
- **0.20.1..1.0.2** — VERIFIED BY READING: `hermes_cli/profiles.py:backfill_profile_envs(quiet=True)`; return without starting its surface `v2026.8.13:hermes_cli/profiles.py:1269`; `v1.0.2:hermes_cli/profiles.py:1489`

### config-backups
- **0.21.2..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/config_backups.py:backup_config(config_path: Path, reason: str, *, keep: int=DEFAULT_KEEP)`; not authorization to call the enclosing service. `v2026.9.11:hermes_cli/config_backups.py:45`; `v1.0.2:hermes_cli/config_backups.py:46`

### config-migration
- **0.20.1..1.0.2** — VERIFIED BY READING: `hermes_cli/config.py:migrate_config(interactive=False, quiet=True)`; return without starting its surface `v2026.8.13:hermes_cli/config.py:2217`; `v1.0.2:hermes_cli/config.py:1160`

### protected-model
- **0.21.1..1.0.2** — VERIFIED BY READING: `hermes_cli/backup.py:restore_config_model_settings_if_rewritten(snapshot_id, home)`; return without starting its surface `v2026.9.7:hermes_cli/backup.py:1413`; `v1.0.2:hermes_cli/backup.py:1706`

### plugin-defaults
- **0.23.2..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/default_plugins.py:default_entries()`; not authorization to call the enclosing service. `v0.23.2:hermes_cli/default_plugins.py:35`; `v1.0.2:hermes_cli/default_plugins.py:103`

### multiplex-summary
- **0.21.5..1.0.2** — VERIFIED BY READING: `hermes_cli/gateway_multiplex_mode.py:consume_rewritten_notice()`; return without starting its surface `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:208`; `v1.0.2:hermes_cli/gateway_multiplex_mode.py:233`

### relay-exporters
- **0.21.4..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/relay_plugin_migrate.py:migrate_profile_relay_env(home: Path, *, validate: bool=True)`; not authorization to call the enclosing service. `v2026.9.21:hermes_cli/relay_plugin_migrate.py:160`; `v1.0.2:hermes_cli/relay_plugin_migrate.py:147`

### dotenv-start
- **0.20.1..1.0.2** — VERIFIED BY READING: `hermes_cli/env_loader.py:_sanitize_env_file_if_needed(home / ".env")`; return without starting its surface `v2026.8.13:hermes_cli/env_loader.py:363`; `v1.0.2:hermes_cli/env_loader.py:800`

### stock-persona
- **0.20.1..1.0.2** — VERIFIED BY READING: `hermes_cli/config.py:_ensure_default_soul_md(home)`; return without starting its surface `v2026.8.13:hermes_cli/config.py:842`; `v1.0.2:hermes_cli/config.py:511`

### skill-sync
- **0.20.1..0.21.5** — VERIFIED BY READING: `tools/skills_sync_client.py:read_sync_state()`; return without starting its surface `v2026.8.13:tools/skills_sync_client.py:954`; `v2026.9.24:tools/skills_sync_client.py:269`

### checkpoint-open
- **0.20.1..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `tools/checkpoint_manager.py:_migrate_legacy_store(base: Path)`; not authorization to call the enclosing service. `v2026.8.13:tools/checkpoint_manager.py:373`; `v0.23.2:tools/checkpoint_manager.py:534`
- **0.23.3..1.0.2** — UNKNOWN callable. Use the individual tagged variants linked in §1, not a guessed modern import. 

### container-intent
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/container_boot.py:_maybe_migrate_legacy_gateway_run_state(hermes_home: Path, *, container_argv: Sequence[str] | None, dry_run: bool)`; not authorization to call the enclosing service. `v2026.8.13:hermes_cli/container_boot.py:214`; `v1.0.2:hermes_cli/container_boot.py:175`

### gateway-intent
- **0.23.6..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/container_boot.py:_read_desired_state(profile_dir: Path)`; not authorization to call the enclosing service. `v0.23.6:hermes_cli/container_boot.py:305`; `v1.0.2:hermes_cli/container_boot.py:305`

### multiplex-default
- **0.21.5..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/gateway_multiplex_mode.py:implicit_multiplex_blocker()`; not authorization to call the enclosing service. `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:124`; `v1.0.2:hermes_cli/gateway_multiplex_mode.py:147`

### auth-open
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/auth.py:_load_auth_store(auth_file: Optional[Path]=None)`; not authorization to call the enclosing service. `v2026.8.13:hermes_cli/auth.py:1253`; `v1.0.2:hermes_cli/auth.py:720`

### custom-pool-key
- **0.20.6..1.0.2** — VERIFIED BY READING: `hermes_cli/auth_commands.py:_migrate_legacy_custom_pool_key(provider, legacy_key)`; return without starting its surface `v2026.8.27:hermes_cli/auth_commands.py:124`; `v1.0.2:hermes_cli/auth_commands.py:144`

### pool-open
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `agent/credential_pool.py:load_pool(provider: str)`; not authorization to call the enclosing service. `v2026.8.13:agent/credential_pool.py:3115`; `v1.0.2:agent/credential_pool.py:2778`

### custom-address
- **0.23.2..1.0.2** — VERIFIED BY READING: `agent/custom_entry_pool.py:entry_scoped_pool(pool, pool_key, entry, base_url)`; return without starting its surface `v0.23.2:agent/custom_entry_pool.py:42`; `v1.0.2:agent/custom_entry_pool.py:42`

### pairing-open
- **0.20.1..1.0.2** — VERIFIED BY READING: `gateway/pairing.py:_migrate_split_pairing_dirs()`; return without starting its surface `v2026.8.13:gateway/pairing.py:366`; `v1.0.2:gateway/pairing.py:293`

### capture-client-evidence-open
- **1.0.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `tools/mcp/auth/storage.py:HermesTokenStorage.record_configured_client_evidence(self)`; not authorization to call the enclosing service. `v1.0.1:tools/mcp/auth/storage.py:493`; `v1.0.2:tools/mcp/auth/storage.py:493`

### normalize-client-method-open
- **0.20.2..0.23.5** — UNKNOWN exact isolated recipe. Narrow source witness `tools/mcp_oauth.py:HermesTokenStorage.get_client_info(self)`; not authorization to call the enclosing service. `v2026.8.16:tools/mcp_oauth.py:517`; `v0.23.5:tools/mcp_oauth.py:543`
- **0.23.6** — UNKNOWN callable. Use the individual tagged variants linked in §1, not a guessed modern import. 
- **1.0.0..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `tools/mcp/auth/storage.py:HermesTokenStorage()`; not authorization to call the enclosing service. `v1.0.0:tools/mcp/auth/storage.py:243`; `v1.0.2:tools/mcp/auth/storage.py:254`

### bind-refresh-issuer-open
- **0.21.3..0.23.5** — UNKNOWN exact isolated recipe. Narrow source witness `tools/mcp_oauth_provider.py:HermesProviderMixin._initialize(self)`; not authorization to call the enclosing service. `v2026.9.14:tools/mcp_oauth_provider.py:77`; `v0.23.5:tools/mcp_oauth_provider.py:407`
- **0.23.6** — UNKNOWN callable. Use the individual tagged variants linked in §1, not a guessed modern import. 
- **1.0.0..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `tools/mcp/auth/coordinator.py:_metadata_issuer(context: Any)`; not authorization to call the enclosing service. `v1.0.0:tools/mcp/auth/coordinator.py:123`; `v1.0.2:tools/mcp/auth/coordinator.py:127`

### vault-key
- **0.21.2..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `agent/vault_store.py:VaultStore._fernet(self)`; not authorization to call the enclosing service. `v2026.9.11:agent/vault_store.py:240`; `v1.0.2:agent/vault_store.py:305`

### proxy-mode
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `agent/proxy_sources/iron_proxy.py:_proxy_state_dir_ro()`; not authorization to call the enclosing service. `v2026.8.13:agent/proxy_sources/iron_proxy.py:365`; `v1.0.2:agent/proxy_sources/iron_proxy.py:149`

### state-open
- **0.20.1..1.0.2** — Also exercise a missing writable destination, then reopen until settled. Compare state markers, modes, journal and schema cache with FRESH.md §3, not session fixture traffic.
- **0.20.1..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state.py:SessionDB()`; not authorization to call the enclosing service. `v2026.8.13:hermes_state.py:2682`; `v0.23.2:hermes_state.py:476`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `persistence/sqlite/_holder.py:StoreHolder()`; not authorization to call the enclosing service. `v0.23.3:persistence/sqlite/_holder.py:233`; `v1.0.2:persistence/sqlite/_holder.py:246`

### board-open
- **0.20.1..1.0.2** — Also exercise the matching owner opener on a proved startup-selected absent destination. Verify the complete empty schema and first-add effects in FRESH.md §3, Boards and projects.
- **0.20.1..0.21.0** — VERIFIED BY READING: `hermes_cli/kanban_db.py:connect(db_path=path).close()` on a healthy existing, unfenced, owner-opened fixture; fresh process per board. `v2026.8.13:hermes_cli/kanban_db.py:2307`; `v2026.8.31:hermes_cli/kanban_db.py:2338`
- **0.21.1..1.0.2** — VERIFIED BY READING: `hermes_cli/kanban_db_connect.py:connect(db_path=path).close()` on a healthy existing, unfenced, owner-opened fixture; fresh process per board. `v2026.9.7:hermes_cli/kanban_db_connect.py:667`; `v1.0.2:hermes_cli/kanban_db_connect.py:737`

### projects-open
- **0.20.1..1.0.2** — VERIFIED BY READING: `hermes_cli/projects_db.py:connect(db_path=path)`; close returned connection `v2026.8.13:hermes_cli/projects_db.py:155`; `v1.0.2:hermes_cli/projects_db.py:114`

### executions-open
- **0.20.1..0.20.5** — VERIFIED BY READING: `cron.executions._initialize_schema(conn)`; commit staged transaction, close. `v2026.8.13:cron/executions.py:32`; `v2026.8.19:cron/executions.py:36`
- **0.20.6..1.0.2** — VERIFIED BY READING: `cron.executions._initialize_schema(conn)`; if incidents used, `cron.incidents._initialize_schema(conn)`; commit staged transaction, close. `v2026.8.27:cron/executions.py:36`; `v1.0.2:cron/executions.py:69`

### deliveries-open
- **0.21.1..0.21.2** — UNKNOWN exact isolated recipe. Narrow source witness `cron/delivery_queue.py:_transaction()`; not authorization to call the enclosing service. `v2026.9.7:cron/delivery_queue.py:81`; `v2026.9.11:cron/delivery_queue.py:81`
- **0.21.3..1.0.2** — VERIFIED BY READING: `cron/delivery_queue.py:_initialize_schema(conn)`; return without starting its surface `v2026.9.14:cron/delivery_queue.py:79`; `v1.0.2:cron/delivery_queue.py:89`

### notepad-open
- **0.20.1..1.0.2** — VERIFIED BY READING: `cron/notepad.py:_initialize_schema(conn)`; return without starting its surface `v2026.8.13:cron/notepad.py:46`; `v1.0.2:cron/notepad.py:48`

### api-compaction
- **0.22.1..0.23.2** — VERIFIED BY READING: `gateway/session_api_media.py:compact_settled_api_payloads(store)`; return without starting its surface `v0.22.1:gateway/session_api_media.py:102`; `v0.23.2:gateway/session_api_media.py:102`
- **0.23.3..1.0.2** — VERIFIED BY READING: `gateway/session_api_media.py:compact_settled_api_payloads(store)`; return without starting its surface `v0.23.3:gateway/session_api_media.py:70`; `v1.0.2:gateway/session_api_media.py:70`

### responses-open
- **0.20.1..0.22.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/platforms/api_server.py:ResponseStore()`; not authorization to call the enclosing service. `v2026.8.13:gateway/platforms/api_server.py:817`; `v0.22.2:gateway/platforms/api_server.py:695`
- **0.22.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/platforms/api_server_response_store.py:ResponseStore()`; not authorization to call the enclosing service. `v0.22.1:gateway/platforms/api_server_response_store.py:21`; `v1.0.2:gateway/platforms/api_server_response_store.py:33`

### idempotency-open
- **0.21.0..0.21.6** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/platforms/api_server_run_idempotency.py:RunIdempotencyStore.__init__(self, db_path: str=None)`; not authorization to call the enclosing service. `v2026.8.31:gateway/platforms/api_server_run_idempotency.py:34`; `v0.21.6:gateway/platforms/api_server_run_idempotency.py:65`
- **0.21.7..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/platforms/api_server_run_idempotency.py:RunIdempotencyStore.__init__(self, db_path: str | None=None)`; not authorization to call the enclosing service. `v0.21.7:gateway/platforms/api_server_run_idempotency.py:65`; `v1.0.2:gateway/platforms/api_server_run_idempotency.py:69`

### verification-open
- **0.20.1..1.0.2** — No offline recipe. A permitted live request reaches `agent/verification_evidence.py:_ensure_schema(conn)`; the forced reference open is not idle startup `v2026.8.13:agent/verification_evidence.py:101`; `v1.0.2:agent/verification_evidence.py:149`

### discord-open
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `plugins/platforms/discord/recovery.py:DiscordRecoveryStore._initialize(self, conn: sqlite3.Connection)`; not authorization to call the enclosing service. `v2026.8.13:plugins/platforms/discord/recovery.py:55`; `v1.0.2:plugins/platforms/discord/recovery.py:53`

### holographic-open
- **0.20.1..0.21.6** — UNKNOWN exact isolated recipe. Narrow source witness `plugins/memory/holographic/store.py:MemoryStore._init_db(self)`; not authorization to call the enclosing service. `v2026.8.13:plugins/memory/holographic/store.py:170`; `v0.21.6:plugins/memory/holographic/store.py:126`

### retain-open
- **0.20.1..0.23.5** — UNKNOWN exact isolated recipe. Narrow source witness `plugins/memory/retaindb/__init__.py:_WriteQueue.__init__(self, client: _Client, db_path: Path)`; not authorization to call the enclosing service. `v2026.8.13:plugins/memory/retaindb/__init__.py:359`; `v0.23.5:plugins/memory/retaindb/__init__.py:187`

### metrics-open
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/observability/shared_metrics.py:SharedMetricsStore._ensure_schema(self)`; not authorization to call the enclosing service. `v2026.8.13:hermes_cli/observability/shared_metrics.py:300`; `v1.0.2:hermes_cli/observability/shared_metrics.py:547`

### metrics-compact
- **0.21.6..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/observability/shared_metrics.py:SharedMetricsStore.create_and_export_package_if_due(self)`; not authorization to call the enclosing service. `v0.21.6:hermes_cli/observability/shared_metrics.py:447`; `v1.0.2:hermes_cli/observability/shared_metrics.py:492`

### metrics-latch
- **1.0.0..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/observability/shared_metrics.py:SharedMetricsStore.record_counter_once_per_day(self, metric_name: str, dimensions: dict[str, str], resource: dict[str, str])`; not authorization to call the enclosing service. `v1.0.0:hermes_cli/observability/shared_metrics.py:352`; `v1.0.2:hermes_cli/observability/shared_metrics.py:352`

### welcome-guest
- **0.22.0..1.0.2** — Call `hermes_cli.welcome_trial.settle_interrupted_claim()` with fixture-only marker locations and staged guest stores before the historical grandfather probe. Exercise the primary marker through its caller only. `v0.22.0:hermes_cli/welcome_trial.py:115–151`, `v1.0.2:hermes_cli/welcome_trial.py:142–156`.
- **0.22.0..0.22.4** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/welcome_trial.py:grandfather_existing_guest()`; not authorization to call the enclosing service. `v0.22.0:hermes_cli/welcome_trial.py:132`; `v0.22.4:hermes_cli/welcome_trial.py:132`

### resume-import
- **0.20.6..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `tui_gateway/methods_session.py:_(rid, params: dict)`; not authorization to call the enclosing service. `v2026.8.27:tui_gateway/methods_session.py:15`; `v1.0.2:tui_gateway/methods_session.py:385`

### owner-boot
- **0.20.6..0.21.0** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state.py:SessionDB.backfill_null_session_profiles(self, profile_name: str)`; not authorization to call the enclosing service. `v2026.8.27:hermes_state.py:9388`; `v2026.8.31:hermes_state.py:10350`
- **0.21.1..0.22.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state_sessions.py:SessionSessionsMixin._own_profile_name(self)`; not authorization to call the enclosing service. `v2026.9.7:hermes_state_sessions.py:245`; `v0.22.2:hermes_state_sessions.py:330`
- **0.22.1..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/session_authority.py:backfill_legacy_session_owners(db)`; not authorization to call the enclosing service. `v0.22.1:gateway/session_authority.py:1034`; `v0.23.2:gateway/session_authority.py:1430`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/session_authority.py:backfill_legacy_session_owners(store)`; not authorization to call the enclosing service. `v0.23.3:gateway/session_authority.py:1478`; `v1.0.2:gateway/session_authority.py:1824`

### reset-reopen
- **0.20.1..0.21.0** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state.py:SessionDB.reopen_session(self, session_id: str)`; not authorization to call the enclosing service. `v2026.8.13:hermes_state.py:5156`; `v2026.8.31:hermes_state.py:7671`
- **0.21.1..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state_sessions.py:SessionSessionsMixin.reopen_session(self, session_id: str)`; not authorization to call the enclosing service. `v2026.9.7:hermes_state_sessions.py:445`; `v0.23.2:hermes_state_sessions.py:521`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `persistence/sqlite/conversation/_store/sessions.py:reopen_session(holder: StoreHolder, session_id: str)`; not authorization to call the enclosing service. `v0.23.3:persistence/sqlite/conversation/_store/sessions.py:460`; `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:506`

### route-load
- **1.0.1..1.0.2** — For gateway startup call `SessionPersistenceMixin._ensure_loaded_locked` under the fixture store lock, not the public first-touch loader. See `v1.0.1:gateway/session_persistence.py:752–794`, `v1.0.2:gateway/session_persistence.py:752–794`.
- **0.20.1..0.21.0** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/session.py:SessionStore._routing_scope(self)`; not authorization to call the enclosing service. `v2026.8.13:gateway/session.py:1324`; `v2026.8.31:gateway/session.py:1441`
- **0.21.1..1.0.0** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/session_persistence.py:SessionPersistenceMixin._ensure_loaded(self)`; not authorization to call the enclosing service. `v2026.9.7:gateway/session_persistence.py:207`; `v1.0.2:gateway/session_persistence.py:392`

### slack-adoption
- **0.20.1..1.0.2** — No offline recipe; see §1 and gateway §3 for ordinary lookup and the scoped handoff path from 0.21.4.

### native-adoption
- **0.22.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/session_local_migration.py:adopt_legacy_session(authority, actor, row)`; not authorization to call the enclosing service. `v0.22.1:gateway/session_local_migration.py:64`; `v1.0.2:gateway/session_local_migration.py:286`

### telegram-open
- **0.20.1..1.0.2** — No offline recipe; preserve absence and stored topic schema. See gateway §3 for live migration and read-heal spans.

### delivery-ledger
- **0.20.1..0.20.5** — Exercise `gateway.delivery_ledger._initialize_schema(conn)` on the fixture state connection, not a delivery. See `v2026.8.3:gateway/delivery_ledger.py:97,259,339`.
- **0.20.6..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/delivery_ledger.py:_connect()`; not authorization to call the enclosing service. `v2026.8.27:gateway/delivery_ledger.py:94`; `v0.23.2:gateway/delivery_ledger.py:179`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `persistence/sqlite/gateway/_delivery_ledger.py:_ensure_obligations_table(conn)`; not authorization to call the enclosing service. `v0.23.3:persistence/sqlite/gateway/_delivery_ledger.py:33`; `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:33`

### room-open
- **0.21.0..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_rooms.py:_initialize_schema(conn: sqlite3.Connection)`; not authorization to call the enclosing service. `v2026.8.31:gateway/hosted_rooms.py:440`; `v0.23.2:gateway/hosted_rooms.py:407`
- **0.23.3..1.0.2** — VERIFIED BY READING: `persistence/sqlite/gateway/_hosted_rooms_schema.py:_initialize_store(conn, db_path)`; return without starting its surface `v0.23.3:persistence/sqlite/gateway/_hosted_rooms_schema.py:248`; `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:256`

### room-handoff
- **0.22.6..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_rooms_gateway_import.py:import_standalone_rooms(target_db: Path, *, runtime_epoch: int | None=None)`; not authorization to call the enclosing service. `v0.22.6:gateway/hosted_rooms_gateway_import.py:120`; `v0.23.2:gateway/hosted_rooms_gateway_import.py:120`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_rooms_gateway_import.py:import_standalone_rooms(target_db: Path | None, *, runtime_epoch: int | None=None)`; not authorization to call the enclosing service. `v0.23.3:gateway/hosted_rooms_gateway_import.py:89`; `v1.0.2:gateway/hosted_rooms_gateway_import.py:89`

### room-driver
- **0.21.0..0.23.2** — VERIFIED BY READING: `gateway/hosted_room_driver.py:_initialize_schema(conn)`; return without starting its surface `v2026.8.31:gateway/hosted_room_driver.py:353`; `v0.23.2:gateway/hosted_room_driver.py:257`
- **0.23.3..1.0.2** — VERIFIED BY READING: `persistence/sqlite/gateway/hosted_room_driver.py:_initialize_schema(conn)`; return without starting its surface `v0.23.3:persistence/sqlite/gateway/hosted_room_driver.py:154`; `v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154`

### room-replica
- **0.21.0..0.23.2** — VERIFIED BY READING: `gateway/hosted_room_replicas.py:_initialize_replica_schema(conn)`; return without starting its surface `v2026.8.31:gateway/hosted_room_replicas.py:62`; `v0.23.2:gateway/hosted_room_replicas.py:37`
- **0.23.3..1.0.2** — VERIFIED BY READING: `persistence/sqlite/gateway/hosted_room_replicas.py:_initialize_replica_schema(conn)`; return without starting its surface `v0.23.3:persistence/sqlite/gateway/hosted_room_replicas.py:36`; `v1.0.2:persistence/sqlite/gateway/hosted_room_replicas.py:50`

### room-policy
- **0.21.0** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_room_policy_checkpoint.py:HostedRoomPolicyCheckpoint._initialize(self)`; not authorization to call the enclosing service. `v2026.8.31:gateway/hosted_room_policy_checkpoint.py:56`
- **0.21.1..0.22.5** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_room_policy_checkpoint.py:HostedRoomPolicyCheckpoint.__init__(self, db_path: DbPath)`; not authorization to call the enclosing service. `v2026.9.7:gateway/hosted_room_policy_checkpoint.py:106`; `v0.22.5:gateway/hosted_room_policy_checkpoint.py:111`
- **0.22.6..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_room_policy_checkpoint.py:HostedRoomPolicyCheckpoint.__init__(self, db_path: DbPath, *, max_active_events: int=MAX_ACTIVE_POLICY_EVENTS)`; not authorization to call the enclosing service. `v0.22.6:gateway/hosted_room_policy_checkpoint.py:116`; `v0.23.2:gateway/hosted_room_policy_checkpoint.py:145`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_room_policy_checkpoint.py:HostedRoomPolicyCheckpoint.__init__(self, store: Persistence, *, placement: HostedPlacement, max_active_events: int=MAX_ACTIVE_POLICY_EVENTS)`; not authorization to call the enclosing service. `v0.23.3:gateway/hosted_room_policy_checkpoint.py:23`; `v1.0.2:gateway/hosted_room_policy_checkpoint.py:23`

### room-replay
- **0.21.0..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_room_policy_checkpoint.py:HostedRoomPolicyCheckpoint.sync(self, *, room_id: str, latest_seq: int)`; not authorization to call the enclosing service. `v2026.8.31:gateway/hosted_room_policy_checkpoint.py:440`; `v1.0.2:gateway/hosted_room_policy_checkpoint.py:30`

### room-attachments
- **0.22.1..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_room_attachments.py:HostedRoomAttachmentStore._initialize(self, conn: sqlite3.Connection)`; not authorization to call the enclosing service. `v0.22.1:gateway/hosted_room_attachments.py:354`; `v0.23.2:gateway/hosted_room_attachments.py:355`
- **0.23.3..1.0.2** — VERIFIED BY READING: `persistence/sqlite/gateway/hosted_room_attachments.py:_initialize(conn)`; return without starting its surface `v0.23.3:persistence/sqlite/gateway/hosted_room_attachments.py:62`; `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:62`

### room-work
- **0.22.1..0.23.2** — VERIFIED BY READING: `gateway/hosted_room_work_storage.py:initialize(conn)`; return without starting its surface `v0.22.1:gateway/hosted_room_work_storage.py:11`; `v0.23.2:gateway/hosted_room_work_storage.py:11`
- **0.23.3..1.0.2** — VERIFIED BY READING: `persistence/sqlite/gateway/_hosted_work.py:initialize(conn)`; return without starting its surface `v0.23.3:persistence/sqlite/gateway/_hosted_work.py:46`; `v1.0.2:persistence/sqlite/gateway/_hosted_work.py:46`

### room-adopt
- **0.21.0** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_rooms.py:create_room(db_path: Path | str, *, room_id: Any, name: Any, members: Any, authority_gateway_id: Any, now: float | None=None)`; not authorization to call the enclosing service. `v2026.8.31:gateway/hosted_rooms.py:1414`
- **0.21.1..0.22.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_rooms.py:create_room(db_path: DbPath, *, room_id: Any, name: Any, members: Any, authority_gateway_id: Any, now: float | None=None)`; not authorization to call the enclosing service. `v2026.9.7:gateway/hosted_rooms.py:828`; `v0.22.2:gateway/hosted_rooms.py:857`
- **0.22.1..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_rooms.py:create_room(db_path: DbPath, *, room_id: Any, name: Any, members: Any, authority_gateway_id: Any, now: float | None=None, admit: Callable[[sqlite3.Connection], Any] | None=None)`; not authorization to call the enclosing service. `v0.22.1:gateway/hosted_rooms.py:865`; `v0.23.2:gateway/hosted_rooms.py:1084`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/hosted_rooms.py:create_room(store: Persistence, *, placement: HostedPlacement, room_id: Any, name: Any, members: Any, authority_gateway_id: Any, now: float | None=None, owner: HostedOwnerClaim | None=None)`; not authorization to call the enclosing service. `v0.23.3:gateway/hosted_rooms.py:826`; `v1.0.2:gateway/hosted_rooms.py:380`

### mail-drain
- **1.0.0..1.0.2** — For a fixture containing only provable suppressions, exercise the per-record call to `settle_quietly` with a staged queue, executions and jobs. Never transfer. See `v1.0.0:cron/bot_chat_legacy.py:138–162`.
- **0.21.4..0.22.2** — UNKNOWN exact isolated recipe. Narrow source witness `gateway/warning_notifications.py:warning_notifications_enabled(platform, user_config=None)`; not authorization to call the enclosing service. `v2026.9.21:gateway/warning_notifications.py:90`; `v0.22.2:gateway/warning_notifications.py:90`
- **0.22.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `cron/bot_chat_legacy.py:drain_legacy_pending()`; not authorization to call the enclosing service. `v0.22.1:cron/bot_chat_legacy.py:103`; `v1.0.2:cron/bot_chat_legacy.py:138`

### jobs-load
- **0.20.1..1.0.2** — VERIFIED BY READING: `cron/jobs.py:load_jobs()`; return without starting its surface `v2026.8.13:cron/jobs.py:1078`; `v1.0.2:cron/jobs.py:1386`

### jobs-scan
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `cron/jobs.py:_get_due_jobs_locked()`; not authorization to call the enclosing service. `v2026.8.13:cron/jobs.py:2638`; `v1.0.2:cron/jobs.py:3272`

### jobs-desktop
- **0.20.3..1.0.2** — No offline recipe; the mounted Desktop pane is the caller. See cron §3 for the exact release request and closure limits.

### jobs-redact
- **0.23.2..1.0.2** — The run-outcome anchor is the retained-error scrub loop, not the function entry: `v0.23.2:cron/jobs.py:2522–2525`; `v0.23.6:cron/jobs.py:2523–2525`; `v1.0.2:cron/jobs.py:2557–2560`.

### suggestions-save
- **0.20.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `cron/suggestions.py:_load_raw()`; not authorization to call the enclosing service. `v2026.8.13:cron/suggestions.py:76`; `v1.0.2:cron/suggestions.py:55`

### notify-identity
- **0.20.1..0.21.0** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/kanban_db.py:add_notify_sub(conn: sqlite3.Connection, *, task_id: str, platform: str, chat_id: str, thread_id: Optional[str]=None, user_id: Optional[str]=None, user_id_alt: Optional[str]=None, chat_type: Optional[str]=None, notifier_profile: Optional[str]=None, delivery_mode: Optional[str]=None, delivery_metadata: Optional[Mapping[str, Any]]=None)`; not authorization to call the enclosing service. `v2026.8.13:hermes_cli/kanban_db.py:10963`; `v2026.8.31:hermes_cli/kanban_db.py:11396`
- **0.21.1..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/kanban_db_notify.py:add_notify_sub(conn: sqlite3.Connection, *, task_id: str, platform: str, chat_id: str, thread_id: Optional[str]=None, user_id: Optional[str]=None, user_id_alt: Optional[str]=None, chat_type: Optional[str]=None, notifier_profile: Optional[str]=None, delivery_mode: Optional[str]=None, delivery_metadata: Optional[Mapping[str, Any]]=None)`; not authorization to call the enclosing service. `v2026.9.7:hermes_cli/kanban_db_notify.py:67`; `v1.0.2:hermes_cli/kanban_db_notify.py:67`

### tui-reclaim
- **0.23.1..1.0.2** — No offline recipe; use kanban §3 for live poll evidence and its 0.23.6 narrowing.

### worker-retag
- **0.20.1..0.21.0** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state.py:SessionDB.retag_kanban_worker_sessions(self, workspaces_root: str)`; not authorization to call the enclosing service. `v2026.8.13:hermes_state.py:10682`; `v2026.8.31:hermes_state.py:14862`
- **0.21.1..0.22.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/kanban_db_dispatch.py:_default_spawn(task: Task, workspace: str, *, board: Optional[str]=None)`; not authorization to call the enclosing service. `v2026.9.7:hermes_cli/kanban_db_dispatch.py:2163`; `v0.22.2:hermes_cli/kanban_db_dispatch.py:2828`

### acp-cwd
- **0.21.4..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state_sessions.py:SessionSessionsMixin.backfill_acp_session_cwd(self)`; not authorization to call the enclosing service. `v2026.9.21:hermes_state_sessions.py:836`; `v0.23.2:hermes_state_sessions.py:909`
- **0.23.3..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `acp_adapter/session.py:SessionManager._get_db(self)`; not authorization to call the enclosing service. `v0.23.3:acp_adapter/session.py:392`; `v1.0.2:acp_adapter/session.py:392`

### project-roots
- **0.20.1..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `tui_gateway/git_probe.py:common_repo_root(cwd: str)`; not authorization to call the enclosing service. `v2026.8.13:tui_gateway/git_probe.py:141`; `v0.23.2:tui_gateway/git_probe.py:101`
- **0.23.3..1.0.2** — VERIFIED BY READING: `persistence/sqlite/conversation/_store/sessions.py:backfill_repo_roots(holder, verified_cwd_to_root)`; return without starting its surface `v0.23.3:persistence/sqlite/conversation/_store/sessions.py:566`; `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612`

### display-read
- **0.21.2..0.23.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_state_messages.py:SessionMessagesMixin._display_dedupe_key(self, row)`; not authorization to call the enclosing service. `v2026.9.11:hermes_state_messages.py:676`; `v0.23.2:hermes_state_messages.py:1107`
- **0.23.3..1.0.2** — VERIFIED BY READING: `persistence/sqlite/conversation/_store/messages.py:_ensure_display_order(holder, session_id)`; return without starting its surface `v0.23.3:persistence/sqlite/conversation/_store/messages.py:1198`; `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1261`

### setup-adopt
- **0.21.5** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/setup_profile.py:find_setup_profile()`; not authorization to call the enclosing service. `v2026.9.24:hermes_cli/setup_profile.py:52`

### returning-user
- **0.21.6..0.21.7** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/setup_profile.py:read_state()`; not authorization to call the enclosing service. `v0.21.6:hermes_cli/setup_profile.py:146`; `v0.21.7:hermes_cli/setup_profile.py:146`

### desktop-lift
- **0.21.2..1.0.2** — UNKNOWN callable. Use the individual tagged variants linked in §1, not a guessed modern import. 

### model-files
- **0.21.1..0.21.5** — Isolate the directory branch of `ensure_local_runtime` with fixture configuration. Do not launch an engine. See `v2026.9.7:hermes_cli/local_runtime/bootstrap.py:175–234`.
- **0.21.6..1.0.2** — UNKNOWN exact isolated recipe. Narrow source witness `hermes_cli/local_runtime/bootstrap.py:adopt_legacy_models()`; not authorization to call the enclosing service. `v0.21.6:hermes_cli/local_runtime/bootstrap.py:92`; `v1.0.2:hermes_cli/local_runtime/bootstrap.py:93`

### dashboard-scan-snapshot
- **0.20.4..1.0.2** — VERIFIED BY READING: `plugins/hermes-achievements/dashboard/plugin_api.py:_data_file('scan_snapshot.json')`; return without starting its surface `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164`; `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161`

### dashboard-scan-checkpoint
- **0.20.4..1.0.2** — VERIFIED BY READING: `plugins/hermes-achievements/dashboard/plugin_api.py:_data_file('scan_checkpoint.json')`; return without starting its surface `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164`; `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161`

### dashboard-state
- **0.20.4..1.0.2** — VERIFIED BY READING: `plugins/hermes-achievements/dashboard/plugin_api.py:_data_file('state.json')`; return without starting its surface `v2026.8.18:plugins/hermes-achievements/dashboard/plugin_api.py:164`; `v1.0.2:plugins/hermes-achievements/dashboard/plugin_api.py:161`

### home-ensure
- **0.20.1..1.0.2** — Call `hermes_cli.config.ensure_hermes_home()` in the fixture and compare only the durable directory projection. See `v2026.8.3:hermes_cli/config.py:867–934`.

### install-identity
- **0.20.4..1.0.2** — Use `hermes_cli.web_server._read_or_create_install_id()` through 0.20.6 and `hermes_cli.install_identity.read_or_create_install_id(root)` thereafter. See `v2026.8.18:hermes_cli/web_server.py:3337–3368`.

### prompt-index
- **0.20.1..1.0.2** — Upstream reference only, not a producer or receipt: `prompt-index` writes nothing offline (F2=A), so the tool's fixture expects an absent, malformed or stale snapshot to stay exactly as it is. `agent.prompt_builder.build_skills_system_prompt` with a fixture inventory shows the snapshot a later real prompt build writes. See also `v1.0.2:agent/prompt_builder.py:1245,1458–1462`. See `v2026.8.3:agent/prompt_builder.py:1352–1447`.

### channel-index
- **0.20.1..1.0.2** — Await `gateway.channel_directory.build_channel_directory` with offline fixture adapters and known sessions. See `v2026.8.3:gateway/channel_directory.py:142–209`.

### boot-record
- **0.21.6..1.0.2** — Use `hermes_cli.boot_bootstrap._write_record(path, identity, results)` with known fixture results, not the bootstrap runner. See `v0.21.6:hermes_cli/boot_bootstrap.py:105–134`.

## 6. What does not fit

- **One ID can describe multiple Hermes entries.** `executions-declared-schema` includes independent incident and execution constructors on the same DB. The phase list composes them on the staged file; it does not assert one calls the other. `state-open` includes resumed maintenance and a later settlement probe. Likewise `config-first-stamp` can be reached from migration entry and an outgoing save. These are grouped by datum and ownership, not a single Python call.
- **Gateway startup fixes the load path.** Use the lock-held path at every target. Before adapters connect, both clean marker discard and crash-ledger recovery load under the store lock (`v1.0.2:gateway/run_startup.py:731–759,1696–1705`, `v1.0.2:gateway/session_lifecycle.py:237–242,335–343`). For a selected startup reopen invoke the per-parent writer inside the stale verdict, not in the no-write `reset-reopen` slot. A public method can instead be first outside startup (`v1.0.2:gateway/session_persistence.py:407–413,435–495,775–794`); that is not this pass. At `v1.0.1:gateway/session_persistence.py:752–794` and `v1.0.2:gateway/session_persistence.py:752–794`, ensure the sessions directory, load scoped DB rows and retain success and entry presence, import the legacy mirror, set loaded and DB-success flags, heal missing origins, then clear the fallback baseline on success or capture healed data on failure. If retired mirror entries were skipped and DB load succeeded, save now and strip directly if mirror writes are disabled. Only then prune stale sessions. For each ended entry check the local receipt first, then delegate capture with immediate owner reopen, then generic peer healing. Save again for pruned or recovered entries (`v1.0.1:gateway/session_persistence.py:902–960`, `v1.0.2:gateway/session_persistence.py:902–960`). A subsequent loaded call reconciles recovered routing, promotes held routes and saves if owed or due for retry. G04 concerns unresolved original scope, not loader choice. Preserve the config stamp/effect schedule and the pre/post-init FTS stamp separately.
- **Progressive work.** For a fresh state DB seed only tagged markers. For an existing DB, loop UID/refusal/FTS work on the staged image using target cursors, committing intermediate batches to the staged DB if required. Stop at durable done/no eligible candidate; unchanged progress with obligations is owed/failure, not convergence. Native C/FTS absence is not a reason to synthesize tables or markers. For room replay keep the persisted per-room upper cursor, drain pages without fabricating events; for catalog-name folds use only newly added column and real rows (`gateway.md` §3).
- **Cross-store barriers.** A transfer can create new destination rows after the initial open. Execute TO’s real insert/import hooks on those rows and recheck affected owner/UID/display/lineage predicates without resetting global done flags. The repeated predicate belongs to the original owner, not a second membership assignment. Unknown destination → leave all participants unchanged.
- **Multi-datum writes (owner → operation):** `home-ensure` → durable directories; `state-open` → state and eligible schema cache; `jobs-load` → cron directories and eligible job repair; `metrics-open` → private store parents and only proved save receipts; `boot-record` → actual results per installation/profile; `seed-profile-env` → root read, per-profile seeds; `config-migration` → dotenv sanitizer, #13/#49 and browser config and split-use/notification data plus roster SOUL cleanup; `relay-exporters` → TOML and env; `pool-open` → cross-owner OAuth forks; `welcome-guest` → root config only (external marker and coupled stamp withheld); `route-load` → DB rows and mirror; `room-open` → rooms-import-pre-isolation reads root state and writes shared DB; `room-handoff` → source fence/receipt and destination copy; `resume-import` → donor/recipient state and applicable destination projects; `mail-drain` → queued file plus delivery schema, outcome ledger and guarded jobs document. File-family moves: `config-backups`, `pairing-open`, `skill-sync`, `checkpoint-open`, the three `dashboard-*` copy owners, `desktop-lift`, `model-files`. Check independent levels before touching any member. A read of another datum is not a write: e.g. API response settlement reads same-home state, and only the live Projects refresh writes session roots, not projects.db.

Missing required outputs are transaction participants. Unknown inventory, identity, modes, parent staging, external plugin material or boot results leave their dependent writes owed, not empty defaults. Runtime-only siblings are excluded.

### Conversion inputs and damage boundaries

Use the bound installation’s physical paths, not overlay paths. Copy release constants from the target tag, never import running Hermes, read an arbitrary shell, execute a plugin or query a keychain. Use a single aware instant per due scan, actual configured/local time rules for first-add deadlines, and current UID or process SID only where TO uses that OS subject. Preserve fresh UUID relationships on reread and rollback. For worker retag, only evaluate the tagged-shaped, read-only residual and refusal barrier. Keep unresolved candidates and their gate open; no historical sweep or implied completion.

Q6: never register or write the external reservation or H30/H12 marker; withhold the coupled H13 stamp. A new installation ID cannot recover a lost room owner. `install-identity` checks the lock sidecar independently when a target creates it. Q01 and K01 recovery preimages, diagnostic copies and sidecars are transaction participants, not discretionary maintenance.

The following are input errors, not additional user-facing notices. Apply the owning catalogue §3 lines at the tagged loader, including successful repair even where a later release would refuse. Preserve preimages and sidecars. On success no hold remains; otherwise isolate the smallest named scope and report the error by audit ID. Preserve actual progress and refuse the atomic pair before publication if any mandatory dependent write cannot be isolated. Never synthesize completion or hide an error behind a fallback. LEFT-TO-HERMES-TRIAGE.md §4 supersedes the older blocked-input table.

- C01 (config §3): Held home stays byte-identical; name the affected file.
- A02 (credentials §3): File and dependent settings.
- A03 (credentials §3): Participating auth stores; no diagnostic copy in a held home.
- A30 (credentials §3): Nonconvergent Anthropic priority normalization; preserve the affected provider slice.
- A12 (credentials §3): One pool entry.
- H14 (home-layout §3): Profile only on write failure.
- J20 (cron §3): Mixed suggestion array; keep the document byte-untouched. J12 is a live request/error boundary, not an offline diagnostic.
- J14 (cron §3): Jobs document on failure.
- J19 (cron §3): Non-progressing execution status rebuild with a CHECK proven to reject a target status; keep declaration and rows. Unknown witness means report unknown and follow the tagged literal rebuild, not a J19 finding.
- J17 (cron §3): One pending directory.
- G11 (gateway §3): Source and dependent rooms.
- G13 (gateway §3): Unmatched rooms only.
- G15 (gateway §3): Affected room projection.
- K01 (kanban §3): Board and cross-board uniqueness proofs.
- S07 (state-backfills §3): State store ladder.
- S09 (state-backfills §3): Affected IDs and queue.
- S10 (state-backfills §3): Unreachable display rows.
- S11 (state-schema / state-backfills / gateway §3): preserve damaged row metadata under exact tagged guards, continue tagged work and eligible numbered publication; names-only store and row ID. A tagged failure (e.g. selected reopen UPDATE) stays failure, not a skip.
- S21 (state-backfills §3): On reached startup apply the one tagged API compaction sweep, including actual partial media conversions, then report the store path only. A later migration or another run of the same migration is a new sweep. No notice or veto.
- Q01 (state-schema §3): Home; whole pair if shared authority.
- F04 (state-fts §3): Index and dependent rung.
- F06 (state-fts §3): A reached frontier consumer and dependent layout, or conflicting retirement trash; no veto on a tagged rebuild that supersedes the frontier.
- O18 (other-stores §3): A duplicate run ID prevents creation of `run_idempotency_run_id`; preserve both rows and publish the committed ADD prefix, reporting store and index. No chmod after the failure.
- K14 (kanban §3): Distinct board names on one device/inode; withhold all affected names before writable preflight.
- Q06 (state-schema §3): Disagreeing typed version rows; leave that store family untouched with a diagnostic naming it, not a §4 notice.

**Declared deviations, not input errors or notices:** F07 (state-fts §3) omits duplicate T chunks after a proved same-invocation rung 30, keeps the rest of the worker and verifies touched families against source. Q05 (state-schema §3) reserves the entire quarantine destination family without overwriting existing recovery data.

|Audit ID|Owning routine|Declared deviation|
|---|---|---|
|K11|`kanban-declared-schema`|Keep original board on unsuccessful partial REINDEX; discard staged repair but retain diagnostic backup.|
|K12|`kanban-declared-schema`|Hash and copy the post-probe image from a private recovered family, never probe the original read/write.|
|J22|`executions-widen-status`, `deliveries-declared-schema`|Reject whole release pair on newly introduced FK violation; retain preimage.|
|Q08|`state-declared-schema`|Create no schema cache directory lacking owner read or write (umask leaving 0500/0400/000/0300); write no cache file into another user's existing directory without read, nor a leaf whose mkstemp mode would lack owner read. Hermes re-derives the reference in memory and persists it only when permissions allow.|
|Q09|`state-declared-schema`|At 0.20.1–0.21.2 publish a fresh `state.db` whose SQLite creation mode (0644 under the umask) lacks owner read with owner read added.|

### CATALOGUE ISSUES

- `cron.md` §3 `executions-declared-schema` owns two independently invoked initializers. An exact literal one-Hermes-entry-to-one-pass assignment and exactly-one membership cannot both hold without splitting this ID or explicitly accepting the composed phase.
- `credentials.md` §3 `proxy-directory-mode` targets a directory, not a staged file inode. Rule 9 resolves staged **file** chmod (`vault-file-key-mode`); it does not by itself establish safe directory metadata commit. Do not chmod the live proxy tree. See engine/api.py HomeView and DESIGN §5 rule 9.

- Catalogue labels allocating `oauth-consolidate-forks` to each named home describe participants correctly, but a single root-first each-home sweep does not ensure the root pool is seeded *after* a later profile adoption. `pool-open` explicitly coordinates the independently level-checked members to a fixed point (credentials §4).

### UNKNOWNS

- UNKNOWN exact side-effect-free golden driver wherever §5 identifies only a source witness. This includes branches requiring actual clients, an SDK, a scoped live request, native CJK extension, identity, release manifests or host evidence; the target sequence is not a recipe to start those systems.
- UNKNOWN whether past launch clocks or overrides (not the current scan time or local zone), repository roots, serving identities, backend capabilities and remote provenance can be reconstructed. Preserve and report rather than synthesize evidence.
- UNKNOWN safe atomic application where a later-level ancillary datum would need modification, a directory mode cannot be staged, or an external marker lacks explicit registration and rollback support. Membership coverage does not settle these cases.

### Mechanical validation

`python3 docs/catalogue/check_passes.py` from `upgrade-tool/` (target order is data order):

```text
0.20.1: 37 passes, 130 slots
0.20.2: 38 passes, 140 slots
0.20.3: 39 passes, 141 slots
0.20.4: 43 passes, 145 slots
0.20.5: 43 passes, 148 slots
0.20.6: 46 passes, 153 slots
0.21.0: 53 passes, 160 slots
0.21.1: 56 passes, 176 slots
0.21.2: 60 passes, 184 slots
0.21.3: 61 passes, 193 slots
0.21.4: 64 passes, 202 slots
0.21.5: 67 passes, 190 slots
0.21.6: 70 passes, 210 slots
0.21.7: 69 passes, 209 slots
0.22.0: 69 passes, 211 slots
0.22.2: 69 passes, 211 slots
0.22.1: 72 passes, 222 slots
0.22.3: 72 passes, 226 slots
0.22.4: 72 passes, 226 slots
0.22.5: 72 passes, 224 slots
0.22.6: 73 passes, 235 slots
0.22.7: 73 passes, 235 slots
0.23.0: 73 passes, 236 slots
0.23.1: 74 passes, 241 slots
0.23.2: 77 passes, 246 slots
0.23.3: 77 passes, 249 slots
0.23.4: 77 passes, 249 slots
0.23.5: 77 passes, 249 slots
0.23.6: 77 passes, 257 slots
1.0.0: 78 passes, 265 slots
1.0.1: 79 passes, 208 slots
1.0.2: 79 passes, 208 slots
no problems
```
