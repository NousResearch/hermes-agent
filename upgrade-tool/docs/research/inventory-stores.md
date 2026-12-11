Chain order (data order): v0.22.0 -> v0.22.2 -> v0.22.1 -> v0.22.3 -> ... -> v1.0.2

# SQLite stores — v0.22.0 through v1.0.2

## 1. Store table

`H` = relative to the selected home (root **or** named profile); `R` = relative to installation root. `all` = v0.22.0 through v1.0.2 inclusive **code availability**, not a promise the file exists. Four owner columns are tags, not dates. `=` repeats the preceding owner. `W` = requests WAL with fallback, **not** a promise of `journal_mode=wal`; `F` = foreign keys on; `FULL` = synchronous FULL. `default` = no journal change in the cited opener, not a directive to change an existing file to DELETE. Path overrides, notably Kanban's, are not extra stores. `G/` below abbreviates `persistence/sqlite/gateway/`, `C/` = `hermes_cli/`, `API/` = `gateway/platforms/`. Expand these in pointers.

|ID / relative path|Scope, releases|v0.22.0 opener|v0.23.2|v0.23.3|v1.0.2|Connection / path evidence|
|---|---|---|---|---|---|---|
|S `state.db`|H all|`hermes_state.py` (SessionDB), `hermes_state_{common,schema,fts,search}.py`|=|`persistence/sqlite/_holder.py`, `_schema.py`, `_schema_ddl.py`|=|W,F, configurable cache/mmap/temp store/synchronous/autocheckpoint/journal-size; per-file generation `application_id`, only minted while zero; not an app constant or release. `v0.22.0:hermes_state.py:1193`, `v1.0.2:persistence/sqlite/_holder.py:555-565,1114-1149`, `v1.0.2:sqlite_support.py:752-780`.|
|H `shared-state.db`|R all; **not** a shared sessions DB|`gateway/hosted_rooms.py`, `gateway/hosted_room_{driver,replicas,policy_checkpoint}.py`|same + attachments/work|`G/_hosted_store.py`, hosted repositories; legacy gateway modules also still present|`G/_hosted_store.py` + repositories|W,F, 10s; reader without journal change can initialize via writer if missing/unready. Named profile resolves beside `profiles/`, **not** beside its `state.db`. `v0.22.0:gateway/hosted_rooms.py:413,440`, `v1.0.2:G/_hosted_store.py:3,41,60-90`.|
|K `kanban.db`|R all|`C/kanban_db.py`, `C/kanban_db_connect.py`|=|=|=|W,F,FULL; busy timeout, autocheckpoint 100, journal limit 8388608, secure_delete and cell_size_check ON; passive checkpoint. `v0.22.0:C/kanban_db.py:428-436,593`, `v1.0.2:C/kanban_db_connect.py:62-78,227-244,654-681`.|
|K′ `kanban/boards/<slug>/kanban.db`|R all; one file **per nondefault board**|same K|=|=|=|Same schema and pragmas; default is top-level, `HERMES_KANBAN_HOME` and board-specific path resolution matter. `v1.0.2:C/kanban_db.py:402-416,487,541-567`; `git show v0.22.0:hermes_cli/kanban_db.py` (`_board_path`).|
|P `projects.db`|H all|`C/projects_db.py`|=|=|=|W,F. `v0.22.0:C/projects_db.py:25,114-133` = `v1.0.2:C/projects_db.py:25,114-133`.|
|R `response_store.db`|H all|`API/api_server.py:695`|`API/api_server_response_store.py`|=|=|W; may fall back to `:memory:` if connection fails. `v1.0.2:API/api_server_response_store.py:59-72`. Still inline at v0.22.2, not a filename change.|
|I `runs_idempotency.db`|H all|`API/api_server_run_idempotency.py`|=|=|=|W; constructor selects home path or memory. `v0.22.0:API/api_server_run_idempotency.py:88-108`; `v1.0.2:API/api_server_run_idempotency.py:73-112`.|
|V `verification_evidence.db`|H all|`agent/verification_evidence.py`|=|=|=|W via open_db. `v0.22.0:agent/verification_evidence.py:119-133`; `v1.0.2:agent/verification_evidence.py:123-154`.|
|E `cron/executions.db`|H all|`cron/executions.py` AND `cron/incidents.py`|=|=|=|W,FULL, execution busy timeout raised at v0.23.6 to handoff grace; incidents uses default timeout. `v0.22.0:cron/executions.py:53`, `v0.22.0:cron/incidents.py:60-79`, `v0.23.6:cron/executions.py:49,65`, `v1.0.2:cron/executions.py:56-72`, `v1.0.2:cron/incidents.py:53-75`.|
|D `cron/deliveries.db`|H all|`cron/delivery_queue.py`|=|=|=|W,FULL, chmod 0600 best effort. `v0.22.0:cron/delivery_queue.py:82,110`, `v1.0.2:cron/delivery_queue.py:77-89,139-151`.|
|N `cron/notepad.db`|H all|`cron/notepad.py`|=|=|=|W; `v0.22.0:cron/notepad.py:32-50` = `v1.0.2:cron/notepad.py:32-50`.|
|M `telemetry/shared_metrics/metrics.sqlite3`|H all; *shared* describes metrics, not home scope|`C/observability/shared_metrics.py`|=|=|=|`sqlite3.connect` + busy_timeout; no WAL request in `_connection`. Private file 0600, parent and outbox 0700. `v1.0.2:C/observability/shared_metrics.py:210-218,528-537`; same path used by `v1.0.2:C/observability/relay_shared_metrics.py:1437`.|
|J `gateway/discord_message_recovery.db`|H all|`plugins/platforms/discord/recovery.py`|=|=|=|W; `discord_recovery.db` is a log label, **not** another file. `v0.22.0:plugins/platforms/discord/recovery.py:59-73`; `v1.0.2:plugins/platforms/discord/recovery.py:18,28-33,55-71`.|
|X `platforms/matrix/store/crypto.db` (legacy `matrix/store/crypto.db`)|H all, optional Matrix E2EE|`plugins/platforms/matrix/adapter.py` + mautrix|=|=|=|SDK SQLite URL and `PgCryptoStore.upgrade_table`, not Hermes `open_db`. Journal/pragmas UNKNOWN. `v0.22.0:plugins/platforms/matrix/adapter.py:811-816,1200-1201`; `v0.23.2` and `v0.23.3` same path `:682,1067`; `v1.0.2` `:642-647,1032-1056`.|
|Q `retaindb_queue.db`|H v0.22.0–v0.23.5 in tree; external provider from v0.23.6|`plugins/memory/retaindb/__init__.py`|=|=|external (catalog)|Plain sqlite3, timeout 30s. `v0.22.0:plugins/memory/retaindb/__init__.py:185-205,344-345`; `git diff --name-status v0.23.5 v0.23.6 -- '*retaindb*'`. No evidence of conversion to another database.|
|Y `memory_store.db`|H all, external Holographic plugin|external|=|=|=|Documented path, not an in-tree DB opener. Optional per-user/chat files too. `v0.22.0:website/docs/user-guide/features/memory-providers.md:581,601`; `v1.0.2:apps/docs/content/en/user-guide/features/memory-providers.md:580,600`; `v1.0.2:plugin-catalog/holographic.yaml:6`.|
|Z `plugin-data/<plugin>/data.db` (or supplied basename)|H all, API convention, not a mandatory file|`plugins/plugin_storage.py:36`|=|=|=|W,F; no DDL from helper. `v1.0.2:plugins/plugin_storage.py:27-47`; `git grep -n 'plugin_db(' v1.0.2 -- '*.py' ':!tests'` finds no first-party calling plugin.|

**Browser-owned SQLite images also kept in the home.** These have no Hermes schema migration or version constant at any of the 18 tags. Unlike the stores above, Hermes copies the entire database image from an external live browser: the source of the schema, all version stamps, and the table contents is Chromium, not the Hermes tag. Scope H, first v0.22.0, last v1.0.2 for each row; at all four requested tags the copy owner is `hermes_cli/browser_connect.py`. Source: `v0.22.0:C/browser_connect.py:382,427`; `v0.23.2:C/browser_connect.py:383,428`; `v0.23.3:C/browser_connect.py:383,428`; `v1.0.2:C/browser_connect.py:413-423,460-505,515-535`. Prefix below is `browser-profile/<browser>/Default/`.

| relative to prefix | Trigger and treatment |
|---|---|
| `Cookies` | Per-consented browser launch; required session auth if present. |
| `Network/Cookies` | Alternate Chromium location, same copy rule. |
| `Login Data` | Optional password DB; final opener can skip a locked source. |
| `Login Data For Account` | Account-scoped equivalent; same treatment. |
| `Web Data` | Optional autofill DB; same treatment. |

No release floor for any of the five, in **all 17 pairs**: no Hermes-written schema stamp. First snapshot may copy further browser-defined DBs; the enumerated five are the explicit refresh list. Backup API folds in committed WAL, no stale sidecar copying; never restore a raw main file over a locked destination. Consent-off cleanup is a separate action. `v1.0.2:C/browser_connect.py:405-418,478-535,773,830`; `v1.0.2:browser/session_real_profile.py:101-122`. Do **not** go outside the home, query saved credentials, or launch a browser to reproduce application schema migration. For refresh-policy deltas rather than schema use `git diff A B -- hermes_cli/browser_connect.py browser/session_real_profile.py`.

**Not separate live home stores:**

- `lost_and_found.db` is real, but is `.recover` output **in the recovery snapshot temporary directory**, not a root/profile database to upgrade in place. `v0.22.0:C/session_recovery.py:1080`, `v1.0.2:persistence/sqlite/admin/_recovery.py:320,1077,1235`; `v1.0.2:persistence/sqlite/admin/_lost_and_found.py:185,698,723,835,879` map recoverable rows, stub missing parents and rebuild FTS in the destination. `probe.db` is a temporary SQLite CLI capability check (`:162-165`). `recovered-state.db` is an example of a user-selected output (`v1.0.2:C/doctor_state.py:319`).
- Don't migrate backups or retired WAL evidence as if they were live stores. Quarantine/salvage writes include `<name>.retired-wal-<timestamp>-<pid>/` (can contain just a header), malformed-backup and source bundles. `v1.0.2:persistence/sqlite/_state/dbfile.py:493-506,673-700`. `hermes_state.db` appears in a profile exclusion list (`v1.0.2:C/profiles.py:243-245`), not evidence of a current opener.
- `plugins/hermes-achievements` persists unlocks in **JSON**, not a new db (`v1.0.2:plugins/hermes-achievements/README.md:99`, `dashboard/plugin_api.py:142-143,201-206`). Kanban dashboard shares the board store. Third-party plugin stores, files opened as tool inputs and external-agent imports are not targets under this name alone.
- Common W implementation: `v0.22.0:C/sqlite_util.py:18-61`, `v1.0.2:C/sqlite_util.py:18-61`, `v1.0.2:sqlite_support.py:126-129,752-780,811-852`. No explicit `auto_vacuum` setter found by `git grep -in 'pragma auto_vacuum' TAG -- '*.py' ':!tests'`; do not infer incremental vacuum from incremental **FTS merge**.

## 2. Versions and change mechanisms

### Stamp table (all stores; projection by column gives the per-store tag history)

S is `SELECT version FROM schema_version LIMIT 1`, **not** `PRAGMA user_version` or SQLite's DDL cookie. FTS = independently tracked `state_meta.fts_storage_version` target; TG = lazy `state_meta.telegram_dm_topic_schema_version`; HR = **per room** `hosted_room_policy_transcript_state.schema_version` (both placements). V = verification `meta.schema_version`; M = `telemetry_state.schema_version`, not export package version. `∅` = no application-wide migration version in inspected DDL; it does not mean no migration. X/Y/Z are SDK/provider/caller defined (`?`); Q is unversioned while bundled. Evidence: `git grep -nE '^(SCHEMA_VERSION|FTS_STORAGE_VERSION|_TRANSCRIPT_SCHEMA_VERSION|_VERIFY_SCHEMA_VERSION|_STORE_SCHEMA_VERSION) =|telegram_dm_topic_schema_version' TAG -- 'hermes_state*.py' 'persistence/sqlite/*' 'gateway/hosted_room_policy_checkpoint.py' 'agent/verification_evidence.py' 'hermes_cli/observability/shared_metrics.py'`; unversioned DDL and SQL readers below.

|Tag|S|FTS|TG|HR|V|M|K,K′,P,R,I,E,D,N,J|X,Y,Z|Q|
|---|---:|---:|---:|---:|---:|---:|---|---|---|
|v0.22.0|31|3|3|1|1|2|∅|?|∅|
|v0.22.2|31|3|3|1|1|2|∅|?|∅|
|v0.22.1|31|3|3|4|1|2|∅|?|∅|
|v0.22.3|32|3|3|4|1|2|∅|?|∅|
|v0.22.4|32|3|3|4|1|2|∅|?|∅|
|v0.22.5|32|3|3|4|1|2|∅|?|∅|
|v0.22.6|32|3|3|4|1|2|∅|?|∅|
|v0.22.7|32|3|3|4|1|2|∅|?|∅|
|v0.23.0|32|3|3|4|1|2|∅|?|∅|
|v0.23.1|33|3|3|5|1|2|∅|?|∅|
|v0.23.2|33|3|3|5|1|2|∅|?|∅|
|v0.23.3|33|3|3|5|1|2|∅|?|∅|
|v0.23.4|33|3|3|5|1|2|∅|?|∅|
|v0.23.5|33|3|3|5|1|2|∅|?|∅|
|v0.23.6|34|3|3|5|1|2|∅|?|external|
|v1.0.0|35|3|3|5|1|2|∅|?|external|
|v1.0.1|35|3|3|5|1|2|∅|?|external|
|v1.0.2|35|3|3|5|1|2|∅|?|external|

### S — open-time state schema

- Writable holder, not a simple `open(mode=ro)`. At baseline `v0.22.0:hermes_state_schema.py:922-1007`; final `v1.0.2:persistence/sqlite/_schema.py:1062-1168`. First executes `SCHEMA_SQL`; add missing columns from live `table_info`, not from a version ledger. Final derives reference columns by applying canonical DDL to a reference DB, memoizes by DDL hash under `<home>/cache/schema_columns.json` (`:796-876`). ALTER appends columns; *physical order need not match a newly created file*. `v1.0.2:persistence/sqlite/admin/_schema_history.py:1-24,68-81`. Don't rebuild every table to match a dump.
- Main DDL authorities: `v0.22.0:hermes_state_common.py:283,306` and `git grep -n '^CREATE ' v0.22.0 -- hermes_state_common.py`; `v1.0.2:persistence/sqlite/_schema_ddl.py:179-545`. Covers schema_version, system_prompts, sessions, messages, session_model_usage, state_meta, gateway_routing, gateway_hygiene_state, conversation_generations, gateway_heartbeats, compression_locks, session_turn_leases, async_delegations; later runtime_epoch/session_admissions/worker_executions/worker_receipts and resumable_subagents. Indexes on additive columns and revision triggers are a **second** DDL pass after ALTER (`v1.0.2:persistence/sqlite/_schema.py:1103-1123`). Include `DEFERRED_INDEX_SQL`, not just `SCHEMA_SQL`.
- Primary keys: rebuild `gateway_routing` to `(scope,session_key)` with COALESCE scope `''`, newest updated_at wins; rebuild `session_model_usage` to include `task` even on already-v22+ with wrong PK; preserve/recreate indexes and restore FK enforcement. `v0.22.0:hermes_state_schema.py:833,864`; `v1.0.2:persistence/sqlite/_schema.py:890-1009`. NULL `messages.active` → 1 regardless of prior schema stamp, `:1106-1134`. New store receives instance UUID, UTC creation stamp, done flags; existing store may advance stamp only after required FTS work/FTS availability (`:1147-1168,1341-1348`).
- Unique-title repair: on index creation failure group duplicates, rank by title provenance, keep oldest user title, suffix later user titles, clear losing auto titles; transactional on final tag. `v0.22.0:hermes_state_schema.py:1172`, `v1.0.2:persistence/sqlite/_schema.py:1417-1460`; compare target implementation before copying, not just index SQL.
- Shape repair for `/new` reset rows accidentally tagged as delegates: remove only contradictory `_delegate_from` where keyed + `_reset_from`; restore previously excluded eligible rows to trigram index respecting rebuild frontier. No release stamp or completion key; predicate becomes empty. `v0.23.2:hermes_state_schema.py:842-879,979`; `v1.0.2:persistence/sqlite/_schema.py:1012-1061,1101`.

**Numbered data gates still relevant to a lagging store.** Baseline chain `v0.22.0:hermes_state_schema.py:1007-1111`; final `v1.0.2:persistence/sqlite/_schema.py:1211-1348`. Do not invent a separate script for every integer: many past changes are now declarative, some old gates no longer exist.

|Gate|Operation|Evidence (final `_schema.py` unless noted)|
|---|---|---|
|10/11|Old trigram fill / inline reindex for tool fields superseded by v23, not live gates.|v1.0.2:1216-1221|
|12|NULL `active` heal now unconditional.|v1.0.2:1106-1134|
|16|Tag delegate children by parent; mark narrow orphan heuristic `__orphaned__`.|v1.0.2:1222-1241|
|18|Fill missing gateway session metadata from `sessions/sessions.json`, best effort, no unlink. Distinct from routing import.|v1.0.2:1242-1247,1547-1586|
|20|Seed session_model_usage from session aggregates, ignore existing unique rows.|v1.0.2:1248-1251|
|22|Rebuild model usage to include task dimension, separate shape heal also runs.|v1.0.2:955-1009,1383-1416|
|23|Existing inline layout: advertise optimization only; new layout can coexist with same main stamp.|v1.0.2:1254-1260,1325-1340|
|25|Deduplicate legacy system prompt snapshots, retain old-column read fallback.|v1.0.2:260-284,1261-1263|
|29|Exclude cron from trigram (not word FTS).|v1.0.2:494-538,1318-1322|
|30|Exclude delegate children from trigram too; rebuild once on lagging eligible store.|v1.0.2:1318-1322|
|31|Baseline; v0.22.1 adds runtime ledger/provenance **without** changing it.|v0.22.0:hermes_state_common.py:283; v0.22.1:hermes_state_common.py:283,384,506,648|
|32|Records declarative runtime shape; no data step for this integer.|v0.22.3:hermes_state_common.py:289; v1.0.2:1341-1343|
|33|Restore missing `_delegate_from` on `source='subagent'` child, with compression-continuation and JSON validity guards.|v0.23.1:hermes_state_schema.py:1075; v1.0.2:1264-1281|
|34|Adopt eligible markerless subagent handoff rows via `_chat_adopted=true`; excludes compressed parent with continuation. Retry lock errors if about to stamp.|v0.23.6:persistence/sqlite/_schema_ddl.py:87; v1.0.2:1197-1210,1282-1307|
|35|First segment of continued subagent incorrectly bound to another owner: rebind `_delegate_from` to its actual parent. Not all descendants.|v1.0.0:persistence/sqlite/_schema_ddl.py:88-124; v1.0.2:1308-1315|

**S — progressive, FTS and surface work**

|Trigger, gate or marker|Work and source|
|---|---|
|Every eligible writable open until `state_meta.message_uid_backfill` exists|Range-chunk `message_uid=lower(hex(randomblob(16)))` where NULL; per-open time budget, save `message_uid_backfill_id`, remove cursor on completion. Originally ranged over `id`, changed to rowid for imported text-id stores. `v0.22.0:hermes_state_schema.py:1113`, `git diff v0.22.1 v0.22.3 -- hermes_state_schema.py`; `v1.0.2:persistence/sqlite/_schema.py:100-105,1351-1380`.|
|On open after schema commit until `legacy_refusal_repair`|Repair locked final refused turns (not every failed turn): deactivate model-context rows, retain user-visible refusal notice; skip nonchat/compacted/answered cases, defer busy leases. Bounded scan, cursor `legacy_refusal_repair_session_cursor`, scanned flag and pending sessions persist across opens. Fresh stores stamped done. `v0.23.1:hermes_state_legacy_refusal.py:1-55`, `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:30-42,117-200,233-293`, `_schema.py:1153-1168`.|
|FTS-capable open / write failure / later retry|Base word + trigram external-content views, FTS tables, insert/delete/update triggers, and alternate legacy inline definitions; no-tool trigram predicate shared by view/trigger/backfill. Correct overly broad update triggers, misaligned source, stale/missing triggers and orphan shadows. With corruption mark detached and remove sync triggers rather than blocking writes; full recovery can be deferred by other holders. `v0.22.0:hermes_state_schema.py:246,350,395,1217`, `v0.22.0:hermes_state_fts.py` (grep `stale`); `v1.0.2:persistence/sqlite/_schema_ddl.py:750-784,881-904,981-1010,1154`, `_schema.py:285-354,407-523,573-777,1463-1546,1692-1756`.|
|FTS layout stamp / resumable optimize|Don't mistake `schema_version` or existing vtable for current layout. `fts_storage_version=3` tracks actual configuration; `fts_rebuild_high_water` and `fts_rebuild_progress` distinguish new stream from old backlog. Demote old vtables, chunk backfill, teardown trash, optimize, checkpoint, VACUUM and settle; `fts_optimize_available` can remain on an otherwise settled install. Explicit `hermes sessions optimize-storage`, not mandatory bulk conversion on open. `v0.22.0:hermes_state_search.py:518-651`, `v0.22.3:hermes_state_schema.py:1026`, `v1.0.2:persistence/sqlite/_schema.py:1171-1196,1325-1348`, `admin/_maintenance.py:180-247,331-390,405-443,491-639` (relative to `persistence/sqlite`).|
|CJK, conditional|Before v0.23.1 optional native CJK extension/index/backfill alongside base+trigram (`git show v0.22.0:hermes_state_fts.py`; `git diff v0.22.5 v0.22.6 -- hermes_state_search.py`). From v0.23.1 retire `messages_fts_cjk` on open, before table rebuilds; detach/drop or stage old shadow storage without loading retired tokenizer. Search falls back to trigram. Not a directive to remove user library. `git diff v0.23.0 v0.23.1 -- hermes_state_fts.py hermes_state_schema.py`; `v1.0.2:persistence/sqlite/_schema.py:1084-1092,1771-1830`.|
|Display-history access, per session|Repair missing `display_order` / `display_identity` only for requested session, only when writable; preserve legacy display identity, recheck inside write transaction. No global complete flag. `v0.22.0:hermes_state_messages.py:1224`; `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1261-1279`.|
|Gateway authority after acquiring ownership; dashboard repair|Stamp NULL or whitespace-empty `sessions.profile_name` with store's derivable owner, never overwrite a populated owner (`v1.0.2:persistence/sqlite/conversation/_store/sessions.py:884-901`); later fill missing compression-chain root `created_source` from nearest stamped continuation. Source `v0.22.0:hermes_state_sessions.py:940`, `v0.22.1:gateway/session_authority.py:1034`, `v0.22.3:gateway/session_authority.py:1355`; final `v1.0.2:gateway/session_authority.py:1824-1868`, `v1.0.2:C/web_routers/sessions.py:1195-1220`.|
|ACP connect / projects UI|Backfill legacy ACP cwd; repository-root discovery writes mappings to sessions. `v0.22.0:hermes_state_sessions.py:664,959`; `v1.0.2:acp_adapter/session.py:411`, `v1.0.2:tui_gateway/methods_projects.py:335`, `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612,904`.|
|Telegram `/topic` opt-in or read of pre-v3 state|v1 initial mode/bindings; v2 session FK cascade; v3 rebuild both tables with profile-qualified PK, `'default'` for old rows, skip orphan sessions, rebuild binding session/user indexes; stamp `telegram_dm_topic_schema_version='3'`. Not an ordinary SessionDB open. `git grep -n 'topic_schema_version' v0.22.0 -- hermes_state_telegram.py`; `v1.0.2:G/_routes.py:350-402`.|
|Gateway delivery ledger use|`delivery_obligations` is **state.db**, not cron deliveries; its own lazy initializer and `adapter_profile` additive repair, not `SCHEMA_SQL`. `v0.22.0:gateway/delivery_ledger.py:179-188`; `v1.0.2:G/_delivery_ledger.py:33`.|
|Delegation tool opens ledger|Baseline `v0.22.0:tools/async_delegation.py:98` and its `_initialize_schema`; raw ledger schema catch-up later routed through canonical reconciler. `git diff v0.23.2 v0.23.3 -- tools/async_delegation.py persistence/sqlite/workers`; `v1.0.2:persistence/sqlite/_schema.py:1974-1987`.|
|Gateway + legacy Slack route on lookup|Move pre-workspace key, not copy, rewrite matching session route metadata. `v1.0.2:gateway/session_recovery.py:168,330-355,424-451`; `git grep -n 'pre-workspace-scope' v0.22.0 -- gateway`. Legacy local chat adoption binds a previously unbound row only on eligible access, `v1.0.2:gateway/session_local_migration.py:64,286`, `persistence/sqlite/authority/_local_migration.py:36`.|
|Maintenance / CLI / dashboard|Distinguish logical deletion/archive from physical VACUUM. Housekeeping per profile uses configured intervals/minimum age/reclaim thresholds/leases, not unconditional VACUUM; explicit storage optimization can also vacuum. `v0.22.0:hermes_state_maintenance.py:392,421`; `v1.0.2:gateway/run.py:4079-4111`, `v1.0.2:persistence/sqlite/admin/_maintenance.py:491,639-707`, `housekeeping/maintenance.py:352-422,468-523`. Browse can request schema repair with backup, not via a pure read-only connection (`v1.0.2:persistence/sqlite/admin/_maintenance.py:762-771`).|
|Explicit administrative repair|Archived/imported row layout inferred for salvage, FTS rebuild, parent stubs; `sessions repair-profiles` may transfer sessions/routes between home DBs, rekey Telegram and scoped routes. Not update-tail work on every install. `v0.22.0:C/session_lost_and_found.py:688`, `v1.0.2:persistence/sqlite/admin/_lost_and_found.py:698-879`, `v1.0.2:C/sessions_repair_profiles.py:206-240,278-365,466`.|

### H — hosted rooms, **also S when placement is profile**

- Registry is unversioned as a file. Each repository requests its own ready/initialize step; **first read** of an unready shared DB can create it. Placement, not the table name, decides file. `v1.0.2:G/_hosted_store.py:1-12,60-90,144`; old dispatch `v0.22.0:gateway/hosted_rooms.py:413-440`.
- Rooms step creates rooms, events, retired IDs, links, remote runs, revoked grants, peer reservations; later owed revokes. Reconcile authority id/epoch, `event_bytes`, actor JSON and event epoch, byte-count backfill only on first addition. Copy disbanded room ids to permanent tombstones. Rebuild remote-runs PK with complete authority lineage, default old home/gateway `legacy`, epoch 1; create event cursor and later kind index. `v0.22.0:gateway/hosted_rooms.py:311-388`; `v1.0.2:G/_hosted_rooms_schema.py:50-114,154-176,184-231`.
- Driver first verb: create driver tasks/leases and status index. Detect old status CHECK, rebuild/copy entire table with explicitly ordered columns and recreate index; validate shape (needs stopping/deferred). `v0.22.0:gateway/hosted_room_driver.py:201-263`, `v1.0.2:G/hosted_room_driver.py:138-155,191-222`.
- Replica first verb creates replicas + replica events. `v0.22.0:gateway/hosted_room_replicas.py:37`; `v1.0.2:G/hosted_room_replicas.py:51-59`.
- Policy creates cursor/thread/event/watermark/publication/transcript/state tables, pending/active indexes; adds user-thread index at v0.22.1 and policy-capacity at v0.22.6. Lazy per-room projection version, **not** a database stamp: 1 at v0.22.0 and v0.22.2; 4 from v0.22.1 through v0.23.0 in data order; 5 from v0.23.1. Final discards *derived* events/threads/watermarks/transcript and resets cursors to replay room log if stored version is below target. Old admissions and room log retained. `v0.22.0:gateway/hosted_room_policy_checkpoint.py:22,150,263-279`, `v0.22.1` same `:23,56`; `v0.22.6` same `:26`; `v0.23.1` same `:26`; `v1.0.2:G/hosted_room_policy.py:39-75,372-388`.
- Attachments first verb: blob + references table, optional metadata columns, room/state, expiry and event indexes; reconcile attachment links to room events. `v0.22.1:gateway/hosted_room_attachments.py:354-416`; `v1.0.2:G/hosted_room_attachments.py:64-120`.
- Work-record first verb: savepoint; preserve orphan records as invalid evidence; upgrade legacy rows lacking producer identity to authority-scoped PK, validate JSON/digest before assigning producer; restore prior triggers and install budget/immutability/delete/replace/authority guards. v0.22.1 included **more** work tables (`hosted_room_work_records_source`, `hosted_room_work_records_target`, `hosted_room_work_records_pending`; `v0.22.1:gateway/hosted_room_work_records.py:21-23`) than final creator; don't assume an existing table was dropped because current initializer doesn't declare it. `v0.22.1:gateway/hosted_room_work_storage.py:30-53,120-149,245`; `v1.0.2:G/_hosted_work.py:46-119,123-160,208`; see v1.0.1 delta below.
- Router claims first acquired by router; absent from a plain open. `v0.23.0:tui_gateway/hosted_room_router_call.py:85,117-125`; `v1.0.2:G/hosted_rooms.py:69,869-881`. Live driver leases and router claims must not be copied as historical rooms (`git diff v0.22.7 v0.23.0 -- gateway/hosted_rooms_legacy_import.py`). Legacy-import table and gateway-handoff table are separate markers; see §4.

### K and K′ — same initializer, every board independently

- No app version. `PRAGMA schema_version` is used with device/inode for the *process cache*, not as a user-visible version. Board listing, CLI/UI/dispatcher use board-scoped connect; `init_db` runs canonical CREATE then migrations. `v0.22.0:C/kanban_db_connect.py:921,1000,1124`; `v1.0.2:C/kanban_db_connect.py:620-681,737-812,828`; DDL `v1.0.2:C/kanban_db.py:779-988` (tasks, links, comments, events, runs, attachments, notify subscriptions and lookup indexes).
- Add missing base/early/renamed/later task columns in order; renames via ADD then copy legacy counter if present. Add task status/assignee, tenant, idempotency, session-id indexes; nullable event run id/index, optional subscription metadata and run worker start. On first add of delivery_mode, existing non-TUI subscriptions get `notify+wake`; do not overwrite explicit later changes. `v1.0.2:C/kanban_db_connect.py:905-1026`, `v0.22.0:C/kanban_db_connect.py:921-1000`.
- Init synthesizes running `task_runs` for pre-run-model tasks with `current_run_id IS NULL`, transfers claims/pids etc.; CAS and transaction, marker is populated current run id. Rename event kinds `ready→promoted`, `priority→reprioritized`, `spawn_auto_blocked→gave_up`. Rebuild legacy text/non-PK event/comment/run ids and subscriptions whose last_event_id isn't INTEGER, restore indexes (not all tables). `v0.22.0:C/kanban_db_connect.py:1000,1124`, `v1.0.2:C/kanban_db_connect.py:1015-1055,1094-1153,1175-1222`.
- v1.0.0: `tasks.scheduled_until` on first add derives deadline from latest scheduled event's **rowid** and parseable reason marker; unreadable reason stays event-driven. Column addition and backfill go together; don't fill all NULLs every run. Add partial `idx_events_non_heartbeat` **after** possible rebuild. Tick may later wake due tasks. `v1.0.0:C/kanban_db_schedule.py:107-153`, `v1.0.2:C/kanban_db_connect.py:915,968-973,1026-1029,1156-1174`.
- Separate corruption paths (header probe, integrity check, salvage copies, index-only REINDEX, explicit repair), not universal migrations. `v1.0.2:C/kanban_db_connect.py:268-349,418-510,572` and same symbols at baseline (`git grep -nE 'def (_attempt_index_reindex_repair|repair_db)' v0.22.0 -- hermes_cli/kanban_db_connect.py`).

### P — projects

- Per-process, per-resolved-path first `connect`: creates projects, project_folders, path index, project_meta, discovered_repos; adds absent `board_slug,primary_path,icon,color` as TEXT. No version row or FK into state.db. `v0.22.0:C/projects_db.py:25-77,114-133`; `v1.0.2:C/projects_db.py:25-77,114-133`.
- Discovery reconciles cached repositories to a policy key, can clear rows; not schema migration or evidence any project has been used. `v1.0.2:C/projects_db.py:427-489`; `git diff v0.23.6 v1.0.0 -- hermes_cli/projects_db.py` for path identity / discovery behavior. `sessions.project_id` in v1.0.0 is a **state.db** addition, not a projects.db schema bump.

### R — API response cache

- Constructor (`v0.22.0:API/api_server.py:695`) creates responses and conversations; v0.22.1 adds request identity `response_keys`, `response_admissions`, `response_output_order` (uniqueness by request/item, request/index), `model_json`, `settled_at`, `response_id` columns + settled/response-id indexes. No `user_version`. `v0.22.1:API/api_server_response_store.py:39,126-134,193`; `v1.0.2:API/api_server_response_store.py:59-97`.
- **On open**, mark pre-settlement-tracking records whose replay record survives, settle terminal admissions, enforce bound immediately (evict/commit); runtime immutable request identity outlives LRU response bodies. This also applies to an existing DB, not just new requests. First lands after v0.22.2, at v0.22.1; retained at v0.22.3. `git diff v0.22.2 v0.22.1 -- gateway/platforms/api_server{,_response_store}.py`; same final pointer `:76-97`.

### I — API run reservation ledger

- Open creates `run_idempotency`, PK `(scope,idempotency_key)` + unique run_id index; `PRAGMA table_info` and additive owner_pid, owner_started, retention_until, acknowledged_at. No app stamp. `v0.22.0:API/api_server_run_idempotency.py:88-108`, `v1.0.2:API/api_server_run_idempotency.py:35-39,90-113`.
- Feature writes include retention pruning of terminal rows, owner/status updates, release of a refused reservation, and from v0.23.1 terminal `closed` sentinel if no admitted run. Those are request-driven, not old-row migrations on every start. `git diff v0.22.2 v0.22.1 -- gateway/platforms/api_server_run_idempotency.py`; `git diff v0.23.0 v0.23.1 -- gateway/platforms/api_server_run_idempotency.py`; `v1.0.2:API/api_server_run_idempotency.py:200-218,254-261`.

### V — verification evidence

- Verification-ledger access runs CREATE for `meta`, `verification_events`, `verification_state`, session/root lookup index; `INSERT OR REPLACE` of `meta('schema_version','1')`. Do not confuse it with state.db's integer version table. Old event pruning is tied to recording evidence, not an unconditional schema backfill. `v0.22.0:agent/verification_evidence.py:27,54-86,133`, `v1.0.2:agent/verification_evidence.py:27,127-154,497,600-631,666`.

### E — executions and incidents

- Execution ledger first open creates `executions` and job/claimed, status/claimed, completed occurrence indexes; additive `handoff_pending`, `handoff_started_at`, `delivery_outcome`, `scheduled_instant`, `progress_at`. Incident surface separately creates `cron_incidents`, job and state indexes; **opening one doesn't initialize the other**. `v0.22.0:cron/executions.py:53-96`, `v0.22.0:cron/incidents.py:60-101`; `v1.0.2:cron/executions.py:56-111`, `v1.0.2:cron/incidents.py:63-107`.
- v0.22.6 opens old execution CHECK in `BEGIN IMMEDIATE`, rereads stored CREATE SQL, renames old table, rewrites CHECK to admit cancelled/missed, copies every extant column, drops old, recreates indexes. Gate = quoted `'missed'` absent in stored SQL. `v0.22.6:cron/executions.py:108`; `v1.0.2:cron/executions.py:115-140`.
- Cron recovery vs DDL: owner-liveness + handoff recovery updates claimed/running rows, tombstones/terminal receipt settlement only for eligible owners, queue outcome replaces queued, pruning on activity. v0.22.1 introduced canonical-receipt settlement after the v0.22.2 baseline; `git diff v0.22.2 v0.22.1 -- cron/executions.py cron/delivery_queue.py`; final `v1.0.2:cron/executions.py:243,355-390,418-503,579-654`. Incident failure grouping/resolve is independent (`v1.0.2:cron/incidents.py:156,200,248-277`).

### D — delivery queue

- Open **both** deliveries and delivery_tombstones. For legacy CHECK without `'suppressed'` rebuild each via SAVEPOINT, rename/create/copy/drop; keep claimed sends; `for_failure INTEGER NOT NULL DEFAULT 0` added if missing. Already present at baseline. `v0.22.0:cron/delivery_queue.py:89-136` = `v1.0.2:cron/delivery_queue.py:89-136`.
- Drain/restart fences abandoned uncertain sends as unknown, not blindly replayed; prune terminal payloads; propagate real outcome back to execution ledger after delivery. Not a version indicator. `v1.0.2:cron/delivery_queue.py:39-77,259-367`, baseline `git show v0.22.0:cron/delivery_queue.py` (`recover_abandoned`), pair changes §3.

### N — cron notepad

- `cron_notepad` created on notepad operation, no independent migration/stamp found. Job delete/clear removes notes as a feature action. `v0.22.0:cron/notepad.py:32-61`; `v1.0.2:cron/notepad.py:32-61,79-149`.

### M — telemetry aggregates

- Constructor creates private dirs/file then `_ensure_schema` inside serialized writer. `telemetry_state['schema_version']='2'`; the separate wire package constant `hermes.shared_metrics.v4` is **not** a DB version. On `1`, rename counter_aggregates to `_v1`, recreate with resource dimensions in PK, copy rows using `'unknown'` OS/architecture/install method and preserved counts, drop old. Unknown non-null schema refuses. `v0.22.0:C/observability/shared_metrics.py:35-36,52-97`; `v1.0.2:C/observability/shared_metrics.py:36-37,104-119,210-218,547-582`.
- `package_outbox` send bookkeeping columns added by name without bump (sent_at/state/attempts, next_attempt_at, last_error, sent_install_id, claim fields per `_SEND_COLUMNS`); ensure send_consent_windows and consent_marks. Counter/outbox packaging and deferred writes after contention are operational. `v1.0.2:C/observability/shared_metrics.py:138-156,452,547-582`; `git diff v0.22.5 v0.22.6 -- hermes_cli/observability/shared_metrics.py` for explicit drain before hard exit. No outbound calls needed to migrate schema.

### J — Discord recovery

- Lazy recovery-store connection creates `discord_messages`, `discord_recovery_scans`, `discord_recovery_cursors`; no located SQL version or cross-file import. Gateway backfill fetches history only if enabled, tracks attempts/scans/cursors, retention 30 days; do not generate missing Discord messages offline. `v0.22.0:plugins/platforms/discord/recovery.py:59-73`; `v1.0.2:plugins/platforms/discord/recovery.py:18-19,28-73`; `v1.0.2:plugins/platforms/discord/adapter.py:2374-2449,2542,2665`.

### X — Matrix crypto

- E2EE connection resolves profile path; removes **obsolete pre-SQLite `crypto_store.pickle`**, starts SDK DB with its own upgrade table. Don't treat deletion as a successful pickle import. If device id changes, reset local account; if pickle key changed, try old keys, repickle Olm/Megolm session rows **first**, account **last** (commit marker); retry next start if sessions fail. Not an instruction to manufacture new encryption keys or start Matrix during upgrade. `v0.22.0:plugins/platforms/matrix/adapter.py:811-816,1023-1024,1200-1217`; `v1.0.2:plugins/platforms/matrix/adapter.py:818-879,1032-1056`. SDK version/DDL caveat §6.

### Q — RetainDB queue; Y, Z — external/plugin-defined

- Q open creates `pending`, replays oldest 200 outstanding rows on plugin startup; workers remove successful sends or record last_error. Local queue is **not** external memory store contents. `v0.22.0:plugins/memory/retaindb/__init__.py:185-205,231-252,344-345`; last bundled version `git show v0.23.5:plugins/memory/retaindb/__init__.py`. No first-party owner at v1.0.2; catalog handoff, not permission to delete queued rows.
- Y: external Holographic docs state existing facts and settings used in place; catalog says no-merge history v1, first merge can raise to v2, optional scoped stores. Not a core database to reinitialize. `v0.22.0:website/docs/user-guide/features/memory-providers.md:581,601`, `v1.0.2:plugin-catalog/holographic.yaml:6`.
- Z: only guarantees filename/path/open pragmas. Schema, version, backfills and markers depend on installed plugin, no single schema for `data.db`. `v0.22.0:plugins/plugin_storage.py:36-45`, `v1.0.2:plugins/plugin_storage.py:27-47`.

### Guards and row-copy details for implementation

- **Delivery placement exception:** unlike ordinary per-profile session rows, gateway final-response obligations use the **launch home's** `state.db` (including replies delivered by multiplexed profiles); `adapter_profile` identifies the adapter. Add `adapter_profile TEXT` on first use if absent. Retention trims delivered/abandoned rows and, above the cap, oldest rows with settled outcomes first. No additional declared secondary index in the final initializer. `v0.22.0:gateway/delivery_ledger.py:171-188`, `v1.0.2:gateway/delivery_ledger.py:169-178`, `v1.0.2:G/_delivery_ledger.py:32-72`.
- **Retain the CJK progress distinction:** the old optional index had *its own* `fts_cjk_rebuild_high_water` and `fts_cjk_rebuild_progress` separate from the word/trigram pair. `v0.22.0:hermes_state_fts.py:25-26,297-310`, `v0.22.0:hermes_state_search.py:455`. The full storage optimizer is explicitly not an automatic background worker (`v0.22.0:hermes_state.py:713`; `v1.0.2:persistence/sqlite/_holder.py:470`).
- **Attachment first-add backfill:** `viewer_access INTEGER NOT NULL DEFAULT 0`; when `catalog_name TEXT` is added, select `(attachment_id,name)` and update the folded catalog name in batches of 512, then install indexes. Not equivalent to just adding an empty TEXT column. `v0.22.1:gateway/hosted_room_attachments.py:354-412`; `v1.0.2:G/hosted_room_attachments.py:96-120`.
- **Policy capacity:** singleton high-water is `MAX(existing,excluded.max_active_events)` to retain replay capacity if the configured budget shrinks. It is not replaced on each restart. `git diff v0.22.5 v0.22.6 -- gateway/hosted_room_policy_checkpoint.py`; `git grep -n 'MAX(max_active_events' v1.0.2 -- persistence/sqlite/gateway/hosted_room_policy.py`.
- **Kanban renamed values:** `spawn_failures → consecutive_failures` (`COALESCE(...,0)`), `last_spawn_error → last_failure_error`. Old columns stay, and copy runs only after successful first add. `v1.0.2:C/kanban_db_connect.py:874-886,959-967`. Dashboard resolves the same board path (`v0.22.0:plugins/kanban/dashboard/plugin_api.py:1372`).
- **Discord retention is initializer work:** each recovery-store call that initializes the connection runs expiry SQL against all three tables, including cursors, not just received messages. `v0.22.0:plugins/platforms/discord/recovery.py:55-80`; `v1.0.2:plugins/platforms/discord/recovery.py:53-78`.
- **Frozen admissions are not HTTP idempotency records:** source tables are `admissions` plus optional `executions`; requires `writers_drained is True`. Check fingerprint and epoch; raise generation via `MAX`, don't overwrite a newer generation. Destination key `state_meta['gateway.prompt_admissions_import.v1']`; identical repeat is a no-op, different marker conflicts. `v0.22.1:hermes_state_runtime.py:316,363-405`; same symbol at `v0.23.2:hermes_state_runtime.py:679`; not found under that name at v1.0.2.

## 3. Consecutive-pair matrix

`-` = no identified change to first-party schema/upgrade logic for that file in the owner diff, **not** proof that an unsettled source needs no work. `ext` = outside source authority, not a negative result. K/K′ have identical behavior and separate columns. H changes also apply to S **where profile placement is selected**. Entries about delivery recovery denote changes to existing rows on restart rather than new DDL. Source for every cell: `git diff A B -- <owners>` substituting the two tags and paths/globs in §1 (for S add `hermes_state*.py`, `persistence/sqlite`, `gateway/session*`; for H add `gateway/hosted_room*.py`, `tui_gateway/hosted_room*.py`, `persistence/sqlite/gateway`; for K/K′ `hermes_cli/kanban_db*.py`). Numbered notes below identify the significant changes and avoid interpreting a file move as a table drop.

|A → B (leading `v` omitted)|S|H|K|K′|P|R|I|V|E|D|N|M|J|X¹|Q|Y|Z|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0.22.0 → 0.22.2|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|
|0.22.2 → 0.22.1|A: runtime ledger at 31; owner backfill|A: work/attachments; HR1→4|owner receipt fences; PID-write CAS|same|-|request identity, settlement and ordering|release refused reservation|-|receipt/queued settlement|fenced outcome propagation|-|-|-|-|-|ext|ext|
|0.22.1 → 0.22.3|B: 32, revision/FTS/UID/lineage; route retirement|-|owner reclaim evidence tightened|same|-|-|-|-|interrupted-execution CAS checks claim/progress timestamps|-|-|-|-|-|queue bound to manager-specified home|ext|ext|
|0.22.3 → 0.22.4|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|
|0.22.4 → 0.22.5|-|-|-|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|
|0.22.5 → 0.22.6|C: room import; FTS backfill/maintenance|C: handoff, capacity|-|-|-|-|-|-|widen CHECK missed/cancelled|wait/settle handling|-|deferred drain|-|-|-|ext|ext|
|0.22.6 → 0.22.7|H by placement|event-kind index|-|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|
|0.22.7 → 0.23.0|H by placement|router claims, exclude claims from import|-|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|
|0.23.0 → 0.23.1|D: 33, CJK retirement, refusal repair, revision trigger|owed revokes; HR5| -|-|-|-|closed-key sentinel|-|-|-|-|-|-|-|-|ext|ext|
|0.23.1 → 0.23.2|E: resumable_subagents, clock, reset heal|-|-|-|-|-|-|-|sanitize persisted receipt/finish errors (new writes)|-|-|-|-|-|-|ext|ext|
|0.23.2 → 0.23.3|F: owners moved; FTS alignment changed|storage owners moved|W helper moved only|same|-|W/helper moved only|helper moved only|-|-|-|-|-|helper moved only|-|-|ext|ext|
|0.23.3 → 0.23.4|owner stamp scope validation|-|-|-|-|-|-|-|-|-|-|aggregate amount handling|-|-|-|ext|ext|
|0.23.4 → 0.23.5|repair/read path, no new DDL|-|-|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|
|0.23.5 → 0.23.6|G: 34, list revision, live index|-|-|-|-|-|-|-|busy timeout|-|-|-|-|-|externalized|ext|ext|
|0.23.6 → 1.0.0|H: 35, project id + indexes|-|scheduled deadline + index|same|discovery identity, no DDL|-|-|-|-|drain claim scope|-|-|-|-|ext|ext|ext|
|1.0.0 → 1.0.1|H by placement|work scopes/guards v3|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|ext|
|1.0.1 → 1.0.2|-|-|-|-|-|-|-|-|-|-|-|-|-|-|ext|ext|ext|

¹ X column describes in-repo Hermes E2EE migration logic only, **not** proof that all upstream mautrix revisions produce identical SQLite schemas. Y/Z external for all rows, even if a catalog entry changed.

- **A:** `sessions.runtime_revision/runtime_generation`, `owner_execution_id` on async_delegations; runtime_epoch, session_admissions with pending index, worker_executions with session/status index, worker_receipts and `sessions_runtime_ledger_delete_guard`. `v0.22.1:hermes_state_common.py:384,506,648` and `git diff v0.22.2 v0.22.1 -- hermes_state_common.py`. Hosted work table/guard families, attachment tables/indexes, user-thread index; `v0.22.1:gateway/hosted_room_work_storage.py:30-149`, `gateway/hosted_room_attachments.py:354-416`, `gateway/hosted_room_policy_checkpoint.py:23,56`.
- **B:** Add `sessions.transcript_revision`, update trigger for in-place message changes, `idx_session_admissions_cron_request` and `idx_sessions_local_created_started`. Heal stale base FTS view and finish interrupted trigram fill before clearing shared markers; stamp only verified settled layouts; rowid not id for UID backfill. Gateway compression-created-source repair. `git diff v0.22.1 v0.22.3 -- hermes_state_common.py hermes_state_schema.py gateway/session_authority.py` isolates B from A. For runtime-only changes compare `git diff v0.22.1 v0.22.3 -- cron/executions.py hermes_cli/kanban_owner_recovery.py hermes_cli/kanban_db_dispatch.py gateway/session_persistence.py plugins/memory/retaindb/__init__.py`. Hosted attachment diff is directory permissions, not DB schema. Browser snapshots separately gain same-source reuse on lock and a shorter optional-auth-file backup deadline (`git diff v0.22.1 v0.22.3 -- hermes_cli/browser_connect.py`).
- **C:** `v0.22.6:cron/executions.py:108`, `git diff v0.22.5 v0.22.6 -- hermes_state_search.py hermes_state_fts.py gateway/hosted_room_policy_checkpoint.py gateway/hosted_rooms_gateway_import.py`. FTS chunked rebuild/optimize progress, not bump of either FTS or state stamp. v0.22.7 index = `idx_hosted_room_events_kind(room_id,kind,seq)`, `git diff v0.22.6 v0.22.7 -- gateway/hosted_rooms.py`.
- **D:** Adds in-place display revision trigger `messages_display_revision_update` and v33 retag, retires CJK FTS and adds refusal repair independent of v33 gate (`v0.23.1:hermes_state_common.py:295,803-804`, `hermes_state_schema.py:1075`, `hermes_state_legacy_refusal.py:1-55`). Group Chat `hosted_room_owed_revokes`, thread replay HR5; `git diff v0.23.0 v0.23.1 -- gateway/hosted_rooms.py gateway/hosted_room_policy_checkpoint.py`.
- **E:** `sessions.prompt_cache_clock` and new resumable_subagents with state/pin/stop/owner pid+start/record JSON/creation/update/expiry, no state version bump; reset-row delegate heal. `git diff v0.23.1 v0.23.2 -- hermes_state_common.py hermes_state_schema.py`; `v1.0.2:persistence/sqlite/_schema_ddl.py:482`.
- **F:** Core DDL declaration lines at v0.23.2 in `hermes_state_common.py`/`hermes_state_fts.py` versus v0.23.3 `persistence/sqlite/_schema_ddl.py` retained tables/column declarations. `git log --oneline v0.23.2..v0.23.3 -- persistence/sqlite/_schema.py` includes atomic realignment of pre-v3-reopened FTS (`03160634477`, `2c0bde027b0`); compare tagged schema functions, not whole-file addition. Dashboard probe owns its connection. `v1.0.2:persistence/sqlite/_schema.py:407-487`. Old `hermes_state_common.py` even contains a **comment** with CREATE TABLE for downgrade guard, not a live initializer (`v0.23.3:hermes_state_common.py:1-15`).
- **G:** Session-list revision (insert/update/delete triggers, counter in `state_meta`) and partial `idx_sessions_model_config_key_live`. Lock errors while stamping must not permanently skip best-effort data gates. `git diff v0.23.5 v0.23.6 -- persistence/sqlite/_schema{,_ddl}.py`; final `v1.0.2:persistence/sqlite/_schema.py:1120-1123,1197-1210,1282-1307`.
- **H:** `sessions.project_id`, `idx_sessions_project_id`, expression indexes `idx_state_meta_local_lineage`, `idx_state_meta_local_policy_target`, `idx_state_meta_local_target`; domain-specific version 35 retag. Kanban migration separate, armed only at column addition. `git diff v0.23.6 v1.0.0 -- persistence/sqlite/_schema_ddl.py hermes_cli/kanban_db_connect.py hermes_cli/kanban_db_schedule.py`; final `_schema_ddl.py:546`, `_schema.py:1308-1315`. At v1.0.1 new work initializer only handles source table, not replica/pending; legacy source dispositions derived from actual room authority, originals without room become invalid evidence; drops `trg_work_authority_transition_v2`, installs v3. `git diff v1.0.0 v1.0.1 -- persistence/sqlite/gateway/_hosted_work.py`; `v1.0.1:G/_hosted_work.py:58-119,159-160`. Do not DROP former tables on this evidence alone.

## 4. Cross-store moves and legacy files

|First applicable pair|From → to, trigger, completion and source disposition|
|---|---|
|Already v0.22.0|`sessions/sessions.json` → session metadata only for state version <18 (fill NULLs); separately gateway load merges missing routing keys, persist on save, DB wins. File is a derived mirror, not renamed/deleted as a required completion marker. Final skips retired routes and can rewrite mirror. `v0.22.0:hermes_state_schema.py:1308`, `gateway/session_persistence.py:267-287,480`; `v1.0.2:persistence/sqlite/_schema.py:1547`, `gateway/session_persistence.py:437-495,775-790,821-866,1074-1098`.|
|Already v0.22.0|**Sibling** `state.db` → `shared-state.db`: first hosted-rooms initialization copies compatible pre-isolation room tables, not all session data or every profile. Savepoint + `hosted_room_legacy_imports` row keyed `source='state.db'`; records successful zero-copy if no source file. On incompatible/locked source retry next process; old store is not deleted. `v0.22.0:gateway/hosted_rooms_legacy_import.py:115`; `v1.0.2:G/_hosted_rooms_legacy_import.py:24-47,110-147`.|
|0.22.2 → 0.22.1|Frozen SQLite admission source → state.db runtime ledger helper. Reads source URI mode=ro, fingerprints, records marker and copies accepted rows; original is rollback evidence. `v0.22.1:hermes_state_runtime.py:334,363-403`; grep for callers before scheduling: symbol existence alone is not a startup trigger.|
|0.22.2 → 0.22.1|`state.db` terminal admissions and retired tombstones → settlement fields in `response_store.db`. Constructor and before eviction/deletion: if a terminal response body expired already, consult **same home** state read-only; only proven-terminal admissions receive settlement/derived response id. Missing/unreadable source leaves pending identity alone. Process S before R. `v0.22.1:API/api_server_response_store.py:126-174`; `v1.0.2:API/api_server_response_store.py:92-97,157-165` and following function.|
|0.22.2 → 0.22.1|`cron/deliveries.db` terminal disposition feeds back into `cron/executions.db` queued outcome (and jobs metadata); don't resubmit external sends. `git diff v0.22.2 v0.22.1 -- cron/delivery_queue.py cron/executions.py cron/delivery_outcome.py`; final `v1.0.2:cron/executions.py:466-493`, `v1.0.2:cron/delivery_queue.py:284-367`.|
|0.22.1 → 0.22.3|Profile session retirement → launch-home routing-store fences and removal of retired entries from the `sessions.json` mirror. On load skip fenced legacy entries and rewrite/strip stale mirror; not a new wholesale JSON import. RetainDB selects the manager-specified queue home for new opens; no queue-file copy in this change. `git diff v0.22.1 v0.22.3 -- gateway/session_persistence.py plugins/memory/retaindb/__init__.py`.|
|0.22.5 → 0.22.6|**Opposite** direction: standalone `shared-state.db` beside authority `state.db` → live gateway room authority in `state.db`. Fence eligible source rooms, copy/claim under epoch, record source `hosted_room_gateway_handoffs`. Do not delete source DB or copy every profile into one file. Another import **after ready** in thread closes startup race. Later imports exclude router claims and driver leases. `git show v0.22.6:gateway/hosted_rooms_gateway_import.py`; `v1.0.2:gateway/hosted_rooms_gateway_import.py:44-57,89-149`, `v1.0.2:G/_hosted_rooms_legacy_import.py:28`.|
|Already v0.22.0, optional repair|Profile → profile session rehoming/route repair, not automatic bulk import: `git grep -n 'def .*move\|def .*rekey' v0.22.0 -- hermes_cli/sessions_repair_profiles.py`; final `v1.0.2:C/sessions_repair_profiles.py:278-365,466`.|
|Already v0.22.0, optional Matrix|Legacy pickle **discarded**, not imported; DB-internal legacy crypto-key repair distinct. `v0.22.0:plugins/platforms/matrix/adapter.py:1200-1217`, `v1.0.2:plugins/platforms/matrix/adapter.py:831-859,1032-1040`.|
|0.23.2 → 0.23.3|Persistence rewrite moved ownership in code, **not files**. Existing state.db and existing hosted DB stay in place. Compare `git show v0.23.2:gateway/hosted_rooms.py` with `git show v0.23.3:persistence/sqlite/gateway/_hosted_store.py`; constants in stamp table above.|
|0.23.5 → 0.23.6|RetainDB provider → external catalog, not a verified on-disk move. Preserve queue. `git diff --name-status v0.23.5 v0.23.6 -- '*retaindb*'`.|

## 5. Read-only detection (lower bounds, never evidence from absence)

Use `store_reader` (immutable if no live WAL, otherwise probe copy). All are **lazy**: no file, unvisited board/room, read-only session, failed open or missing SQLite extension proves nothing. Queries of `sqlite_schema` or `pragma_table_info` must check the right file/table, not the checkout. Examples refer to stock official tags in this chain, not arbitrary developer builds. Source for each marker: corresponding row/letter §3 and specific DDL cited in §2. `state_meta` values, schema cookies, file timestamps and provider presence are not generic release stamps.

|Pair target|Positive predicate, or why none|
|---|---|
|0.22.2|No SQLite marker distinguishes it from v0.22.0: store owners are identical (ANOMALY CHECK).|
|0.22.1|S has `worker_receipts` or `session_admissions`; R has `response_keys`; hosted work/attachment objects or per-room HR≥4. Lower bound **v0.22.1 in data order**, not v0.22.3; main stamp is still 31. A.|
|0.22.3|`SELECT version FROM schema_version` ≥32 in S, or S index `idx_session_admissions_cron_request`. B.|
|0.22.4 / 0.22.5|No distinct SQLite release floor identified. See matrix.|
|0.22.6|E `sqlite_schema.sql` for `executions` contains quoted `'missed'` in status CHECK, or H has `hosted_room_gateway_handoffs` or policy capacity table. C.|
|0.22.7|Hosted room placement has index `idx_hosted_room_events_kind`. `git diff v0.22.6 v0.22.7 -- gateway/hosted_rooms.py`.|
|0.23.0|Hosted store has `hosted_room_router_claims`, only after router verb. `v0.23.0:tui_gateway/hosted_room_router_call.py:85`.|
|0.23.1|S version ≥33 or `legacy_refusal_repair` in state_meta; per-room policy version ≥5 or `hosted_room_owed_revokes`. **Absence** of retired CJK index isn't evidence. D.|
|0.23.2|S has `resumable_subagents` or `sessions.prompt_cache_clock`; schema 33 by itself only proves .1. E.|
|0.23.3|No unique DB marker established for rewrite; same main DDL/versions as .2. Cache file or path of Python module is not a SQL marker. F.|
|0.23.4 / 0.23.5|No distinct SQLite release floor established; valid owner stamps or successful repair/search also occur earlier. See §3.|
|0.23.6|S version ≥34 or index `idx_sessions_model_config_key_live`; Q disappearance **does not** prove this release. G.|
|1.0.0|S version ≥35, `sessions.project_id` or `idx_sessions_project_id`; K/K′ `tasks.scheduled_until` or `idx_events_non_heartbeat`. H.|
|1.0.1|Hosted placement `sqlite_schema` has trigger `trg_work_authority_transition_v3`. Lazy work initializer, not plain state.db open. `v1.0.1:G/_hosted_work.py:159-160`.|
|1.0.2|No distinct SQLite release floor established; don't substitute main schema 35 for this patch. `git diff --stat v1.0.1 v1.0.2 -- persistence cron 'gateway/*room*' 'hermes_state*'`.|

## ANOMALY CHECK

**Schema and upgrade logic: yes; identical live-write behavior: no.** No release-branch-only commit adds a SQLite schema, migration, backfill, or direct SQL writer missing from v0.22.1. However v0.22.1 changes existing write predicates: for example, `_set_worker_pid` at `v0.22.2:C/kanban_db_dispatch.py:1477` updates by task id; at `v0.22.1:C/kanban_db_dispatch.py:1502` it requires the running task, matching run, no existing worker PID and matching supplied claim lock. A stale call that wrote in .2 can therefore be a no-op in .1. That is not loss of a .2-only format or a reason to run a reverse migration.

Reproduce the owner comparison using the following shell array (quoted globs are Git pathspecs). `git diff --stat A B -- "${owners[@]}"` and `git diff -U0 A B -- "${owners[@]}"` compare endpoints, not just commits reachable from B.

```bash
owners=('hermes_state*.py' 'gateway/hosted_room*.py' 'gateway/session*.py' 'gateway/platforms/api_server*.py' gateway/delivery_ledger.py 'hermes_cli/kanban*.py' hermes_cli/projects_db.py 'hermes_cli/observability/shared_metrics*.py' 'cron/*.py' agent/verification_evidence.py plugins/platforms/discord/recovery.py plugins/platforms/matrix/adapter.py 'plugins/memory/retaindb/*' plugins/plugin_storage.py hermes_cli/browser_connect.py hermes_cli/sqlite_util.py)
```

|A → B (v0.22 patches)|Owner `--stat` result|Meaning|
|---|---|---|
|.0 → .2|Empty|Identical listed store owners. No new SQLite upgrade step; existing lazy work still applies. The tags differ elsewhere, including profile model config and pre-commit compression timing (`git diff v0.22.0 v0.22.2 -- hermes_cli/profiles.py agent/conversation_compression.py`).|
|.2 → .1|162 files, +25,419/−1,673|Runtime ledger, hosted work, API identities and conditional recovery land here (§3 A); not an undo step. Stat includes runtime code, not just DDL.|
|.1 → .3|166 files, +14,019/−1,854|Increment beyond the existing ledger, not its introduction (§3 B).|

Release-side patch audit: `git cherry v0.22.1 $(git rev-parse v0.22.2^1) v0.22.0`; for **each** `+` SHA inspect `git show -U1 SHA`. A `+` is a patch-identity result, not evidence of a unique database feature.

|`+` commit|What changed; SQLite consequence|
|---|---|
|`f80fc2a3a24f`|Contributor email map only; no runtime store.|
|`7934442e5678`|Host rendezvous rejects a recycled PID; process-liveness evidence, no SQLite writer.|
|`c7fa3cbfaa67`|Removes argv as host-rendezvous liveness evidence; no SQLite writer.|
|`5b416e423ba8`|Uses boot time for legacy host-record comparison; no SQLite writer.|
|`4d984677b655`|Lets host lock decide an ambiguous pre-boot host record; not a DB lock or migration.|
|`91e63f843d76`|Read-only host-record probe stops creating the lock file; non-SQLite filesystem change.|
|`518ce272b922`|Local-model progress, sleep and compression deadlines. Can change **whether a live turn reaches the existing commit**, not its database format, SQL or a startup rewrite. The prompt-reading deadline extension at `v0.22.2:agent/conversation_compression_deadline.py:60-79` is absent at .1 (`git diff v0.22.2 v0.22.1 -- agent/conversation_compression_deadline.py`).|
|`79b3b7243535`|Incomparable boot epoch is unprovable for host rendezvous; no SQLite writer.|

## 6. UNKNOWN / verification limits

- UNKNOWN: SDK-owned Matrix schema numbers, DDL and journal modes. The `mautrix` distribution pin itself is **0.21.1 at every tag** (`git grep -n -A1 '^name = "mautrix"$' TAG -- uv.lock`); that pin isn't the SQLite schema number. The Matrix path resolver uses a populated legacy directory in place, not a filesystem move (`v0.22.0:hermes_constants.py:416-428`, `v1.0.2:hermes_constants.py:711-723`). The application delegates to `PgCryptoStore.upgrade_table`; in-tree inspection alone does not establish what every external build writes. Holographic, external RetainDB and arbitrary `plugin_db()` consumers have the same external-source limitation.
- UNKNOWN: general destination/cleanup for user-configured database path overrides, third-party SDK caches, names supplied at runtime, plugin-created databases with arbitrary extensions. External data paths cannot be inferred from default names. `hermes_state.db` is a legacy exclusion-list token, not a verified shipped store in this interval.
- UNKNOWN: production reachability of frozen-snapshot admission importer (found as a definition at v0.22.1, not established as invoked on normal startup); don't fabricate a file or import.
- UNKNOWN: all non-SQL side effects of repair/optimize on damaged/custom schemas, and outcome on machines without working FTS/trigram, WAL or crypto dependency. Physical repair, random UUID generation, wall-clock stamps, provider key changes and live external delivery cannot be inferred from tagged SQL alone.
- UNKNOWN: exhaustive release attribution of non-DDL row rewrites conditional on live gateway/client inputs, retention configuration, optional background threads, restored backups and operator repair actions. Matrix covers first-party schema/init diff and identified repair/backfill changes, **not** all ordinary feature writes. No universal positive markers established for patch-only/move-only rows listed in §5.
- Static evidence only: no Hermes invocation, real homes, fixture upgrades, network or SQLite DB opens. Discovery: `git grep -ilE 'create (virtual )?table' TAG -- '*.py' ':!tests' ':!*/tests/*'`; `git grep -InE '\.(db|sqlite|sqlite3)[^a-zA-Z0-9_]' TAG -- '*.py' '*.ts' '*.mjs' ':!tests' ':!*/tests/*'`; run for all 18 tags. Cross-check final table families against working-tree `hermes-schema.sql` sections at 10,1118,1511,1744,1789,1814,1837,1877,1930,1958,1971 **only as a checklist**, not proof of first appearance. In particular its generated hosted tables do not cover every first-use verb (router claims) and its store list does not include Matrix or Discord.
