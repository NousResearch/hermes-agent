# Catalogue: kanban

## 1. Data in this area

|Datum (home relative)|Scope|First in chain → last|How to find it|
|---|---|---|---|
|`kanban.db`|root|0.20.0 → 1.0.2|Default board, shared by profiles. Not `kanban/boards/default/kanban.db`. `v2026.8.3:hermes_cli/kanban_db.py:418–449,564–589`.|
|`kanban/boards/<slug>/kanban.db`|root|0.20.0 → 1.0.2|One independent, unversioned store per named board; enumeration below.|
|`kanban/current`, `kanban/boards/<slug>/board.json` (including `default/board.json`)|root|0.20.0 → 1.0.2|Selected slug, display/selection metadata, not conversion receipts. `v2026.8.3:hermes_cli/kanban_db.py:450–459,541–562,684–720`.|
|`kanban/boards/_archived/<slug>-<epoch>[-<suffix>]/`|root|0.20.0 → 1.0.2|Moved, inert board tree; **not** an active store, even with its own DB and metadata. No recursive glob. `v2026.8.3:hermes_cli/kanban_db.py:852–898`; `v1.0.2:hermes_cli/kanban_db_boards.py:146–193`.|
|`kanban/{workspaces,attachments,logs}/`, corresponding leaves beneath `kanban/boards/<slug>/`|root|0.20.0 → 1.0.2|Workspace prefix evidence, user attachments/worker output; do not rewrite paths or files. `v2026.8.3:hermes_cli/kanban_db.py:589–671`; `v1.0.2:hermes_cli/kanban_db.py:570–596`.|
|`projects.db`|each-home|0.20.0 → 1.0.2|Each profile's own project registry/cache. `v2026.8.3:hermes_cli/projects_db.py:43–50`; `v1.0.2:hermes_cli/projects_db.py:23–28`.|
|`state.db`|each-home|0.20.0 → 1.0.2|Read-only input to TUI reclaim; the Projects refresh and historical worker retag are owned by state-backfills, with no offline writes (`sessions-project-root`, `sessions-kanban-worker-source`). `v2026.8.3:hermes_state.py:3606–3625,8433–8466`; `v0.23.1:tui_gateway/session_notifications.py:462–505`.|

**Enumeration and open eligibility.** Use the target's resolver, not the latest list for the entire chain. For discovery, insert `default` first even without metadata; visit only direct directories sorted by lowercase name; strip/lower, validate `^[a-z0-9][a-z0-9\-_]{0,63}$`, skip invalid/empty/already seen, resolve the **normalized slug**, not a `db_path` supplied by JSON. Named metadata over synthesized defaults; directory overrides JSON slug; `db_path` derived. Malformed JSON, non-object or missing metadata supplies defaults, not a file to write. `list_boards(include_archived=False)` excludes truthy `archived` for named entries, not the unconditional default. `include_archived=True` can show tombstones; it does not enumerate archive contents. Probe with `store_exists` before staging. Create startup-selected missing destinations, including eligible metadata-only boards, under the gates below and FRESH.md §3. Do not resurrect deleted slugs or infer an interactive open. See `v2026.8.3:hermes_cli/kanban_db.py:399–416,684–720,808–849`; `v1.0.2:hermes_cli/kanban_db_boards.py:19–30,38–66,122–143`.

**Startup admission (class (a), `board-open` only).** Select the proved gateway launch scope, not every served profile or every existing DB. Read effective `kanban.dispatch_in_gateway` (default true) with the shared reader and respect the target's recognized machine-service env opt-out; unknown config or launch scope never authorizes a board open. Resolve persisted/bootstrap `HERMES_KANBAN_HOME` and `HERMES_KANBAN_DB` via the shared `.env` layer and the tagged `Machine` process environment; `Machine.expand_user` handles `~`. The first variable changes the shared registry/lock root and default DB root; it does not change the ESTOP home. The second pins the concrete file (pin-first in machine flows); deduplicate by resolved physical destination. No YAML DB pin. An unresolved relative cwd, unresolvable path or out-of-installation location is not authority to write; evaluate K10 only on a positively selected external DB pin, from the same reached selection. Never inspect the external store. See `v2026.8.3:hermes_cli/kanban_db.py:418–449`, `v2026.8.13:gateway/kanban_watchers.py:1204–1255`, `v1.0.2:hermes_cli/kanban_db.py:402–410,542–567`, `gateway/kanban_watchers.py:209–255`.

|Target span|ESTOP effect on startup selection|
|---|---|
|0.20.0|No ESTOP gate: the dispatcher reaches its normal tick (`v2026.8.3:gateway/kanban_watchers.py:1272–1286,1444`).|
|0.20.1–0.20.6|Check `ESTOP` in the dispatcher's active process/launch home. Empty sentinel counts; stat errors fail safe. Skip auto-decompose and the board dispatch tick, not earlier singleton acquisition or zombie reaping. `v2026.8.13:agent/estop.py:37,45–71`, `gateway/kanban_watchers.py:60–73,1204–1255,1665–1694`; `v2026.8.27:agent/estop.py:59–71`, `gateway/kanban_watchers.py:1790`.|
|0.21.0–1.0.2|Same tick gate, but also check the canonical installation root when distinct (root pause also covers independent named processes). From 0.21.3 the split helper retains the gate; final tick also skips its cap refresh and ready probe. This does not turn off notifier-only, explicit Dashboard or other request opens. `v2026.8.31:agent/estop.py:57–107`, `gateway/kanban_watchers.py:1790`; `v2026.9.14:gateway/kanban_watchers.py:292`, `gateway/kanban_watchers_common.py:100`; `v1.0.2:agent/estop.py:25–62`, `gateway/kanban_watchers_common.py:109–119`, `gateway/kanban_watchers.py:209–255,285–314`.|

**Independent notifier.** ESTOP itself does not veto its tick. A notifier open requires connected platform evidence and its own subscription-count/failed-probe gate, not simply a flag set or board present; from 0.21.3 its separate enable gate defaults true. No fresh board is created merely because the notifier is enabled. `v2026.8.13:gateway/kanban_watchers.py:342–374`; `v2026.9.14:gateway/kanban_watchers.py:60–80`; `v1.0.2:gateway/kanban_watchers_notifier.py:271–298,344–352`.

**Default metadata read precedes all opens.** Read the derived default `board.json` even if absent and always list default first. Missing file, caught I/O or JSON syntax error yield defaults, but a decoding failure escapes the reader. The watcher's default-only fallback reads the same file and fails again: stop this enumeration before any board open. A named-member decode failure instead allows the default-only fallback when default metadata is readable. Do not silently drop default metadata or convert undecodable bytes to an empty object. `v2026.8.13:hermes_cli/kanban_db.py:832–865,970–972`; `v1.0.2:hermes_cli/kanban_db_boards.py:38–66,125,138`, `gateway/kanban_watchers_common.py:37–46`.

|From (until superseded)|What changes for a real open; what the offline pass must do|
|---|---|
|0.20.0|Named directory qualifies with **DB OR metadata**. Env DB pin beats even explicit slug; otherwise active override/env/current/default for unspecified slug. Ordinary opens can mkdir/create missing store. Process cache trusts resolved path. Dashboard validates slug/existence and forces `init_db` then `connect` per request; board counts test DB existence first. `v2026.8.3:hermes_cli/kanban_db.py:459–509,551–589,2151–2253,2306–2323`; `v2026.8.3:plugins/kanban/dashboard/plugin_api.py:97–135,2300–2315`.|
|0.20.2|Cached `connect` tests `tasks` existence (on error/missing, drops cache and reinitializes); a restored DB with `tasks` can still miss later objects on that fast path. Fresh owner open remains full. `v2026.8.16:hermes_cli/kanban_db.py:2307–2325,2373–2407,2452–2458`.|
|0.21.1|Delegated-child reads use `mode=ro` before mkdir; missing schema rejected, no healing by the child. `v2026.9.7:hermes_cli/kanban_db_connect.py:674–692,724–732`; same discovery despite helper extraction (`v2026.9.7:hermes_cli/kanban_db.py:469–470,610–631`). Use owner open, not simulated child.|
|0.21.4|Read-only fence now tests **path** (`kanban_path_is_fenced`), not all delegated contexts. Lossy TEXT decoder for reads does not rewrite blobs/text en masse. `v2026.9.21:hermes_cli/kanban_db_connect.py:641–687`.|
|0.21.6|Named discovery and `board_exists` now require **board.json**, not DB-only stub. Metadata reader now `utf-8-sig`; archive leaves tombstone after moving tree; explicit creation clears it first. Missing DB + explicit named slug: reject archived or absent metadata; implicit path: reject readable adjacent dict with truthy `archived`, otherwise usual creation. Existing DB passes low-level guard even if archived or metadata missing: distinguish explicit direct open, discovered active board, and archived listing with counts. Dashboard explicit unknown/archived → 404; counts can inspect an existing file on `include_archived=True`. Never resurrect a tombstone. Explicit user intent can outrank env pin; fenced machine/worker enumeration retains pin. `v0.21.6:hermes_cli/kanban_db_boards.py:19–30,38–66,102–193`; `v0.21.6:hermes_cli/kanban_db.py:530–593`; `v0.21.6:hermes_cli/kanban_db_connect.py:668–735,807–813`; `v0.21.6:plugins/kanban/dashboard/plugin_api.py:66–91,1369–1382`. A DB-only dir should settle in earlier eligible targets, not be manufactured into a named board in later ones. Keep undiscoverable DBs intact; distinguish a known explicit pin from an inferred board.|
|1.0.0|Cache additionally compares device/inode/SQLite schema cookie **and** `tasks`; stale identity reruns normal init. Dashboard no longer forces `init_db` on every request: normal `connect` catches up on first eligible open. No independent dashboard schema/receipt. `v1.0.0:hermes_cli/kanban_db_connect.py:634–652,764–807`; `v1.0.0:plugins/kanban/dashboard/plugin_api.py:89–105,1372–1382`; `git tag --contains ce2d516bf65`.|

**Family level rule:** enumerate independently for each target, resolve aliases to one physical staged DB, evaluate the schema markers in §3 *on each candidate* (including for detection, not only after discovering work). Key evidence by `(root, concrete POSIX relative main-file path)`; skip only that store when its level is later in **data** order. Cache hits, JSON, current selection, one board's schema and the highest home-wide level prove nothing about a sibling. For TUI restrict to nonarchived listed boards; for offline reconciliation include only the startup-selected destinations. Dashboard or direct user operations can open other boards, but are not an offline startup witness. Neither scans `_archived/`. Use `ctx.homes` only where specified. No use of the tool process's `HERMES_KANBAN_*`. `v1.0.2:hermes_cli/kanban_db.py:401–423,494–502,541–575`; `v1.0.2:tui_gateway/session_notifications.py:475–483,573–598`; `engine/api.py:131–133,169–193`.

**A poll is not a full owner open.** Already at the floor the gateway and TUI enumerate nonarchived boards, deduplicate resolved paths and do a cheap read-only subscription count before opening writable; the TUI requires `platform='tui'` (case-insensitive comparison) and its own exact chat ID. Missing table/file counts as zero, a probe error falls back to a real open. Gateway ownership filters (including eligibility of unowned subscriptions) are not a schema predicate. At 0.23.1 the TUI also checks its stray delegate IDs before the normal own-ID probe. Do not copy poller caches or restrict an owner's schema pass to boards with subscribers. `v2026.8.3:gateway/kanban_watchers.py:237–285`; `v2026.8.3:tui_gateway/server.py:8900–8942`; `v0.23.1:tui_gateway/session_notifications.py:482–525`; `v1.0.2:gateway/kanban_watchers_notifier.py:280–311`.

## 2. Floor

- Board: no numeric stamp. Canonical seven tables `tasks`, `task_links`, `task_comments`, `task_events`, `task_runs`, `task_attachments`, `kanban_notify_subs`. Full columns/defaults/keys/indexes in `v2026.8.3:hermes_cli/kanban_db.py:1184–1377,2326–2527`. `tasks` includes `project_id`, `consecutive_failures`, `last_failure_error`, `current_run_id`, `block_kind`, `block_recurrences`; no completion contract, ping cursor, delivery mode, alt ID, fingerprint or scheduled deadline required. `task_events/task_comments/task_runs.id INTEGER PRIMARY KEY AUTOINCREMENT`; `kanban_notify_subs.last_event_id INTEGER NOT NULL DEFAULT 0`; subscription PK `(task_id,platform,chat_id,thread_id)`. Old counter/error *instead of* replacements, TEXT PK IDs or TEXT cursor identify known pre-floor layouts; extra old fields **alongside** replacements are normal. A row still needing a backfill, a missing nonunique index or database absence alone does not date a file. Forced input: report below-floor path; don't invent a ladder below it or treat arbitrary externally reduced tables as release evidence. `v2026.8.3:hermes_cli/kanban_db.py:2347–2397,2530–2596,2612–2728`; `0.20.0__0.20.1.stores.md:L183`.
- Files: `kanban/current` is a slug, not JSON. `board.json` defaults `slug,name,description,icon,color,default_workdir,project_id,created_at,archived`; missing fields inherit defaults **in memory**, no marker for writer release. Derived `db_path` is removed on save; missing metadata on an old DB-only board is supported. Workspaces, attachments, logs and archive contents have no area-specific age predicate. `v2026.8.3:hermes_cli/kanban_db.py:450–459,589–671,684–779,808–898`; `0.20.0__0.20.1.files.md:L174`.
- Projects: `projects(id,slug,name,description,icon,color,board_slug,primary_path,created_at,archived)`, `project_folders(project_id,path,label,is_primary,added_at)` composite PK, cascade to project, `idx_project_folders_path(path)`, `project_meta(key,value)`, `discovered_repos(root,label,last_seen)`. Recognizable older/reduced table may lack any of the four optional TEXT columns; an exact older *release* is not inferable from a missing optional field or cache entry. `v2026.8.3:hermes_cli/projects_db.py:57–96,170–174,203–211`; `0.20.0__0.20.1.stores.md:L184`.
- Session datum: floor `schema_version.version=25`, not PRAGMA; below 25 is older. Independent `source,cwd,git_repo_root`, `state_meta` and optional workspace receipts; a NULL root, absent receipt or valid old child subscription is not below-floor evidence. `v2026.8.3:hermes_state_common.py:155,186–250,300–305`; `v2026.8.3:hermes_state.py:3606–3625,8433–8466`. State ladders belong elsewhere.

## 3. Routines

**Conventions for every entry.** K = one eligible concrete board / root, trigger = owner open (also dashboard, §1); P = `projects.db` / each-home; S = `state.db` / each-home. Variant rows give first/last **supported** release (floor variant = 0.20.0 even for pre-floor introduction). Unless an entry says otherwise: last carried **1.0.2**; stopped-means-stale **none** (init locks are not receipts; no OS PID checks); never-guess **no external inputs**; non-determinism **none**; markers are schema facts only at their **first** appearance, not retroactively higher when unchanged. Verification for all entries: compare `git show <tag>:<owner>` for all 33 `RELEASES` in data order; AST-extract `SCHEMA_SQL`, `_REBUILD_SPECS`, optional lists, `list_boards`, `_migrate_add_optional_columns`, `add_notify_sub`, `retarget_notify_subs`; compare SQL literals without comments/format, inspect changed functions/callers using `git diff A B -- <owner>`. Actual shared-spec references per routine include the applicable opens in the crosswalk after §5, not merely the introduction spec. Strip logs, process caches, plugin calls, lock acquisition and recovery from copied units. Verify each fixture twice; second application must not change anything.

### kanban-declared-schema

Left for Hermes (K10): Never open or change a board whose startup-selected persisted pin resolves outside the installation, even when the target would open it. Leave the pin intact and evaluate `kanban-external-board` under PASSES.md §4 without opening the board or exposing the path.

**K01 order.** Run the target health guard before schema writes. Skip missing or empty files; never classify busy as damage. Preserve the family and sidecars in the target backup before an index-only repair. Proceed only on a clean recheck. This guard already exists at `v2026.8.3:hermes_cli/kanban_db.py:1915–1998`. Do not invoke explicit salvage.

Damaged input (K01): the release handles a damaged board by backing up then trying REINDEX for recognized index-only errors, rechecking and raising if not clean; busy is not corruption. See `v1.0.2:hermes_cli/kanban_db_connect.py:429–437,461–483,523–554`; the tool applies the target rule: Perform tagged recovery on the staged board; apply K11/K12; never recreate a damaged board or run unsolicited salvage. A tagged SQLite/open error discards only this board’s staged changes and reports its scoped outcome; keep independent siblings eligible. Engine failures remain fatal. An unresolved board does not prove a sibling has unique authority.

Declared deviation (K11): If a later per-index REINDEX, the bare fallback, or the final integrity recheck fails after any REINDEX write, do not publish partial repair. Keep the original board family untouched and retain the tagged diagnostic backup (K12); resume independent boards. The release runs the REINDEX statements without one surrounding rollback and closes the repair connection even on failure (`v1.0.2:hermes_cli/kanban_db_connect.py:461–483,523–554`).

Declared deviation (K12): Produce the diagnostic backup from a private copy of the exact stage the release would copy: recover/checkpoint its SQLite family as the tagged read/write probe and close do, then hash that main image and copy it and the same surviving WAL/SHM sidecars under the tagged names/retention. If the probe cannot recover or checkpoint, use the actual private image it leaves, not a fictional recovered image. Never open the original for writing; preserve copy2 metadata where the engine supports it. The release probes the original and hashes/copies afterwards (`v1.0.2:hermes_cli/kanban_db_connect.py:377–405,429–437,494–507,523–554`).

**Inputs (K01).** Installation data: board file, WAL, schema. Release constants: rebuild list. Machine facts: none beyond the shared writer. `v1.0.2:hermes_cli/kanban_db_connect.py:121` · `v1.0.2:hermes_cli/kanban_db_connect.py:510` · `v1.0.2:hermes_cli/kanban_db_connect.py:1094`. `v1.0.2:hermes_cli/kanban_db_connect.py:461` · `v1.0.2:hermes_cli/kanban_db_connect.py:572` · `v1.0.2:hermes_cli/kanban_db_connect.py:654-686` · `v1.0.2:hermes_cli/kanban_db_connect.py:737` · `v1.0.2:hermes_cli/kanban_db_connect.py:1175`. If the target cannot resolve the affected input, preserve it and report the scoped K01 error, not a §4 notice.

Fresh branch (FRESH.md §3, Other store opens): Initialize the startup-selected default and eligible named boards. Apply the dispatcher, ESTOP, metadata, pin and archive/deletion guards in §1. The notifier has its own existing-subscription/probe gate, not an unconditional fresh open. Complete post-CREATE declarations and preserve actual first-add flags. Do not seed metadata or tasks.

- K / owner open; introduced **before 0.20.0**. Needed: startup-selected absent file or eligible recognized existing file missing an unconditional target table/index or an addable column of an existing table, **excluding** additions delegated below. Inspect `sqlite_schema` and `pragma_table_info`, not all-column SQL string equality. No renaming extra columns, changing PKs/CHECKs by fiat or replacing equivalent indexes. Completion = actual required objects. No application schema_version, trigger or CHECK ladder.

|First|Last|Declaration/change and marker|Source|
|---|---|---|---|
|0.20.0|0.20.0|Seven §2 tables; `idx_tasks_assignee_status,idx_tasks_status,idx_links_child,idx_links_parent,idx_comments_task,idx_events_task,idx_runs_task,idx_runs_status,idx_attachments_task,idx_notify_task`; deferred `idx_tasks_tenant,idx_tasks_idempotency,idx_tasks_session_id,idx_events_run`. All column definitions and key order at right.|`v2026.8.3:hermes_cli/kanban_db.py:1184–1377,2326–2527`|
|0.20.1|0.21.0|Subscription CREATE changes field order/adds `delivery_mode TEXT NOT NULL DEFAULT 'notify'`, `user_id_alt TEXT`; existing rows add alt NULL, first-add mode belongs to separate routine. Either new column proves ≥0.20.1.|`v2026.8.13:hermes_cli/kanban_db.py:1332–1527,2674–2728`|
|0.21.1|0.21.3|Add `tasks.completion_contract TEXT` **by ALTER even on fresh DB**; after goal_max_turns in additive list, not in fresh CREATE. Add subscription `last_ping_event_id INTEGER NOT NULL DEFAULT 0` by fresh CREATE or as first subscription ALTER. Either column proves ≥0.21.1.|`v2026.9.7:hermes_cli/kanban_db.py:851–1047`; `v2026.9.7:hermes_cli/kanban_db_connect.py:794–828,841–915`|
|0.21.4|0.23.6|Add nullable `worker_started_at INTEGER` to **both** tasks/runs; no PID lookup or row backfill. Also accept reduced tasks layouts missing ten base columns; `idx_tasks_assignee_status` deferred until assignee exists. Fingerprint column proves ≥0.21.4; recovered base columns do not.|`v2026.9.21:hermes_cli/kanban_db.py:868–1075`; `v2026.9.21:hermes_cli/kanban_db_connect.py:777–790,816–858,871–947`|
|1.0.0|1.0.2|Fresh `tasks.scheduled_until INTEGER`; existing tasks first-add/copy and post-rebuild partial index are separate steps. Either object proves ≥1.0.0.|`v1.0.0:hermes_cli/kanban_db.py:778–989`; `v1.0.0:hermes_cli/kanban_db_connect.py:890–916,947–1029`|

1. Execute that release's CREATE script on missing objects only. Base/early optional columns in newest `v1.0.2:hermes_cli/kanban_db_connect.py:851–873`: body, assignee, priority DEFAULT 0, created_by, started_at, completed_at, workspace_kind NOT NULL DEFAULT 'scratch', workspace_path, claim_lock, claim_expires; then tenant, result, branch_name, project_id, idempotency_key. Re-snapshot tasks. Earlier targets cannot heal those ten base omissions and an index referencing a missing mandatory column can fail; do not stamp it complete.
2. In declared order, run counter ADD/copy, `worker_pid INTEGER`, error ADD/copy. Then later task fields in `:890–916`: max_runtime_seconds, last_heartbeat_at, current_run_id, workflow_template_id, current_step_key, skills, max_retries, model_override, provider_override, reasoning_effort, goal_mode (NOT NULL DEFAULT 0), goal_max_turns, completion_contract, session_id, block_kind, block_recurrences (NOT NULL DEFAULT 0), worker_started_at, scheduled_until (first-add handler). Never clear an authored contract or infer one from task text. 0.21.3 replaces bare model_override ALTER with duplicate-column-safe helper; no settled-data variant (`git diff v2026.9.11 v2026.9.14 -- hermes_cli/kanban_db_connect.py`).
3. Create deferred task indexes after fields; add nullable `task_events.run_id INTEGER` (no attempt attribution), then `idx_events_run(run_id,id)`. For extant subscriptions add fields from `:918–928` in order: ping cursor **0 even if last_event_id positive**, notifier_profile, first-add delivery mode, chat_type, user_id_alt, delivery_metadata. Add run fingerprint if required, never ALTER affinity of existing values. Run synthesis, event rename, ID repair, then partial index. Exact SQL `v1.0.2:hermes_cli/kanban_db_connect.py:947–1029`. Only duplicate-column-name is an idempotent concurrent-ADD condition (`v2026.9.14:hermes_cli/sqlite_util.py:82–95`).
4. **Do not consume first-add evidence.** For a present table, reserve `{consecutive_failures,last_failure_error,delivery_mode,scheduled_until}` for their owning ADD+copy routines. Execute the declared phases in the order above inside the single staged migration; never run unrestricted CREATE+all ALTERs followed by a row-based guess. Fresh CREATE has no predecessor rows and correctly suppresses the copies. Post-rebuild index also has its own owner. No duplicate steps for completion contract/ping cursor: both are pure declarations.
- Fixtures: floor DDL §2 with run_id missing → add NULL + index, preserve task and event; 0.20.1 separate existing user_id, alt absent → alt NULL; 0.21.1 contract absent vs authored, cursor 19 → NULL vs unchanged contract, ping 0; 0.21.4 reduced tasks without assignee/claim_lock/priority/workspace_kind, PID 271 → NULL/NULL/0/`scratch`, fingerprints NULL, deferred index exists; 1.0.0 see scheduled/index steps. Absorbs `0.20.0__0.20.1.stores.md:L57`, `0.21.0__0.21.1.otherstores.md:L39,L46`, `0.21.3__0.21.4.stores.md:L76`, `0.23.6__1.0.0.stores.md:L59,L68` (split as below).

### kanban-copy-failure-count

- K / owner open; introduced before 0.20.0. Needed = existing tasks lacking `consecutive_failures`; completion = column, **not** equality to old value.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|ADD first then conditionally copy all legacy counters.|`v2026.8.3:hermes_cli/kanban_db.py:2347–2378`|

1. After early task columns add `consecutive_failures INTEGER NOT NULL DEFAULT 0`. Only if ADD succeeded and `spawn_failures` was present, `UPDATE tasks SET consecutive_failures=COALESCE(spawn_failures,0)`. Keep source column.
2. Before worker_pid/error ADD. Fixture NULL/3 → 0/3; if both columns already present, 3/7 stays 3/7. No release marker beyond floor. Absorbs `0.20.3__0.20.4.md:L135`, `1.0.1__1.0.2.md:L213`.

### kanban-copy-failure-error

- K / owner open; introduced before 0.20.0. Needed = existing tasks lacking `last_failure_error`; completion = column.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|Independent of failure-count ADD; legacy error is nullable.|`v2026.8.3:hermes_cli/kanban_db.py:2375–2393`|

1. After worker_pid, add `last_failure_error TEXT`; on successful first ADD only, if `last_spawn_error` exists, `UPDATE tasks SET last_failure_error=last_spawn_error`. Keep source, including NULL, no string normalization. Before later task columns. Fixture `NULL,'x'` → `NULL,'x'`; existing new NULL with old `'x'` stays NULL. No positive post-floor marker. Absorbs `0.20.3__0.20.4.md:L135`, `1.0.1__1.0.2.md:L213`.

### kanban-scheduled-deadlines

**Inputs (K06).** Installation data: board schema, task, latest scheduled event and scoped timezone settings. Release constants: marker grammar. Machine facts: system-local zone when configuration does not supply one. Ignore the environment bridge under multiplexing. `v1.0.2:hermes_cli/kanban_db_connect.py:1156` · `v1.0.2:hermes_cli/kanban_db_schedule.py:107` · `v1.0.2:hermes_cli/kanban_db_schedule.py:129` · `v1.0.2:hermes_cli/kanban_db_connect.py:1165`. `v1.0.0:hermes_cli/kanban_db_schedule.py:15-126` · `v1.0.2:hermes_cli/kanban_db_connect.py:1156-1172` · `v1.0.2:hermes_time.py:87-155`.

1. Use scoped persisted `HERMES_TIMEZONE` when allowed, then effective `timezone`, then the actual local zone at conversion. Do not infer the zone at park time. Marker grammar is copied, not natural-language parsing. Test date-only UTC 1970-01-02 → 86400, offset equivalent → same, malformed tail → NULL, existing column → no rearm.
2. Within scheduled_until_add savepoint after actual ADD and with task_events present select `SELECT t.id,e.payload FROM tasks t JOIN task_events e ON e.rowid=(SELECT MAX(rowid) FROM task_events WHERE task_id=t.id AND kind='scheduled') WHERE t.status='scheduled' AND t.scheduled_until IS NULL`. Parse JSON or {}, string reason only. Copy the marker regexes, punctuation, separator and unread-tail checks exactly. Replace decimal comma with dot and trailing Z/z with +00:00. datetime.fromisoformat, attach configured zone only for naive values else local timestamp fallback, int(timestamp()). On invalid input leave NULL. `UPDATE tasks SET scheduled_until=? WHERE id=?` for matches. Roll back ADD with backfill on error. Existing column closes gate even for NULL. `v1.0.0:hermes_cli/kanban_db_schedule.py:15-126`, `v1.0.2:hermes_cli/kanban_db_connect.py:1156-1172`.

Invalid markers remain NULL as in the release, without a notice. A failed write rolls back the ADD.

- K / owner open; introduced 1.0.0. Needed = existing `tasks` lacks `scheduled_until`, **not** NULL deadline on an existing column. Completion and ≥1.0.0 marker = column present.

|First|Last|Behaviour|Source|
|---|---|---|---|
|1.0.0|1.0.2|Atomic first-add from the most recently inserted scheduled event.|`v1.0.0:hermes_cli/kanban_db_connect.py:967–975,1156–1172`; `v1.0.0:hermes_cli/kanban_db_schedule.py:22–84,107–130`|

1. `SAVEPOINT scheduled_until_add`; add nullable INTEGER. Only on successful ADD and events table present: select `t.status='scheduled' AND t.scheduled_until IS NULL`, join the event whose **rowid** is `MAX(rowid)` for this task and `kind='scheduled'`. Before TEXT-ID rebuild. Never use MAX(id), event timestamp, latest event of any kind or an older parsable event.
2. Decode `json.loads(payload or '{}') or {}`, skip invalid JSON/non-object and nonstring reason. Copy parser at source: first case-sensitive `SCHEDULED_UNTIL`, optional whitespace around `=`/`:`, allowed leading quoting, ISO date or date+time, comma or dot fraction (≤6), optional offset or Z/z. Reject unread numeric tails/truncated times; allow trailing prose. `datetime.fromisoformat`, explicit Z normalized to +00:00; naive uses configured timezone or server local, date-only midnight. Only non-None epoch updates (0 is valid). Release savepoint; on failure roll back and release, rethrow. No wake/status transition.
3. Use the actual configured or server-local zone at first ADD, not the zone at park time. Fixture: scheduled events `e-9` and later-inserted `e-10` with `SCHEDULED_UNTIL=1970-01-01T00:00:00Z - wait` → 0; malformed `9:20`, ready status, no event or existing column NULL → unchanged NULL. Absorbs `0.23.6__1.0.0.stores.md:L59`, `1.0.1__1.0.2.md:L214`.

### kanban-notify-delivery-mode

- K / owner open; introduced 0.20.1. Needed = extant subscription table without `delivery_mode`; completion = column. After notifier_profile, before chat_type/alt/metadata and drift rebuild.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.1|1.0.2|Grandfather old non-TUI subscriptions only on first addition.|`v2026.8.13:hermes_cli/kanban_db.py:2674–2728`|

1. ADD `delivery_mode TEXT NOT NULL DEFAULT 'notify'`; in same staged operation `UPDATE kanban_notify_subs SET delivery_mode='notify+wake' WHERE platform != 'tui'`. Case-sensitive SQL literal, not a gateway allowlist. Freshly created table has no grandfathered subs. Never overwrite an existing `notify`, even if author chose it after upgrading. No event replay. Fixture `tui,slack,cli,TUI` → `notify,notify+wake,notify+wake,notify+wake`. Marker ≥0.20.1. Absorbs `0.20.0__0.20.1.stores.md:L39,L94,L162`.

### kanban-synthesize-running-run

- K / owner open; introduced before 0.20.0. Needed = `task_runs` exists after declaration and `EXISTS(SELECT 1 FROM tasks WHERE status='running' AND current_run_id IS NULL)`. No inference from expiry or PID. Completion = actual pointer to newly inserted run; no separate release marker.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|Synthesize one current attempt for each old running task.|`v2026.8.3:hermes_cli/kanban_db.py:2530–2581`; `v1.0.2:hermes_cli/kanban_db_connect.py:1032–1080`|

1. After run-column reconciliation, transaction: select id,assignee,claim_lock,claim_expires,worker_pid,max_runtime_seconds,last_heartbeat_at,started_at for exact predicate. Insert task_id=id, profile=assignee, status=`running`, copy claim/PID/limits/heartbeat verbatim, started_at=`row.started_at or int(time.time())`. Do not copy fingerprint or infer ownership. CAS set `tasks.current_run_id=lastrowid WHERE id=? AND current_run_id IS NULL`. If changed count !=1 set new run status/outcome `reclaimed`, ended_at current integer epoch.
2. Before event rename/ID repair. Stopped-means-stale: this SQL **copies** lease information; it does not consult liveness. Reclaim belongs to dispatcher. Fixture: running task with missing pointer, expired claim, pid 12, started_at 0 → single linked running attempt, same pid/claim, clock bounded; other statuses and already-linked tasks unchanged. Autoincrement compare link to actual inserted ID. Absorbs `0.20.0__0.20.1.stores.md:L96`, `1.0.1__1.0.2.md:L219`.

### kanban-event-kind-rename

- K / owner open; introduced before 0.20.0. Needed = any `task_events.kind IN ('ready','priority','spawn_auto_blocked')`; completion = none, not a release marker.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|Three exact historical event names.|`v2026.8.3:hermes_cli/kanban_db.py:2581–2596`|

1. Following run synthesis, before rebuild, update **kind only** `ready→promoted`, `priority→reprioritized`, `spawn_auto_blocked→gave_up`. Do not rename task status or payload text. Fixture: those three rows plus `Ready` and `heartbeat` → only first three change. Absorbs `0.20.0__0.20.1.stores.md:L97`, `1.0.1__1.0.2.md:L220`.

### kanban-rebuild-drifted-ids

- K / owner open; introduced before 0.20.0. Needed: among four existing tables with relevant column present, event/comment/run `upper(type)!='INTEGER' OR NOT pk` for `id`, or subscription `upper(last_event_id.type)!='INTEGER'`. No AUTOINCREMENT SQL-text, cursor-nullability, PK-order or existing NULL-data check in this predicate. Completion = predicate false; target DDL/indexes restored. No separate positive marker; later subscription/run fields give lower bounds as in declaration.

|First|Last|Canonical rebuild delta|Source|
|---|---|---|---|
|0.20.0|0.20.0|Integer event/comment/run IDs, integer cursor; 4 CREATEs and per-table indexes.|`v2026.8.3:hermes_cli/kanban_db.py:2612–2728`|
|0.20.1|0.21.0|Subscription rebuild retains alt ID and delivery mode with new ordering.|`v2026.8.13:hermes_cli/kanban_db.py:2816–2859,2895–2928`|
|0.21.1|0.21.3|Subscription rebuild also keeps new ping cursor.|`v2026.9.7:hermes_cli/kanban_db_connect.py:980–1024,1042–1087`|
|0.21.4|1.0.2|Run rebuild adds worker_started_at after worker_pid. Partial non-heartbeat index not part of rebuild list.|`v2026.9.21:hermes_cli/kanban_db_connect.py:1012–1056,1074–1119`|

1. Gather drifted subset in map insertion order: task_events, task_comments, task_runs, kanban_notify_subs. One `BEGIN IMMEDIATE` for entire subset. For each, snapshot old column names in original order, `ALTER TABLE T RENAME TO T_legacy`; CREATE target from `_REBUILD_SPECS`, **not** a schema generated by guessing types. `INSERT ... SELECT` common columns in old order excluding id or last_event_id. First three omit id so SQLite assigns fresh integers; no remapping of `current_run_id`, event `run_id` or notification cursors. Subscription explicitly appends `COALESCE(CAST(last_event_id AS INTEGER),0)`; it does **not** zero all cursors despite the docstring. Copy other shared data unchanged, omit missing columns (defaults), no conflict-ignore. Drop legacy table then recreate the exact indexes in the variant. Commit, roll back on error. Source `v1.0.2:hermes_cli/kanban_db_connect.py:1094–1153,1175–1219`.
2. Before partial index. Fixture per variant: drifted IDs `e-9,e-10` → two generated integer PKs with payloads retained, `idx_events_task,idx_events_run` restored; comment and run indexes restored. TEXT cursor `'17'`, `'abc'`, NULL → 17,0,0; 0.20.1 alt/mode survive, 0.21.1 ping 21 survives, 0.21.4 fingerprint (including text `'unverified'`) survives. Correct INTEGER PKs remain untouched. On a reached stock rebuild, the declared projection and DDL drop every undeclared column, constraint, index or trigger attached to that table, including an alternate definition under a stock name. No separate diagnostic, hold or notice; retain the ordinary engine preimage. Other tables are unaffected. Absorbs `0.20.0__0.20.1.stores.md:L57,L98`, `0.21.0__0.21.1.otherstores.md:L85`, `1.0.1__1.0.2.md:L221`.

### kanban-non-heartbeat-index

- K / owner open; introduced 1.0.0. Needed = events exists and `idx_events_non_heartbeat` absent. Completion/marker ≥1.0.0 = index with target definition; inconsistent same-named external index is not proof.

|First|Last|Behaviour|Source|
|---|---|---|---|
|1.0.0|1.0.2|Partial index after any event-table rebuild.|`v1.0.0:hermes_cli/kanban_db_connect.py:1026–1029`|

1. `CREATE INDEX IF NOT EXISTS idx_events_non_heartbeat ON task_events(task_id, id) WHERE kind != 'heartbeat'`. Do not rewrite events. Fixture: drifted events with heartbeat + promoted → both survive rebuild, only promoted eligible for partial index; separately remove only the index on otherwise canonical board → index appears. Absorbs `0.23.6__1.0.0.stores.md:L68`, `1.0.1__1.0.2.md:L222`.

### projects-declared-schema

Fresh branch (FRESH.md §3, Other store opens): Include the first TUI lookup of a nonblank cwd. Create the complete empty registry without project or discovery rows.

- P / open of projects store; introduced before 0.20.0. Needed = eligible initial cwd or project open has no store, or a recognized existing DB lacks declared table/path index or one of four optional projects columns. Completion = all objects/columns; no post-floor marker.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|Four §2 tables and path index, then the four optional nullable TEXT columns.|`v2026.8.3:hermes_cli/projects_db.py:57–96,159–175,203–211`|

1. Apply `CREATE ... IF NOT EXISTS` from tag, `PRAGMA table_info(projects)`, add missing `board_slug,primary_path,icon,color` in that order. Keep slug UNIQUE, composite folder PK `(project_id,path)` and cascade; no heuristic population of folder/cache/metadata. New shared opener at 0.21.3 does not change schema (`v2026.9.14:hermes_cli/projects_db.py:114–133`). Fixture each absent column → NULL, others retained; missing project_folders → empty with path index; do not create an unused profile store. Absorbs `0.20.0__0.20.1.stores.md:L103`, `1.0.1__1.0.2.md:L224`.

- Absorbs: `0.22.1__0.22.3.stores.md:L118`; `0.22.2__0.22.1.stores.md:L109`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L124`.

### kanban-notify-identity-fill

Left for Hermes (K07): If the originating registration is not available, keep blank identity fields and the original composite key. The next ordinary matching subscription registration fills the missing fields; do not infer identity or require manual re-registration. TUI reclaim collisions prefer the destination rather than merging identities.

- K / progressive on a matching subscriber registration, not a table-wide update. Introduced before 0.20.0. Needed = a matching PK, a field eligible in variant still SQL NULL or `''`, and a truthy incoming value whose identity is provably that subscriber's. Missing fields with no proven live input are left for the next ordinary matching registration, not inferred or reported as a notice. Completion = field no longer blank for resolvable row, no time stamp/era marker. After subscription schema and drift repair.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.20.0|Fill-only `chat_type,notifier_profile`.|`v2026.8.3:hermes_cli/kanban_db.py:9615–9697`|
|0.20.1|0.21.3|`user_id_alt,notifier_profile` fill-only. Explicit chat_type is now last-write-wins: do not convert every persisted chat_type to `dm`.|`v2026.8.13:hermes_cli/kanban_db.py:11044–11076`|
|0.21.4|1.0.2|Also fill missing `user_id` on duplicate subscribe.|`v2026.9.21:hermes_cli/kanban_db_notify.py:119–141`; `v1.0.2:hermes_cli/kanban_db_notify.py:130–145`|

1. Match task_id, platform, chat_id, thread_id (missing incoming thread normalizes to `''`); only update the named blank column on that PK, preserving unrelated routing and cursors. Don't perform registration, creation-time MAX(id), metadata merge, explicit mode changes or normal chat_type updates. Never use user_id as alt ID, current profile as owner, or a guessed sender. Where originating input is missing, leave the row unchanged without a notice; the next matching registration owns the fill. Test matched supplied identity vs unknown/conflicting sender, empty vs filled, different thread; filled identity always unchanged. No clock for this update. Absorbs `1.0.1__1.0.2.md:L223`.

### kanban-tui-subscription-reclaim

Left for Hermes (K08): Class (b), no offline write. The release rekeys only inside the actual nonfinalized live TUI session's poll, using its `session_key` (session ID, not SQL routing key) and its own store's tagged delegate lineage. No offline board discovery, parent/owner election, deduced credentials, rekey, conflict deletion or cursor claim. Retain all subscription keys and histories until that poll.

|First|Last|Release behaviour only|Source|
|---|---|---|---|
|0.23.1|0.23.5|Poll derives the live session's stray marked delegate IDs and their compression continuations, deduplicates listed boards, probes for these IDs, rekeys to this session before the normal exact-ID claim. Existing destination wins; no merge.|`v0.23.1:tui_gateway/session_notifications.py:462–525`|
|0.23.6|1.0.2|Same live poll and rekey. Narrowed compression walk excludes unmarked worker-created child of ordinary chat when the tagged worker-parent/child predicates apply; genuine worker-to-worker continuations still qualify. Old stores missing `created_source` use the tagged fallback.|`v0.23.6:persistence/sqlite/conversation/_store/compression.py:28–61,706–717`, `_store/sql_common.py:143–146`; `v1.0.2:tui_gateway/session_notifications.py:485–548,566–595`|

Long jump: A 1.0.2 live poll still reclaims qualifying marked delegate and reachable continuation keys. Where the old attachment relied solely on the now-excluded ordinary-chat → unmarked worker-created compression edge, it stays on its original key; the exact-ID poll or ordinary retention can still act on it. Do not infer this loss just from a `subagent` label or on the old-column fallback.

**Pending notice proposal (not registered):** The pass author will propose a read-only warning for positive stored evidence of that narrowed lineage; no notice is emitted for it this round.

## 4. Order within the area

1. **Owner open / dashboard catch-up** per K: `kanban-declared-schema` (CREATE/base/early); `kanban-copy-failure-count`, plain worker_pid declaration, `kanban-copy-failure-error`; later task declarations including contract, `kanban-scheduled-deadlines`; deferred task/event indexes; ping/notifier columns then `kanban-notify-delivery-mode`; remaining subscription and run columns. Then `kanban-synthesize-running-run`, `kanban-event-kind-rename`, `kanban-rebuild-drifted-ids`, `kanban-non-heartbeat-index`. The first line is one declared-schema variant with explicitly reserved first-add slots, **not** multiple independent full initializations. See §7 for realizing the order. Before 0.21.4 assignee index is in base DDL; before 1.0.0 no deadline or post-rebuild index; §1 lists surface trigger changes.
2. **Registry open** per P: `projects-declared-schema`. **External, state-backfills only:** projects view per S: `sessions-project-root` on writable refresh. **Worker spawn** per S: `sessions-kanban-worker-source` only through 0.22.2. These independent opens have no shared transaction in Hermes; this is a valid linearization, not a causal dependency.
3. **Board subscription surfaces**: `kanban-notify-identity-fill` on actual matching identity; TUI `kanban-tui-subscription-reclaim` inside the owning live poll before its normal cursor claim. Neither runs offline or belongs in a state-schema ladder.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|kanban-tui-subscription-reclaim|state-backfills/schema, all homes' sessions|Board initialization plus applicable state-rung-33/34/35 and sessions-compression-source; resolve all possible owners before touching any board. `v0.23.1:tui_gateway/session_notifications.py:452–505`; `v0.23.6:persistence/sqlite/conversation/_store/compression.py:28–61`.|

## 5. Membership table

|Routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|kanban-declared-schema|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.1|0.21.1|0.21.1|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|1.0.0|1.0.0|1.0.0|
|kanban-copy-failure-count|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|kanban-copy-failure-error|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|kanban-scheduled-deadlines||||||||||||||||||||||||||||||1.0.0|1.0.0|1.0.0|
|kanban-notify-delivery-mode|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|
|kanban-synthesize-running-run|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|kanban-event-kind-rename|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|kanban-rebuild-drifted-ids|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.1|0.21.1|0.21.1|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|kanban-non-heartbeat-index||||||||||||||||||||||||||||||1.0.0|1.0.0|1.0.0|
|projects-declared-schema|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|kanban-notify-identity-fill|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|kanban-tui-subscription-reclaim||||||||||||||||||||||||0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|0.23.6|0.23.6|0.23.6|

Shared **absorbs** crosswalk (spec filename and anchor lines; each K/open range covers the individual CREATE, copies, run, event and rebuild it actually lists; P denotes projects; a broad pass is not another routine). Sections 3 and 4 above resolve conflicts with the code, especially the unreachable worker retag after 0.22.2 and dashboard board vs conversation-store reconciliation.

|Spec file:lines|Entry family|
|---|---|
|`0.20.0__0.20.1.stores.md:L39,L57,L59,L91–98,L103,L117–118`|K, P, roots, retag|
|`0.20.1__0.20.2.stores.md:L61,L97–104,L110,L129`|K/open eligibility, P, retag|
|`0.20.2__0.20.3.md:L127–134`; `0.20.3__0.20.4.md:L134–141`; `0.20.4__0.20.5.md:L98–105`|K and P|
|`0.20.5__0.20.6.stores.md:L99–106`; `0.20.6__0.21.0.stores.md:L145–156`|K and P|
|`0.21.0__0.21.1.otherstores.md:L39,L46,L84–85,L98–106,L110`; `0.21.0__0.21.1.state.md:L104`|K, P, state surface|
|`0.21.1__0.21.2.md:L163–167`; `0.21.2__0.21.3.md:L65,L69,L144–148`; `0.21.3__0.21.4.stores.md:L76,L125–134`; `0.21.4__0.21.5.md:L147–151`|K, P, roots|
|`0.21.5__0.21.6.stores.md:L74–75,L79,L123–133,L160`; `0.21.6__0.21.7.md:L108–112`; `0.21.7__0.22.0.md:L125–129`; `0.22.0__0.22.2.md:L114–122`|K, P, retag|
|`0.22.2__0.22.1.stores.md:L94–107`; `0.22.1__0.22.3.stores.md:L110–116`; `0.22.3__0.22.4.md:L159–165`; `0.22.4__0.22.5.md:L133–138`; `0.22.5__0.22.6.stores.md:L88–94`|K, ID repair vs recovery|
|`0.23.0__0.23.1.stores.md:L101–109`; `0.23.2__0.23.3.stores.md:L17`; `0.23.4__0.23.5.md:L134–139`; `0.23.5__0.23.6.stores.md:L139–145`|TUI, K and P; unchanged SQL is still carried|
|`0.23.6__1.0.0.stores.md:L59,L68,L84,L142–154,L158`; `1.0.0__1.0.1.stores.md:L112–121`; `1.0.1__1.0.2.md:L211–224`|K, deadlines/index, P, identity|

## 6. Left to Hermes

|Operation / verdict|Still present? Oldest input after upgrade? Impact if not run?|
|---|---|
|Board crash/corruption recovery, header/quick/full integrity checks, backup salvage, WAL maintenance / K01|Yes; `v1.0.2:hermes_cli/kanban_db_connect.py:121–162,268–295,510–617,653–688`. These protect actual files regardless of release. No healthy converted store needs recovery to satisfy §3. Apply the tagged automatic index-only repair under K01. Do not migrate salvage siblings or drive administrative restore.|
|In-flight dispatch/reclaim, PID evidence and terminal-worker cleanup / **leave**|Yes; `v1.0.2:hermes_cli/kanban_db_dispatch.py:469–521,625–683,1139–1174,1472–1506`; `v2026.9.21:hermes_cli/kanban_db_dispatch.py:364–405`. Legacy NULL fingerprint remains representable; terminal sweep deliberately skips it, doesn't synthesize an identity. `'unverified'` and boot-witness string are allowed in INTEGER-affinity column; only new spawns record new-format evidence. Expired claims, grace, holder host/PID and active execution/admission outcomes govern ordinary reconciliation, not an instruction to clear every stored PID. No format step depends on running a reaper or signalling a worker.|
|Run pointer synthesis often grouped with recovery / **pull in** `kanban-synthesize-running-run`|Yes; old representation genuinely lacks attempt record; heartbeat/end-run would have no current run. See `v1.0.2:hermes_cli/kanban_db_connect.py:1032–1080`. Copy historical claims, don't revive task.|
|Worker session retag remains with live default-spawn preparation through 0.22.2|No reachable caller after 0.22.2; no offline write, no new receipt. Worker-shaped CLI rows remain readable; evaluate S01 and preserve the dependent refusal boundary. See state-backfills §3.|
|TUI stray rekey / **leave** `kanban-tui-subscription-reclaim`|1.0.2 still rekeys eligible marked lineages in the exact live session poll. The 0.23.6 worker-child exclusion leaves subscriptions relying on that discarded continuation at the original key; exact-ID poll or retention can still act. No offline owner inference.|
|Notification delivery, claiming/advancing cursors, routing metadata refresh, retention, archive unsubscribe / **leave**|Yes; converted rows and integer cursors are precisely the inputs. No event needs delivery for schema/rekey to finish; replay would change which caller sees it. `v1.0.2:tui_gateway/session_notifications.py:522–569`; `v1.0.2:hermes_cli/kanban_db_notify.py:98–145,296–321`.|
|Workspace/attachment/log maintenance, create/rename/delete/archive/import/export boards / **leave**|User actions or retention; existing data remains usable, no required metadata materialization. `v1.0.2:hermes_cli/kanban_db_boards.py:69–193`; `v1.0.2:hermes_cli/kanban_db.py:3966–3981`; `v1.0.2:hermes_cli/kanban_transfer.py:103`; `v1.0.2:plugins/kanban/dashboard/plugin_api.py:1444–1538`.|
|Wake due scheduled parks / **leave**|Yes; `v1.0.2:hermes_cli/kanban_db_schedule.py:132–158`. No deadline = valid manual park; due deadline uses actual tick, re-gates against parents, changes status/run and appends event. Requires deadline conversion first, not vice versa.|
|Project discovery scan, junk filtering, policy/invalidation, usage aggregation and active project/board selection / **leave**|Yes; `v1.0.2:tui_gateway/methods_projects.py:276–298,318–348`; `v1.0.2:hermes_cli/projects_db.py:71–89`. Empty cache/older rows accepted. No scan is required for conversion; cached path labels don't establish arbitrary cwd→Git root.|
|Workspace or subscriber identity|Use `state-backfills-worker-prefix` for unresolved recognizable worker candidates, including historical named boards. Leave other unresolved subscriber fields for the originating subscriber. K06 uses the conversion-time zone at first ADD and does not create an outstanding historical-zone warning. See §3.|

## 7. Capabilities and engine gaps

- SQLite: transactional DDL, savepoints, `BEGIN IMMEDIATE`, schema/table/index introspection, AUTOINCREMENT, `UPDATE OR IGNORE`, partial indexes, `CAST`, escaped LIKE, JSON-safe extract in lineage (no FTS5, trigram, writable_schema or loadable extension). Use staged copy with SQLite sidecars; compare logical rows including generated ID relations, not pages. Exercise malformed TEXT with Hermes's read decoder where applicable; don't serialize all SQLite text through Python. `v1.0.2:hermes_cli/kanban_db_connect.py:653–688,947–1219`; `v0.23.1:hermes_state_sessions.py:38–40,195–224`.
- `Step.datum` / `Marker.datum` each hold **one static string**; `Marker.present` returns only bool (`engine/api.py:169–193`). A wildcard would wrongly skip one board because a sibling is newer. Coordinator must expand family to concrete units and markers before detection, or supply an equivalent per-path marker/result interface. `Evidence.level(home,datum)` already supports concrete lookups; map alias paths to same identity. `HomeView` lacks a physical identity/resolve and original absolute path accessor; need engine-mediated alias and historical-path evidence for shared DBs/retag, not raw host paths. `engine/api.py:28–76,116–148`.
- Interleaved declaration and first-ADD effects: engine must not eagerly consume the first-add guards. An exact ordinal-sensitive implementation needs ordered schema phases or a composite staged board executor with separately identified predicates/copy slots; do not add a Hermes receipt to bridge the stages. Read-only planning also needs projected prior-step effects (e.g. v33 delegate retags before cross-home rekey). `engine/api.py:137–193`; `v1.0.2:hermes_cli/kanban_db_connect.py:947–1029`.
- `StepContext.homes` allows cross-home reads, but `Notice.applies` receives a single HomeView; owner ambiguity across profiles must be reported from contextual evaluation or support a contextual notice. `needed=False` can't call `apply` merely to `owe`. Need plan/report-only handling when every candidate is unresolvable. Use current server time rules for deadlines. Do not infer prior shell overrides, a live claimant or an external Git worktree. `engine/api.py:137–165,195–208`.

## 8. Unknowns

- UNKNOWN: original external pins, workspace absolute spelling after relocation, which dispatching home opened a shared board, and common Git root when checkout evidence is unavailable. Identical installations can require different results; report unresolved rows, use only the conversion-time machine facts actually read by the target.
- UNKNOWN: which live TUI owner subscribes/polls first on genuinely ambiguous branches, shared IDs or profile collisions; identities absent from old subscriptions can't be recovered from a display label. No global TUI receipt.
- UNKNOWN: exact writer of identical unversioned schemas, externally reduced DBs, malformed metadata, same-named custom SQLite objects; markers prove only supported lower bounds. No historical feature usage or supportable floor solely from file absence.
