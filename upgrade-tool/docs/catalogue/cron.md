# Catalogue: cron

## 1. Data in this area

All paths below are **each-home**, relative to the owning home, not to the scheduler process's launch home. Iterate root and named profiles separately. Do not copy root jobs into profiles. `J`, `E`, `I`, `D`, `N`, `B`, `S` in tagged pointers mean `cron/jobs.py`, `cron/executions.py`, `cron/incidents.py`, `cron/delivery_queue.py`, `cron/notepad.py`, `cron/bot_chat_legacy.py`, `cron/suggestions.py`. First release means first **in this chain**. Through 1.0.2 unless an end is specified. Sources for enumeration: `git ls-tree -r --name-only TAG cron`; `git grep -nE 'cron_dir /|/ ["\x27]cron["\x27]|_write_marker\(|_FILE =|_FileLock\(' TAG -- cron` (also inspect `CronStore`, `_root`, `_connect`, `queue_path`, `_marker_path`).

|Home-relative path|First|Enumeration and use|
|---|---|---|
|`cron/jobs.json`|0.20.0|Single unversioned document; never glob for `jobs*.json`. Current-store resolution `v1.0.2:J:125-172`.|
|`cron/executions.db`|0.20.0|One SQLite image; `cron_incidents` shares it from 0.20.6, via an **independent** opener. `v2026.8.3:E:20-62`, `v2026.8.27:I:61-110`.|
|`cron/notepad.db`|0.20.1|One lazy per-home job/key store, not one DB per job. `v2026.8.13:N:34-75`.|
|`cron/deliveries.db`|0.21.1|One queue + tombstones, not gateway delivery obligations. `v2026.9.7:D:81-124`. For each DB include exact main file's SQLite `-wal`, `-shm`, `-journal` via engine, never as independent members.|
|`cron/suggestions.json`|0.20.0|One list of pending/decided suggestions, not scheduled work. `v2026.8.3:S:49,76-105`.|
|`cron/output/`|0.20.0|Ensure this directory before reading jobs, even with no jobs (`v2026.8.3:cron/jobs.py:530,1013–1016`).|
|`cron/output/<job-id>/*.md`|0.20.0|One directory per job, including jobs no longer present; enumerate actual directories/files, not just live IDs. Time-named run output and one-shot diagnostic history. `v2026.8.3:J:2525-2636`, `v1.0.2:J:3323-3367`. User executable scripts live at **`scripts/`**, not a second cron store.|
|`cron/.jobs.lock`, `cron/.tick.lock`, `cron/ticker_heartbeat`, `cron/ticker_last_success`, `cron/ticker_last_error`, `cron/catch_up_occurrences`|0.20.0|Advisory lock files, epoch/error diagnostics, integer counter. `v2026.8.3:J:267,844-999`, `v2026.8.3:cron/scheduler.py:588`. `.fire-<uuid5>.lock` per fire lock key from 0.20.2 (`git grep -nF '.fire-' TAG -- cron`); no lock-content migrations.|
|`cron/usage_audit.jsonl`, `cron/inflight_forced_releases.jsonl`, `cron/persisted_error_recoveries.jsonl`, `cron/timezone_migration_catchups.jsonl`|0.20.1, 0.20.2, 0.20.3, 0.21.1 respectively|Independent append-only histories, not queues. `v1.0.2:cron/scheduler.py:934,1228`, `v1.0.2:J:1078-1102,1172-1188`. Never backfill from job statuses.|
|`cron/external-workers/<execution-id>.{json,ready,stderr}`|0.21.1 (`.json`, `.ready`); 0.21.4 (`.stderr`)|Handoff payload, acknowledgement, diagnostic for actual detached worker; `v2026.9.7:cron/scheduler.py:3143-3147`, `v2026.9.21:cron/scheduler.py:3418-3422`, `v1.0.2:cron/scheduler.py:3463-3472`. Enumerate actual members, not stale DB claims.|
|`cron/bot_chat_pending/*.json`|0.21.4|Only direct `*.json`; `.lock` (producer), `.drain.lock` (consumer) used through **0.22.2**, no longer used at 0.22.1. `v2026.9.21:cron/bot_chat_delivery.py:23-52,65-116`; replacement `v0.22.1:B:23-49,103-122`. Non-JSON files ignored.|
|`cron/admissions/*.json`|0.22.1|Actual request journals, keyed by admission identity; no derivation from jobs. `v1.0.2:cron/scheduler_authority.py:36,88,214`.|
|`cron/cancels/<execution-id>.cancel`, `cron/dispatch_held.json`|0.22.6|Actual cancellation markers and hold interval, not scheduling configuration. `v0.22.6:cron/cancellation.py` (`_marker_path`), `v1.0.2:cron/cancellation.py:34-54`, `v1.0.2:cron/dispatch_hold.py:25-71`.|

**Persisted job record by era** (cumulative, unspecified releases inherit; no universal column fill). For exact writer compare `git show TAG:cron/jobs.py` function `create_job`, including optional tail, *not* `list_jobs`'s display projection. Start with §2. 0.20.1 adds `monitor_script`, `monitor_url`, `monitor_state:null`; 0.20.3 adds `failure_streak:0`; 0.20.5 optional `reasoning_effort`; 0.21.1 `last_delivery_unverified:null` and optional `failure_deliver`; 0.21.4 stops writing creation snapshots, can explicitly pin current provider/model instead; 0.21.6 `last_failure:null`, optional `interpreter`; 0.22.6 optional `timezone`, `grace_minutes`, `catch_up`; 0.23.2 optional `wrap_response`. `v1.0.2:J:1803-1824,1867-1920`. Operational stamps are sparse and event-dependent (e.g. `manual_run_at`, `run_claim`, `fire_claim`, `pending_slot`, `last_dispatch`, `last_fire_error`, quota/retry markers, delivery outcomes); absence is normal. No per-record schema number. Permissions, merge/reread, and whether an explicit edit sets a new field are not instructions to wholesale reserialize every job.

## 2. Floor

* `cron/jobs.json`: missing = no jobs; normal object `{jobs:[...],updated_at:<ISO>}`. 0.20.0 can leave bare list (empty never wrapped by this loader), missing `jobs`, partial records, old `job_id`, naive timestamps, contradictory flags, absent snapshot or explicit null. No positive older-than-floor test. Writer fields: `id,name,prompt,skills,skill,model,provider,provider_snapshot,model_snapshot,base_url,script,no_agent,context_from,schedule,schedule_display,repeat:{times,completed},enabled,state,paused_at,paused_reason,created_at,next_run_at,last_run_at,last_status,last_error,last_delivery_error,deliver,origin,enabled_toolsets,workdir`, optional `attach_to_session`. `times:null` means unlimited; `schedule.kind` = `once` (`run_at`), `interval` (`minutes`), or `cron` (`expr`); don't require every field on each row. `v2026.8.3:J:708-837,1013-1098,1392-1436,2174-2285`. A broken document is not a date marker.
* `cron/executions.db`: unstamped `executions(id TEXT PRIMARY KEY, job_id TEXT NOT NULL, source TEXT NOT NULL, process_id TEXT NOT NULL, pid INTEGER NOT NULL, process_started_at INTEGER, status TEXT NOT NULL CHECK(status IN ('claimed','running','completed','failed','unknown')), claimed_at TEXT NOT NULL, started_at TEXT, finished_at TEXT, error TEXT)` and `idx_executions_job_claimed`, `idx_executions_status_claimed`, both with descending time/id (see §3). It may be absent. No independently provable pre-floor version. `v2026.8.3:E:20-62`. No deliveries, notepad or incident schema at floor: `git ls-tree -r --name-only v2026.8.3 cron`; their absence does not predate the floor. No one-off repair of ledger status merely because it says `running`.
* Suggestions: dict with list `suggestions`, timestamp on write; bare array accepted. Output files/markers/locks may be present or absent; no older-shape discriminator (`v2026.8.3:S:76-105`, `v2026.8.3:J:844-999,2525-2636`). For later families not present at floor there is no below-floor shape to test. No cron datum alone distinguishes all supported releases. Direct floor specs: `0.20.0__0.20.1.files.md:L155,L163-L164`, `0.20.0__0.20.1.stores.md:L23-L24,L187,L206`.

## 3. Routines

**Reading the cards.** Each heading is one routine ID. PASSES.md groups routines into steps. In each table, first/last are inclusive in DATA order. The first row is the introduction (where marked F = variant 0.20.0, introduced **before 0.20.0**); the last row is the last carried. Z = **1.0.2**. All scope = **each-home**. Completion is the specified output and `needed` false on re-read, never an added migration stamp. Absence qualifies only on the explicit directory and opener branches below. For SQLite use `store_reader` + `sqlite_schema`/`PRAGMA table_info`; do not manufacture a dormant feature file, issue CRUD, or change values outside the named schema. Index/column probes are by **name**, as in Hermes, not a reason to drop extra objects. Verification: check declared schema and unchanged legacy column values, counts, PKs, and new-column defaults, then engine integrity/FK checks.

**Shared fields for every card:** order = §4; verified = read-only all-tag scan described below and cited first-tag source/diffs; absorbs = cited entry and that datum's corresponding carried rows in the concordance after §5. Unless overridden: stopped-means-stale = none; never-guess = no external input; non-determinism = none; markers = no new release evidence (a completion predicate is not a release marker). DB table/column introductions positively identify **at least** that era in a recognized store, not whether all rows have been through every step. Independent effects in the same JSON save use the same raw rows, retaining order and unrelated keys; do not copy `_normalize_job_record`/`_apply_skill_fields` on a due-scan projection back into raw records.

**Job writer W**, shared by all `J` cards: only on an effective mutation, write exactly `{"jobs":rows,"updated_at":now.isoformat()}`, indent 2, no extra LF, UTF-8. Default ASCII escaping at F, `ensure_ascii=False` from 0.20.1 (`v2026.8.3:J:1064-1098`, `v2026.8.13:J:1286-1302`, `v1.0.2:J:1565-1617`). Newer envelope proven by marker: defer to matching variant rather than downgrading. Keep file metadata via overlay; omit temp files, multiwriter retries, logging and notifications. Earlier merge guards are concurrency protection, not deletion authorization. No need to acquire `.jobs.lock` after preflight. Compare save timestamps by frozen clock or parsed ISO/offset, separate from scan time. Use conversion-time local rules on the installation machine (§7), not a former launch zone. Preserve originals and report failed, unpersistable or unrepresentable repairs; no replacement with an empty store on parse failure.

### executions-widen-status

Declared deviation (J22): If a tagged rebuild would publish a new foreign-key violation, reject the whole release pair and keep its preimage. The release’s widening path commits without a foreign-key verification pass (`v0.22.6:cron/executions.py:119–133`); the analogous delivery-queue savepoint also has no such verification (`v1.0.2:cron/delivery_queue.py:94–107`). Existing violations alone do not reject a pair.

Damaged input (J19): the release handles a declaration without literal `'missed'` by attempting its literal rebuild even when the substitution makes no change, and can retry on the next open (`v0.22.6:cron/executions.py:108–133`); the tool applies the target rule: For an unchanged declaration with proved rejection of `missed` or `cancelled`, preserve the declaration and rows and report J19. Prove rejection under otherwise valid controls (preserve their real rowids and recognize the status column case-insensitively); a finite set of accepted rows is not proof of unrestricted acceptance. A verdict dependent on hidden rowid, collation, a function, another column’s value, or a witness that cannot be constructed is UNKNOWN: report unknown, not J19 or accepts, and perform the tagged literal rebuild once where authorized. A proved unrestricted/accepting declaration with unchanged substitution is not damage.

`cron/executions.db`, open of executions. Needed: existing recognized `executions` whose creation SQL lacks literal `'missed'`.

|First|Last|Behaviour / first source|
|---|---|---|
|0.22.6|Z|Widen pre-cancellation CHECK atomically. `v0.22.6:E:62-136`.|

1. On staged DB read SQL; if absent/already contains quoted token, stop. Commit, `BEGIN IMMEDIATE`, reread, collect **all actual** column names from `PRAGMA table_info(executions)` in order. Rename to `executions_pre_widen`, execute saved old SQL replacing **first** `"'unknown')"` with `"'unknown','cancelled','missed')"`; insert named columns into new table selecting identical columns from old, then drop old. Commit; rollback on any exception (`v1.0.2:E:115-140`). Declared indexes must be recreated **after** drop. Never remove handoff/outcome/progress values or change row status. On an unchanged substitution apply the J19 decision above before rebuilding; UNKNOWN uses the tagged path, including its original failure boundary. When it changes the declaration, follow the tagged rebuild; do not retain undeclared indexes or triggers merely because they are present.
2. Fixture: floor DDL + running row, optional existing handoff value. All old fields byte-for-byte unchanged; SQL admits `cancelled` and `missed` as well as all five old states; no `_pre_widen`. Marker: `'missed'` in status CHECK. Absorbs `0.22.5__0.22.6.stores.md:L137`, `1.0.1__1.0.2.md:L226`.

- Absorbs: `0.22.5__0.22.6.stores.md:L95`.

### executions-declared-schema

Declared deviation (J23): Where the authorized live writer would refuse writes to a readable read-only SQLite original, upgrade it on a private copy and publish with the original mode kept. The release opens the actual path and runs its initializer, closing and propagating a failed write (`v1.0.2:hermes_cli/sqlite_util.py:42–66`); there is no staged write fallback. This does not authorize an otherwise unproved open.

**Launch premise — decided 2026-12-12.** Use the shared launch-scope resolver and represent a scheduler-owning boot only where this home's existing execution ledger establishes one. Unknown or absent evidence means no start-triggered write and no store created from nothing; do not infer a scheduler launch from a bare home, job list, incidental file or supervisor child marker. This scopes offline `executions-open`: the release can create an empty ledger on reached recovery; incident storage has a separate owner and idle recovery does not open it. See [gateway §3](gateway.md#delivery-create-base) for the corresponding gateway premise.

`cron/executions.db`, open of executions and **separate** open of incidents. Release declaration: reached recovery open initializes or completes the table/indexes; a separately reached incident open can declare `alerted_at`. Offline authorize execution-ledger writes only under the launch premise and do not initiate an incident open from bare scheduler idle recovery. For already-existing execution tables the alterations below have their own predicates; don't run two row migrations. No fresh historical incidents, outcomes or receipts.

**Incident declaration only — class (c).** On an existing admitted execution ledger, from 0.20.6, pull in only the tagged DDL/index declaration, never the incident opener's journal, header or mode changes. Eligible: no object named `cron_incidents`, or an ordinary rowid table matching a carried tagged declaration (base shape through 0.21.3; from 0.21.4 also the target shape with nullable `alerted_at`, whether fresh or appended). Only the named stock indexes may be ensured when absent; an incompatible object under a required table/index name, missing stock column, or foreign declaration is untouched, without a hold or report, and does not block execution work. A failure during eligible declaration keeps the tagged committed prefix and reports the rest owed. Idle execution recovery selects executions only; incident readers initialize before first query, so absence and empty declaration behave the same until reached use (empty list, missing ID, zero count). Invalid filter shortcuts do not inspect either shape. `v2026.8.27:cron/incidents.py:81–128,262–301`; `v2026.9.21:cron/incidents.py:75–98`; `v1.0.2:cron/incidents.py:63–111,281–310`, `cron/executions.py:503–519`.

**Journal cold-load rule.** For a present empty `config.yaml` or a dangling link, follow that target's cold loader: where it takes defaults, take the same defaults; where it refuses or cannot determine policy, keep journal transition and dependent optional permission work undecided and report that class once, not as damage. A literal unrecognized mode uses the tagged default (`v1.0.2:sqlite_support.py:165–175`). **Pending pass-author table:** per-target empty-file and dangling-link cold-load outcomes (including the 1.0.1+ status distinction); no outcome assumed here.

|First|Last|Declared objects, cumulative delta / first source|
|---|---|---|
|F|0.20.5|Floor table, `idx_executions_job_claimed(job_id,claimed_at DESC,id DESC)` and `idx_executions_status_claimed(status,claimed_at DESC,id DESC)`. `v2026.8.3:E:40-62`.|
|0.20.6|0.21.0|Also `cron_incidents(id,job_id,error_sig,state,failure_type,first_seen_at,last_seen_at,acked_at,closed_at,error,output_file)`; `idx_cron_incidents_job(job_id)` and `idx_cron_incidents_state(state)` on that table. Exact types/null/defaults `v2026.8.27:I:81-111`.|
|0.21.1|0.21.1|Fresh executions now embeds `handoff_pending`, `handoff_started_at` between status and claimed_at; open also ensures `scheduled_instant` and nonunique `idx_executions_occurrence(job_id,scheduled_instant) WHERE status='completed'`. `v2026.9.7:E:40-81`.|
|0.21.2|0.21.3|Also `delivery_outcome TEXT` before the scheduled-instant ALTER. `v2026.9.11:E:77-83`. **Not in deliveries.db**.|
|0.21.4|0.21.5|Incidents fresh DDL inserts `alerted_at TEXT` before `closed_at`; ALTER existing table only if missing (NULL for historic incidents). `v2026.9.21:I:70-99`.|
|0.21.6|0.22.5|Also `progress_at TEXT`, after scheduled instant, before occurrence index. `v0.21.6:E:92-98`.|
|0.22.6|Z|Fresh executions status also admits `cancelled,missed`; existing rebuild separate above. `v0.22.6:E:40,62-106`.|

1. For a missing executions table use target's own CREATE. For an existing table widen first when applicable; ensure handoff cols, job/status indexes, outcome, scheduled instant, progress, occurrence index in that physical initializer order. After eligible execution declaration work, the independent class (c) incident DDL can create the absent table, add `alerted_at` when declared and ensure its two indexes under the shape gate above; do not run the separate incident writer setup. Exact newest DDL `v1.0.2:E:69-112; v1.0.2:I:74-105`. Never rebuild purely to reorder appended columns. No PRAGMA user_version ladder.
2. Fixtures per row: prior row's DDL in existing DB, one legacy execution and (where present) one open incident. Expect only listed delta, empty newly introduced table, unchanged timestamps, nullable additions NULL, handoff pending 0. An existing admitted incident-only or execution-only DB can gain the missing eligible domain. The release initializes an absent ledger on reached recovery; the offline interim gate never creates it from nothing. Index-only holes also repair. Markers = introduced objects above; base indexes not unique to a release. Absorbs `0.20.0__0.20.1.stores.md:L106`, `0.20.5__0.20.6.stores.md:L37`, `0.21.3__0.21.4.stores.md:L77`, `1.0.1__1.0.2.md:L225,L227-L228`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L95`.

### executions-handoff-columns

`cron/executions.db`, execution open; needed: `executions` exists and either handoff column absent.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.1|Z|Add tracking without assigning owners. `v2026.9.7:E:60-68`.|

1. Add missing `handoff_pending INTEGER NOT NULL DEFAULT 0`, then `handoff_started_at REAL`. No owner/liveness test, no UPDATE. 2. Fixture: floor claimed row → `(0,NULL)`; pending=1 already present survives if only second column was missing. Marker: both names. Absorbs `0.21.0__0.21.1.otherstores.md:L53`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L95`.

### executions-delivery-outcome

`cron/executions.db`, execution open; needed: existing `executions` lacks `delivery_outcome`.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.2|Z|`ALTER TABLE executions ADD COLUMN delivery_outcome TEXT`. `v2026.9.11:E:77`.|

1. Add when absent. 2. Fixture: completed execution with an old error → exact original row plus NULL; do not infer sent/failed from status, job output or tombstones. Marker: column. Absorbs `0.21.1__0.21.2.md:L61`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L95`.

### executions-occurrence-column

`cron/executions.db`, execution open; needed: existing executions lacks `scheduled_instant` or occurrence index missing.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.1|Z|Add `scheduled_instant TEXT`; exact completed-only index. `v2026.9.7:E:77-81`.|

1. Add missing column (NULL) and ensure the partial index from declared schema; on newest release progress addition can precede index creation. 2. Fixture: completed row with known claimed time and running sibling → both NULL; index exists, nonunique, predicate exactly `status='completed'`. Persist no guess at the scheduled occurrence, and no inferred UTC time. Marker: column/index. Absorbs `0.21.0__0.21.1.otherstores.md:L60`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L95`.

### executions-progress-column

`cron/executions.db`, execution open; needed: existing executions lacks `progress_at`.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.6|Z|Add `progress_at TEXT`, no backfill. `v0.21.6:E:92-98,178-185`.|

1. Add missing column. 2. Fixture: `running` row with claimed/started timestamps → progress NULL, not a fresh heartbeat; stale-claim reader falls back to claim age. Marker: column. Absorbs `0.21.5__0.21.6.stores.md:L53`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L95`.

### deliveries-widen-status

`cron/deliveries.db`, queue open. Needed: `deliveries` exists and its stored CREATE SQL lacks literal `'suppressed'`.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.4|Z|Per-table savepoint rebuild; `v2026.9.21:D:87-106`.|

1. For this table only: `SAVEPOINT notification_disposition`; rename to `deliveries_old`; execute original SQL with **all** `"'unknown'"` → `"'unknown','suppressed'"`; `INSERT INTO deliveries SELECT * FROM deliveries_old`; drop old; release. On error `ROLLBACK TO` and `RELEASE`, rethrow. No stale-owner processing. See `v1.0.2:D:89-107`. 2. Fixture: first-queue DDL, one `delivering` row with owner and content → identical row, widened CHECK; marker quoted new disposition. Protect unknown extra schema as for execution rebuild. Absorbs `0.21.3__0.21.4.stores.md:L55`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L102`.

### delivery-tombstones-widen-status

`cron/deliveries.db`, queue open, immediately after preceding rebuild. Needed independently on existing `delivery_tombstones` lacking `'suppressed'` in SQL.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.4|Z|Same savepoint algorithm with `delivery_tombstones_old`; `v2026.9.21:D:87-106`.|

1. Apply preceding routine's exact rename/replace/copy/drop to `delivery_tombstones`; the constrained field is `terminal_status`. 2. Fixture: widened deliveries + old tombstone (`'x','unknown',NULL`) → only tombstone rebuilt, same three values; SQL accepts `'suppressed'`. Marker applies to this table, not a proxy for its sibling. Absorbs `0.21.3__0.21.4.stores.md:L55`, `1.0.1__1.0.2.md:L229`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L102`.

### deliveries-declared-schema

Declared deviation (J22): An authorized tagged rebuild that introduces a foreign-key violation rejects the whole pair and retains its preimage (see `executions-widen-status`).

Declared deviation (J23): Upgrade a readable read-only original on a private copy and publish with its original mode kept where the authorized live writer would refuse (see `executions-declared-schema`). Neither deviation authorizes dormant delivery-store DDL.

Left for Hermes (J18): Preserve delivering rows, job JSON, execution identity and tombstones. Real drain, not DDL, fences an abandoned holder as unknown without resend and attempts applicable write-back. This is not a legacy suppression.

Fresh branch (FRESH.md §3, Other store opens): The release initializes an absent store at a live transaction. Offline, no request-only creation or chmod; the fixed declaration in an admitted existing store is tracked in EAGER. A proved J15 lookup qualifies even on a miss.

`cron/deliveries.db`, queue open. Needed: fresh queue transaction or existing queue DB missing either table or `deliveries.for_failure`.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.1|0.21.3|Create deliveries + tombstones and ensure failure bit. `v2026.9.7:D:97-124`.|
|0.21.4|Z|Both CREATE CHECKs include `'suppressed'`; earlier CHECKs have their own rebuilds. `v2026.9.21:D:87-136`.|

1. After any rebuilds create missing `deliveries(execution_id TEXT PRIMARY KEY,job_json TEXT NOT NULL,content TEXT NOT NULL,for_failure INTEGER NOT NULL DEFAULT 0,status TEXT NOT NULL CHECK(...),owner_process_id TEXT,owner_pid INTEGER,owner_started_at INTEGER,created_at TEXT NOT NULL,finished_at TEXT,error TEXT)` then `delivery_tombstones(execution_id TEXT PRIMARY KEY,terminal_status TEXT NOT NULL CHECK(...),finished_at TEXT)`. `status IN ('pending','delivering','delivered','failed','unknown'[, 'suppressed'])`; tombstone excludes pending/delivering. Add missing `for_failure INTEGER NOT NULL DEFAULT 0` separately. No secondary indexes, triggers, outcome column, or queued payload conversion (`v1.0.2:D:109-136`).
2. Fixture: empty recognized file → both empty tables, exact target CHECK; existing deliveries without failure bit → old rows 0, existing bit 1 unchanged. Never enqueue to bootstrap. Markers: recognized queue ≥0.21.1, new CHECK ≥0.21.4. Absorbs `0.21.0__0.21.1.otherstores.md:L67`, `1.0.1__1.0.2.md:L230`.

- Absorbs: `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L102`.

### notepad-declared-schema

Fresh branch (FRESH.md §3, Other store opens): The release initializes an absent store at a live transaction. Offline, no request-only creation or chmod; the fixed declaration in an admitted existing store is tracked in EAGER.

`cron/notepad.db`, open of notepad; needed: a fresh notes transaction or an existing DB lacking `cron_notepad`.

|First|Last|Behaviour / first source|
|---|---|---|
|0.20.1|Z|Create only on notepad operation. `v2026.8.13:N:46-61`.|

1. `CREATE TABLE IF NOT EXISTS cron_notepad(job_id TEXT NOT NULL,key TEXT NOT NULL,value TEXT NOT NULL,updated_at TEXT NOT NULL,PRIMARY KEY(job_id,key))`. 2. Fixture: existing empty DB → empty table with this composite PK; existing note text and timestamp unchanged; missing DB on idle start → nothing; a notes transaction initializes it. Marker: table/PK. Absorbs `0.20.0__0.20.1.stores.md:L23,L148`, `1.0.1__1.0.2.md:L231`.

- Absorbs: `0.22.1__0.22.3.stores.md:L118`; `0.22.2__0.22.1.stores.md:L109`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L124`.

### cron-mail-disposition

Left for Hermes (J21): `cron-retired-local-fallback` is a read-only witness independent of `mail-drain`: require a still-queued old-format Bot Chat mail object with nonempty string `id`, `home`, and `content`, string `profile` (including empty), present `sequence`, and object `job`; no matching stored canonical admission or definitive refusal receipt (see below). The profile field distinguishes the old envelope from the new `defer` writer, which omits it (`v0.22.1:cron/bot_chat_legacy.py:23–32`). Do not follow the recorded home or test a live owner to decide the warning. From 0.22.1 in DATA order the old local fallback is gone; a valid old record transfers only when a live canonical owner accepts it, stays queued on discovery or delivery uncertainty, and can instead be suppressed or marked ambiguous under the tag’s guards. No offline send, claim or proof of failure. `v0.22.2:cron/bot_chat_delivery.py:75–82,129–138`; `v0.22.1:cron/bot_chat_legacy.py:35–60,63–100`; `v1.0.2:cron/bot_chat_legacy.py:87–135`.

**J21 receipt evidence (read-only).** Probe `runtime/bot_live_delivery/<id>.json` only inside the same discovered home as the envelope, and only for an exact string ID matching `[0-9a-f]{32,64}`; never follow the envelope's `home` as a path or normalize the ID. An absent, unreadable, unparseable or non-object receipt does not suppress J21. For canonical positive evidence require `delivery_id` equal to the stem, `id` equal too **if present**, nonempty string `profile_home`, `session_id`, and `principal_id`, a string `message`, and the tagged canonical status (`canonical`, `queued`, `claimed`, `settled`, `failed`, `cancelled`, `ambiguous`). Require `profile_home` to identify the discovered home. A nonempty string `admission_id` then suppresses J21 independently of status; do not query or revalidate the live FIFO. The older `owner` ticket's scan requires **both** IDs, integer creation/sequence and a complete owner pin, but a newly created canonical receipt may omit `id`. The exact reader parses a JSON object; the two-ID rule is a legacy scan rule, not a condition of the exact read or the canonical scan. See `v0.22.1:tools/bot_live_delivery.py:101–108,138–173`, `gateway/session_bot.py:22–24,29–57`; `v1.0.2:bots/live_delivery.py:27,131–138,236–265,341–354`, `gateway/session_bot.py:27–67`.

**Terminal is not synonymous with admitted.** All four terminal statuses on valid admission-backed receipts mean the old envelope is not waiting for first admission: no J21, even if its own status is still `queued`. This is not a success or final no-retry claim (an eligible failed admission can have a live derived retry). From 0.22.3 a valid canonical `failed` receipt with `refused: true` and no `admission_id` answers the same delivery definitively without admission, so it also suppresses J21. Require the canonical shape above and string `reply`, `error` and `reason` for this stock refusal. A bare terminal status without such evidence does **not** by itself suppress J21: an `ambiguous` pre-admission pin is an explicit unknown, and a legacy terminal ticket is not a canonical admission or refusal. The live polling helper returns terminal status without waiting, but the canonical door only reuses admission-backed receipts or (from 0.22.3) a definitive refusal, with identity checked; a leftover non-admission ticket may still block the door as unknown. Do not repair, requeue or transfer any envelope offline. `v0.22.1:gateway/session_bot.py:497–519`; `v0.22.3` same path `:746–758,831–843`; `v1.0.2:bots/live_delivery.py:28–29,385–389`, `gateway/session_bot.py:55–73,484–498,568–595,802–809,838–882,928–940,981–1015`, `gateway/session_bot_mailbox.py:129–143`.

**Receipt provenance (DATA order).** 0.22.2 has `tools/bot_live_delivery.py` but writes a legacy owner ticket without `admission_id` (`:197–225`). First canonical receipt writer is 0.22.1: `gateway/session_bot.py:527–563,566–575` sets `admission_id` after the FIFO call and writes the result at the same delivery ID (`gateway/session_bot_mailbox.py:60–80`). `tools/bot_live_delivery.py:315–327` is the reader, not the writer. That delivery helper stays in `tools/bot_live_delivery.py` through 0.23.5 (0.22.1, 0.22.3–0.22.7 and 0.23.0–0.23.5); at 0.23.6 it moves to `bots/live_delivery.py`, there in 1.0.0, 1.0.1 and 1.0.2. The canonical writer publishes before returning; the legacy cron drain supplies the same ID, sets `transferred` after a successful return and only then writes the old envelope (`v0.22.1:cron/bot_chat_legacy.py:87–99,112–119`; `v1.0.2:gateway/session_bot.py:996–1027`, `cron/bot_chat_legacy.py:123–134,147–151`). A crash before that last write can leave a stale `queued` envelope. Conversely, the cron flag `transferred` itself does not prove a successful result or even admission (the returned status can be a refusal). The later cron loop still looks for a live owner before replaying the same ID; it does not inspect the receipt first offline or on an ownerless tick.


Damaged input (J17): the release handles “Malformed record or incomparable sequence values” as follows: Unreadable records skipped; mixed sort keys can abort the drain. See `v1.0.2:cron/bot_chat_legacy.py:37–54`; the tool applies the target rule: Skip as reader does, never invent a sequence. On sort failure hold all ordered dispositions, including suppression write-back; independent job work may proceed. Successful repair leaves no hold; held back: datum only on unresolved input (One pending directory).

**Inputs (J17).** Installation data: pending records. Release constants: ordering key. Machine facts: none beyond the shared writer. `v1.0.2:cron/bot_chat_legacy.py:37` · `v1.0.2:cron/bot_chat_legacy.py:54` · `v1.0.2:cron/bot_chat_legacy.py:147`. If the target cannot resolve the affected input, preserve it and report the scoped J17 error, not a §4 notice.

Left for Hermes (J08): Keep unresolved or deliverable output queued with original ID and target, without a claim. Tick retries policy or handoff. Only a terminal receipt can settle execution and the latest matching job.

`cron/bot_chat_pending/*.json`, start of cron ticker, before due scan. Needed: a queued, readable record with a **locally decidable** disposition below. Do not visit arbitrary absolute paths from record contents. No dependence on host PID/lease: `claimed` means uncertain external effects even when every process is stopped.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.4|0.21.5|Old deferred lane: for an existing valid queued failure notice, recheck **target** home's warning policy for `tui`, locally suppress before any claim. UTF-8, direct children, sort by required `sequence`; no structural invalid-target/malformed terminalization. `v2026.9.21:cron/bot_chat_delivery.py:38-57,96-124`.|
|0.21.6|0.22.2|Also accepts UTF-8 BOM. `v0.21.6:cron/bot_chat_delivery.py:38-54,96-124`.|
|0.22.1|0.23.6|Retired CLI lane: first mark malformed queued records ambiguous, then missing known target DB ambiguous, then suppression; valid remainder requires a live owner. `v0.22.1:B:35-100,103-122`.|
|1.0.0|Z|After a durable suppression invoke `cron-mail-settle-suppression` before the next file (real transfers remain live work); never invent a terminal receipt. `v1.0.0:B:138-162`, `v1.0.0:cron/delivery_outcome.py` (`settle_quietly`, `_terminal`, `_settle_job_record`).|

1. Enumerate direct children sorted `(record.get('sequence',0),filename)` among objects with status exactly `queued`. Unreadable/nonobject: preserve evidence. Incomparable sequence types: report; don't silently reorder claims. All other statuses, including `claimed`, `settled`, `ambiguous`, `transferred`, ignored.
2. In key order `id,home,content` require nonempty strings (no strip). If missing, set `status:'ambiguous', error:'malformed legacy bot-chat record (missing '+', '.join(missing)+'); not delivered'`. Else if `record.get('job') or {}` is not a dict, ambiguous with `malformed legacy bot-chat record (job is not an object); not delivered`. Preserve all unrelated keys. For a known resolved home without a file `state.db`, ambiguous with `bot-chat delivery target no longer exists: <resolved-home>`. Never infer that a moved/external home was deleted. If truthy `for_failure` and effective warning notifications disabled for `tui`, set `status:'suppressed',error:null` (`v1.0.2:B:87-115`, `v1.0.2:gateway/warning_notifications.py:95ff`). Otherwise do not write. An absent owner, discovery error or failed send leaves queued, **not** ambiguous. Successful real send alone creates `transferred,error:null,receipt_status:<receipt.status or null>`; never synthesize that branch.
3. Persist per record atomically (0600, `atomic_json_write`; no removal). From 1.0.0 pass only a new suppression event once to `cron-mail-settle-suppression`. Report incomplete settlement without raw identifiers. Fixtures: queued `{content:'x'}` → ambiguous with `missing id, home`; valid failure at suppressed known target → suppressed, error null; BOM copy eligible starting 0.21.6; queued with vanished known target is ambiguous only from 0.22.1; claimed unchanged for all variants. Cross-home/external path and unknown effective policy → owe, no write. Marker: determinable records no longer queued, not an era marker. Absorbs `0.22.2__0.22.1.files.md:L87,L127,L153`.

### cron-mail-settle-suppression

Damaged input (J17): the release handles “Malformed record or incomparable sequence values” as follows: Unreadable records skipped; mixed sort keys can abort the drain. See `v1.0.2:cron/bot_chat_legacy.py:37–54`; the tool applies the target rule: Skip as reader does, never invent a sequence. On sort failure hold all ordered dispositions, including suppression write-back; independent job work may proceed. Successful repair leaves no hold; held back: datum only on unresolved input (One pending directory).

Damaged input (J14): the release handles “Malformed jobs.json” as follows: Final load retries strict=False, flattens jobs maps (id or key), wraps bare lists, replaces invalid nested jobs with [], drops nondicts, clamps invalid repeat.completed to nonnegative int or zero. Invalid top scalar, unreadable or failed retry raises. See `v1.0.2:cron/jobs.py:1374–1473`; the tool applies the target rule: Use target loader only, save repaired objects under jobs writer with replace only for unmergeable and failed peek. Keep preimage. Never save after hard failure, including nested settlement. Successful repair leaves no hold; held back: datum only on unresolved input (Jobs document on failure).

- **Owner / position:** Run this slot in `mail-drain` immediately after each successful suppression save and before the next record. Ordinary `jobs-load` follows the drain.
- **Datum / scope:** each-home. Primary input `cron/bot_chat_pending/*.json`, same queue owner's `cron/deliveries.db` (including tombstones), `cron/executions.db`, `cron/jobs.json`. The destination of a notification supplies warning policy, **not** the ledger namespace. Check levels independently before writes; stage the affected set together.
- **Trigger:** start of ticker, offline pre-dispatch housekeeping. Introduced 1.0.0 for this transition, carried through 1.0.2. Do not confuse the older settlement helper or real queue drain with this new caller.
- **Needed:** on the preimage, `cron-mail-disposition` would change exactly `queued` to `suppressed` (valid record, reachable known target with state, truthy failure flag, proved disabled TUI warnings), job mapping has truthy `id` and `execution_id`, and the post-transition lookup below has a terminal result. With that event, run the guarded projection below; a field write is needed only for a matching queued ledger row or a different guarded job pair, plus any intrinsic load repair. Compute on a read-only projection of the ordered prefix. No queued source event means false, including old suppressed/ambiguous/transferred or claimed files. No persistent work queue of our own.
- **Completion:** durable disposition consumes the event. Applicable execution and job fields reflect the terminal result. No extra marker; suppression alone proves neither receipt nor update. Never claim success on impossible settlement. Evaluate `cron-missing-outcome` only under PASSES.md §4. A pre-existing suppressed file is never a request to sweep.

| First | Last | Delta | First witness |
|---|---|---|---|
|1.0.0|1.0.2|After actual durable handoff or suppression, attempt terminal write-back. Only suppression is available offline.|`v1.0.0:cron/bot_chat_legacy.py:138-162`, `v1.0.0:cron/delivery_outcome.py:22-73,264-284`, `v1.0.0:cron/delivery_queue.py:206-224`, `v1.0.0:cron/executions.py:466-479,654-692`, `v1.0.0:cron/jobs.py:1644-1654`|

**Algorithm**

1. Apply the existing ordered disposition algorithm and preserve unrelated fields, BOM input handling and private atomic replacement. Never initiate a transfer. For the just-suppressed record use `job = record.get('job') or {}`. Reject malformed job in the parent routine. If either ID is falsey return. Convert both to strings as in `settle_queued_delivery`. Use the queue schema opener, not a direct uninitialized SQL file. With both IDs this lookup itself reaches a transaction even if there is no terminal result. Retain any required empty initialization from `deliveries-declared-schema` (FRESH.md §3, Other store opens), independently of the write-back predicate (`v1.0.2:cron/delivery_queue.py:139–161,206–224`, `v1.0.2:cron/delivery_outcome.py:264–277`). Do not infer success from the new local status.
2. Select `deliveries` by exact `execution_id` first; only on no row use `delivery_tombstones.terminal_status` for the same ID (no error there). Missing or status outside `delivered,suppressed,failed,unknown` returns without a result. For `delivered` only, re-evaluate `parked_execution` against the **current** queued set including later siblings. Another parked row for that execution prevents settlement. A read failure is not absence. `v1.0.2:cron/delivery_queue.py:206-224`, `v1.0.2:cron/bot_chat_legacy.py:37-59`.
3. Ledger outcome is respectively `delivered,suppressed,failed,failed`. Job error is NULL for the first two, else `str(row.get('error') or f"delivery {row['status']}")`. On the staged execution store `UPDATE executions SET delivery_outcome=? WHERE id=? AND delivery_outcome='queued' AND status IN ('completed','failed','unknown')`. Never change attempt status. **Zero rows does not cancel step 4**. `v1.0.2:cron/executions.py:466-479`.
4. Sanitize job error using the target routine: falsey unchanged, otherwise forced text and URL-credential redaction, first 2,000 characters, literal `[REDACTED - redaction failed]` on actual redactor exception. Missing external policy is not proof of such an exception. Select the job's latest execution using `job_id=? ORDER BY julianday(claimed_at) DESC, claimed_at DESC, id DESC LIMIT 1`, including missed rows. Stop unless its ID equals the string execution ID. `v1.0.2:cron/jobs_error_text.py:9-29`, `v1.0.2:cron/executions.py:654-692`.
5. At this point `_with_job` invokes `load_jobs`: apply the existing `jobs-container` and `jobs-repeat-completed` load semantics here, not a due scan. First strict matching `job.get('id') == job_id` only. Require `completions = job.get('canonical_completions') or []` nonempty and `completions[-1] == execution_id`. Do not coerce stored values. Missing job or mismatch stops. Unreadable list is J14. Only `last_status == 'delivery_queued'` changes, to `delivery_failed` on truthy sanitized error, else `ok`. Other statuses, including missing/NULL, carry through via `.get`. If the resulting `(status,error)` equals the old `.get` pair, no write. Otherwise assign **both** `last_status` and `last_delivery_error`, even NULL, and save via cron writer W (the writer in this section, jobs envelope, real `updated_at`, UTF-8, indent 2, no extra LF). Do not invoke a run-outcome save. `v1.0.2:cron/jobs.py:1386-1410,1644-1654`, `v1.0.2:cron/delivery_outcome.py:29-73,264-284`.
6. Hermes isolates bookkeeping exceptions after the disposition. Preserve already proved stages and report unresolved portions without raw errors; never repeat a send. A staging integrity failure is not a Hermes warning: fail the whole pair if safe commit cannot be proved. No logging, live locks, network, config access or plugin execution in the port. Supply resolved policy as data.

- **Order:** prepare execution outcome columns and delivery queue/tombstone schema first; target warning config and state existence first. Then above, ordinary jobs load/scan, Desktop and retained-stamp work. Keep nested load effects even if a later job guard fails. Do not hoist all suppressions above the parked check.
- **Stopped means stale:** no live mutex or owner query. Stale does not prove a terminal send. This path does not call `recover_abandoned`.
- **Never guess:** unknown target or warning decision leaves queued, J08. Missing terminal evidence never authorizes a write. If external policy prevents only the job projection, keep proved ledger work. Once the execution is settled, J16 no longer applies. Do not rewrite an independently newer participant.
- **Non-determinism / markers:** compare parsed job envelope with only genuine writer time normalized, assert original times on no-op. No release lower bound from suppression or a terminal ledger value alone.
- **Absorbs:** `0.22.2__0.22.1.files.md:L87,L127,L153` (parent/older context), `0.22.3__0.22.4.md:L194`, `0.22.5__0.22.6.stores.md:L102–107` (shared write-back logic, not the live sweep), `0.23.6__1.0.0.stores.md:L195` (in-flight boundary). The new local caller is established by the tagged source, not attributed to an earlier spec.
- **Verified:** compare `git diff v0.23.6 v1.0.0 -- cron/bot_chat_legacy.py cron/delivery_outcome.py`; no changes in `git diff v1.0.0 v1.0.2 -- cron/bot_chat_legacy.py cron/delivery_outcome.py cron/executions.py cron/jobs.py cron/jobs_error_text.py cron/delivery_queue.py`.
- **Fixtures:** queue DDL in `deliveries-declared-schema`; valid failure at suppressed known target, execution E of J completed/queued, last completion E, latest attempt E, job delivery_queued with stale error. Suppressed tombstone → ledger suppressed, job ok/NULL. Unknown tombstone → ledger failed, job delivery_failed/`delivery unknown`. Delivered with second still-parked E → unchanged until the last parked record clears. Newer attempt or mismatched completion → only ledger changes. Already terminal ledger with matching job still permits job update. Nonqueued source or second invocation → no writes. Test repeated job IDs, missing receipt, unreadable job file, already equal fields and oversized error separately.

### jobs-container

Damaged input (J14): the release handles “Malformed jobs.json” as follows: Final load retries strict=False, flattens jobs maps (id or key), wraps bare lists, replaces invalid nested jobs with [], drops nondicts, clamps invalid repeat.completed to nonnegative int or zero. Invalid top scalar, unreadable or failed retry raises. See `v1.0.2:cron/jobs.py:1374–1473`; the tool applies the target rule: Use target loader only, save repaired objects under jobs writer with replace only for unmergeable and failed peek. Keep preimage. Never save after hard failure, including nested settlement. Successful repair leaves no hold; held back: datum only on unresolved input (Jobs document on failure).

**Inputs (J14).** Installation data: jobs bytes. Release constants: tolerant parser. Machine facts: none beyond the shared writer. `v1.0.2:cron/jobs.py:508` · `v1.0.2:cron/jobs.py:2915` · `v1.0.2:cron/jobs.py:2955` · `v1.0.2:cron/jobs.py:1386`. `v1.0.2:cron/jobs.py:1374-1473`. If the target cannot resolve the affected input, preserve it and report the scoped J14 error, not a §4 notice.

Fresh branch (FRESH.md §3, Files and directories): Before any read, ensure `cron/` and `cron/output/` even without a jobs file. Missing directories qualify independently; do not create JSON or job output. See `v2026.8.3:cron/jobs.py:530,1013–1016`.

`cron/jobs.json`, every load. Needed for the JSON write: target parser flags a repair and target would save its resulting list. No rewrite merely for formatting, BOM or omitted `jobs`. Whole-file damage is recovery, not authority to empty it.

|First|Last|Behaviour / first source|
|---|---|---|
|F|0.20.0|Strict then non-strict JSON; dict returns `.get('jobs',[])`; save a nonempty bare list or nonempty jobs on strict retry. ASCII-escaped W. `v2026.8.3:J:1013-1098`.|
|0.20.1|0.20.5|Same shapes, non-ASCII W; stopped overlay does not need stamp/merge retries. `v2026.8.13:J:1078-1122,1286-1302`.|
|0.20.6|0.21.5|Additionally flatten an ID-keyed **nested** `jobs` map, only save nonempty result. `v2026.8.27:J:1356-1436`.|
|0.21.6|Z|Invalid nested scalar → [], remove junk list members, save even empty repair; re-read under lock then replace unmergeable shapes. `v0.21.6:J:1356-1450`.|

1. Read UTF-8-sig; if strict JSON fails retry `strict=False` (literal control chars). Missing file → no JSON write; failed retry or top-level scalar/null → stops load, preserve/report. Dict missing `jobs` reads `[]` without marking a repair by itself. A bare list is its own payload. A nested map at supported tags becomes `[{**v,'id':v.get('id') or key} for key,v in insertion order if isinstance(v,dict)]`; a *top-level* id map is **not** such a map. Latest: other nested non-list → []; in a list remove each non-dict regardless of truthiness. Apply sibling repeat conversion to survivors. W if flagged. Under old `if jobs and repair`, empty/all-junk-map stays as-is on disk; do not smuggle the newer empty fix into old targets. On latest all-junk input produces canonical empty jobs. If write fails Hermes can return repaired in-memory jobs and retry; no durable completion claim.
2. Fixtures: `[{"id":"a"}]` → envelope, `[]` stays through 0.21.5 then wraps; `{"jobs":{"a":{},"b":{"id":"i"},"c":0}}` → IDs `a,i` starting 0.20.6; `{"jobs":null}` → canonical empty only from 0.21.6; `{}` untouched; literal newline in a JSON string escapes on repair. UTF-8 non-ASCII string distinguishes W's first variants. Absorbs `0.20.0__0.20.1.files.md:L54,L103`, `0.20.5__0.20.6.files.md:L98`, `0.21.5__0.21.6.files.md:L69,L80`, `1.0.1__1.0.2.md:L277`.

### jobs-repeat-completed

`cron/jobs.json`, every load, after flatten/filter. Needed: dict `repeat` contains `completed` whose **exact type** is not int or whose integer is negative. Not introduced in 0.21.1 or 0.21.2 despite carried-order wording in some specs: `git diff v2026.9.24 v0.21.6 -- cron/jobs.py`, `load_jobs`.

|First|Last|Behaviour / first source|
|---|---|---|
|0.21.6|Z|Nonnegative integer normalization and W. `v0.21.6:J:1412-1448`.|

1. Set `completed=max(int(value),0)`; on TypeError, ValueError or OverflowError set 0. Do not set missing `completed`, make `repeat` into a dict or change `times`. 2. Fixture values `null,"2",true,1.9,-2,Infinity,{},0` → `0,2,1,1,0,0,0,0`; other keys identical. Need not resave valid 0. Absorbs `0.21.5__0.21.6.files.md:L69`, `0.21.1__0.21.2.md:L194` (corrected boundary).

### jobs-legacy-id

`cron/jobs.json`, start of ticker before eligibility, including disabled/terminal rows. Needed: surviving raw object with falsey `id`.

|First|Last|Behaviour / first source|
|---|---|---|
|F|Z|Recover old key or assign UUID4 prefix. `v2026.8.3:J:2174-2193`, `v1.0.2:J:2915-2932`.|

1. `row['id']=row.pop('job_id',None) or uuid.uuid4().hex[:12]`; preserve even non-string truthy legacy value, don't deduplicate IDs; if `id` truthy leave even a redundant `job_id`. W. 2. Fixture `{job_id:'a'}` → `{id:'a'}`; missing both → `[0-9a-f]{12}` stable on rerun; compare pattern not fixed random value. Absorbs `0.20.5__0.20.6.files.md:L99`, `1.0.1__1.0.2.md:L278`.

### jobs-schedule-object

`cron/jobs.json`, ticker pre-scan. Needed: missing or non-object `schedule` in raw object.

|First|Last|Behaviour / first source|
|---|---|---|
|F|Z|Replace with empty map, not parse-on-create. `v2026.8.3:J:2196-2213`, `v1.0.2:J:2924-2926`.|

1. Set `schedule={}` and W, irrespective of active state. 2. Fixture `schedule:'every hour'` → `{}`, *not* interval; valid empty map untouched; no model/session defaults. Absorbs `0.20.5__0.20.6.files.md:L100`.

### jobs-invalid-run-times

`cron/jobs.json`, ticker pre-scan. Needed: either of `next_run_at`, `last_run_at` non-null and rejected by the target parser; test both independently.

|First|Last|Behaviour / first source|
|---|---|---|
|F|0.21.0|Test string type and `datetime.fromisoformat`; remove on exception. `v2026.8.3:J:2214-2268`.|
|0.21.1|Z|Test `_parse_aware`, which also requires conversion to target aware zone not to raise (edge: representable local date but UTC conversion overflows). `v2026.9.7:J:807-824,2650-2667`.|

1. Iterate next then last, pop only invalid non-null value. Do not convert a valid naive timestamp to ISO UTC. W. Fixture: `next_run_at:7,last_run_at:'?'` → both absent; `next_run_at:null` stays null, naive ISO stays unchanged if convertible. Host-dependent overflow edge: don't delete unless target zone established. Missing next is subsequently eligible for its own routine. Absorbs `0.20.5__0.20.6.files.md:L101`, `1.0.1__1.0.2.md:L278`.

### jobs-honor-pause

Damaged input (J14): the release handles “Malformed jobs.json” as follows: Final load retries strict=False, flattens jobs maps (id or key), wraps bare lists, replaces invalid nested jobs with [], drops nondicts, clamps invalid repeat.completed to nonnegative int or zero. Invalid top scalar, unreadable or failed retry raises. See `v1.0.2:cron/jobs.py:1374–1473`; the tool applies the target rule: Use target loader only, save repaired objects under jobs writer with replace only for unmergeable and failed peek. Keep preimage. Never save after hard failure, including nested settlement. Successful repair leaves no hold; held back: datum only on unresolved input (Jobs document on failure).

`cron/jobs.json`, ticker before any dispatch. Needed: eligible enabled raw record with `_coerce_job_text(state).strip()=='paused'` or truthy `paused_at`. `enabled` defaults true; `state` test here is not the normalized display state.

|First|Last|Behaviour / first source|
|---|---|---|
|0.20.1|0.20.5|All enabled rows. `v2026.8.13:J:2756-2786`.|
|0.20.6|0.20.6|Skip exact `completed` and `error` before half-pause. `v2026.8.27:J:3451-3480`.|
|0.21.0|Z|Permit recurring (`cron`,`interval`) `state=='error'` through that gate again. `v2026.8.31:J:3793-3827`.|

1. Find first raw row of same ID. Set `enabled=false,state='paused'`; only if prior falsey set `paused_at=scan.now.isoformat()` and/or `paused_reason='auto-disabled: enabled+paused contradiction'`. Continue without claiming. No need for host time to decide if timestamp already present; W still needs a save timestamp. 2. Fixture enabled with `paused_at:'t',paused_reason:'owner'` → both retained, disabled/paused. Enabled terminal error with a pause marker changes before 0.20.6, not at 0.20.6, and only if recurring from 0.21.0. Disabled half-record never repaired this way. Absorbs `0.20.0__0.20.1.files.md:L30,L107`, `0.20.5__0.20.6.files.md:L60`.

**Shared schedule evaluator for next three cards.** Evaluate against one `scan.now` in this home; use original string for manual-run identity and `run_at` emission. Before 0.20.6 only enabled gate (from 0.20.1 honor pause); from 0.20.6 exclude `completed,error`; from 0.21.0 allow recurring `error`. Stopped means no live one-shot claim or active worker; don't delete or manufacture claims. IDs are first-match in raw store. From 0.21.1 skip conversion of a slot already accounted for by `completed_occurrence` (read E; naive or NULL is not identity). From 0.21.4 ignore impossible positively identified early completions, not those with malformed finish timestamps (`v2026.9.7:cron/occurrences.py:20ff`, `v2026.9.21:cron/occurrences.py:21-45`). From 0.21.3 check for outstanding unclaimed `pending_slot` *before* normally using `next_run_at`; if such a receipt determines the active slot, don't overwrite it or pretend its dispatch reconciled. These are execution guards, not bulk historical backfills (`v1.0.2:J:3157-3225`, `v1.0.2:cron/occurrences.py:9-50,98-124`).

**Compute C(schedule, scan.now)**: before 0.21.3, interval `base+timedelta(minutes=minutes)` and cron `croniter(expr,aware_base).get_next(datetime).isoformat()`. From 0.21.3, add interval elapsed minutes in UTC then convert back to base tz. Cron chooses valid per-job IANA pin (only from 0.22.6), then configured IANA zone, then base tz; convert base to that wall clock, strip tz, iterate croniter; for up to two wall candidates test folds 0,1, return first candidate whose timestamp is strictly after base. If neither candidate works, return next wall candidate with zone attached (`v2026.8.3:J:772-837`, `v2026.9.14:J:1100-1157`, `v1.0.2:J:1198-1264`). Missing minutes/expr/croniter → None; bad expression or arithmetic may throw; outer scan skips malformed job. Only persist a usable computed value; do not rebuild all future slots. Legacy naive *next/last* are interpreted with **current system-local tzinfo** before converting to the target zone, not with the configured zone directly. Config absent/invalid → Hermes uses host-local time (`v1.0.2:J:865-876`, `v1.0.2:hermes_time.py:91-127,150-174`); that is not always UTC. Explicit `timezone` invalid → read as inherit, **no stored replacement** (`v0.22.6:cron/jobs_time.py:113-132`). If no authoritative host zone/effective profile setting, no croniter semantics or no trustworthy mapping of an external home, leave dependent fields as-is and report `cron-context`. Do not infer zone from a past offset. For JSON saves with no recoverable timestamp offset see §7.

**Single-library compatibility gate (`jobs-scan`, J24).** Install only `croniter==6.2.4`. On 0.20.1–0.22.5 in DATA order (including 0.22.2 before 0.22.1), prove each needed call, in tagged scan order, on a private candidate row before changing the raw row. A guard that stops before any croniter call does not need a library proof. On uncertainty discard that row's entire staged `jobs-scan` delta, including antecedent pre-scan repairs; publish unrelated changes. This guard does not change `jobs-load`. From 0.22.6 use the tagged library directly under existing scheduler and zone gates.

1. **Expression.** Accept five fields with ASCII decimal numbers (at most two digits per endpoint), `*`, comma lists, nonwrapping ranges and positive one-to-three-digit steps (`*/s`, `a/s`, `a-b/s`); bounds 0–59, 0–23, 1–31, 1–12, 0–6 respectively. Case-insensitive three-letter English month and weekday names use the tagged mappings. The two expanders use the same union of normal ranges, including the tagged full-cycle meaning of equal range endpoints (also when `a/s` expands to `a-a/s` at the field maximum), and the same condition for converting a full DOM/DOW set to `*`; preserve the original opposite field's wildcard spelling for that test. Admit `@midnight`, `@hourly`, `@daily`, `@weekly`, `@monthly`, `@yearly`, `@annually` case-insensitively with no surrounding text; both take the same unhashed five-field expansion. Reject empty terms, malformed or rejected expressions, numeric weekday 7 and DOM/month zero (do not rely on low aliases), descending ranges, nonpositive steps, `L/W/#/?/H/R`, and six/seven fields. The exclusions avoid special day selectors, hash/random or syntax paths, range wrap and second/year arithmetic. Both restricted DOM and DOW are allowed **only if both independent OR searches pass clauses 2–4**; do not certify merely the winning branch. Use the original expression for the actual newer call, not a normalized alias/list rewrite. Fold-equivalent returned local times are not equal if their offsets or instants differ.
2. **Starting minute.** Resolve the same effective constructor base the target supplies; add the tagged one second for `get_prev`. Range 1900–2400 with timestamp conversion capability and sufficient search margin; reject aware `fold=1`, ambiguous/nonexistent local bases, unknown offset, and non-integral-minute offsets. For aware evaluate the starting-minute equations on the UTC coordinate with the base offset; for naive use the actual wall coordinate. Let `t` be the library's epoch float and `roundtrip(t)` its supported datetime reconstruction. For next compare `floor_to_minute(floor(t)+60s)` with `floor_to_minute(roundtrip(t)+60s)`; for previous compare `floor_to_minute(ceil(t)-1s)` with `floor_to_minute(roundtrip(t)-1µs)`. Require the two starting minutes equal. Whole seconds are not required: ordinary fractional seconds choose the same minute; observing the equations also guards representational rounding at exact minute boundaries. For a naive recurrence from 0.21.3 use the tagged aware-to-wall conversion, then strip tzinfo; do not impose an offset-transition restriction on the purely naive library search. Apply the tagged attach/fold policy to its proven wall candidates. If a repeat call is reached, prove its actual candidate/base again (including second cadence sample and repeated wall candidates).
3. **Bounded calendar witness.** For each actual search (both branches if OR), get its first eligible Gregorian wall minute in the correct direction from the common starting minute under the identical expanded sets. A finite calendar calculation is sufficient: choose admitted dates, then the first/last admitted hour and minute, within fewer than `8 × 367` calendar days; if no witness, unknown. Require the 6.2.4 candidate to agree (for OR its combined result must agree with the directional min/max of the two witnessed branches). The following calendar hazards apply only for a restricted DOM in a selected month visited from that start to the witness, inclusively. Forward: if some allowed day exceeds that month's actual length, reject only if the visited day range reaches **after the last valid selected DOM** in that month (if none, the entire visited part); there the old nearest helper can take the too-large day instead of wrapping from the smallest day. Backward: on leap-year **March**, reject if any visited day is smaller than the minimum selected DOM (the backward wrap then uses prior-February length 28 versus 29). A selected February day 29 on a leap year is not intrinsically unsafe. No whole-expression ban on DOM 29–31 or February. These are conservative visited-day guards, not a prediction that every excluded date produces a difference.
4. **Aware zone proof.** For each branch require a transition-free closed interval from the earlier to the later of the actual base, starting minute and witnessed result, padded by **60 seconds at each end**. Inspect both UTC transition instants and the closed ambiguous/nonexistent wall intervals under the effective rules (same TZif data incl. POSIX tail or proved fixed offset); reject any intersecting offset change, including one-off date-line moves. Do not sample only endpoint offsets or hourly times. If transition information cannot be enumerated reliably, unknown. The margin covers only the initial minute step/rounding; it does not try to bound a DST retry after a transition. Under this proof every intermediate calendar comparison stays at the same offset, attachment already exists, old offset repair and new alternative-offset/invalid-time retry never activate. Compare the tagged observable (timestamp/offset for next, `<1s` lattice result for previous), not a spurious previous `fold=1` attribute where the actual offsets and instants agree.
5. **Equivalent rejection.** In this scan the library exception is caught without persisting or comparing its message. A positively proved same-type parser rejection may therefore follow the tagged caught-error branch, independent of zone: for example a canonical five-field expression with exactly one bare negative-decimal field or exactly one ascending in-range `a-b/0`/`*/0`, with the other four simple valid fields. Old ordinary `range` and the new explicit zero check both raise `CroniterBadCronError` on that subset. This is a separate no-schedule-result branch, not permission to accept that syntax or copy error text into a job. Do not generalize to wrapping/equal-range zero steps, precedence-dependent malformed forms, or unsatisfiable calendar searches. Any other unexpected rejection, mismatched start, unproved branch or unavailable zone rule: J24.

**Scoped diagnostic J24:** “Cron schedule left untouched: <job ID or stable row location>.” Do not include expressions, timestamps, exception or payload. This is a compatibility hold, not damage or the separate J11 historical mismatch notice.

**Long jump.** A scan held by J24 is not a replay receipt. A later old-pin target can repair the row only if its own proof and ordinary gates pass at its own clock. At 0.22.6+ a missing eligible recurrence may be recovered, but the recomputed `next_run_at`, generated `id` or writer `updated_at` can differ; a persisted `state:'scheduled'` transition from missing-slot recovery is not guaranteed once a slot exists. An early offset repair need not recur after its due-instant/future-wall window or on a job with a valid pin. A later exact lattice can already accept the preserved instant, or a quota/retry/manual/completion branch can preclude the earlier rewrite. Do not mark an old hold as resolved solely because the later pin is exact (`v0.22.5:cron/jobs.py:2942–2966,2996–3018,3060–3095`; `v1.0.2` same path `:2957–2981,3083–3111,3195–3230`).

Call witnesses: `v2026.8.13:cron/jobs.py:803–815,856–877,3006–3014`; `v2026.9.14` same path `:952–963,1025–1033,1139–1157,3230–3236`; `v0.22.5` `:1026–1037,1099–1107,1214–1232,3319–3338`; `v1.0.2` `:1050–1061,1123–1131,1246–1266`. The library-version proof does not choose IANA data: require the actual tagged effective zone rules (host TZPATH then installed fallback; lock 2025.3) as before. See [ENGINE-GAPS §21](ENGINE-GAPS.md#21--iana-timezone-data--needs-dependency).

### jobs-missing-next-slot

**Inputs (J10).** Installation data: raw and normalized jobs, occurrence rows, scoped timezone configuration and persisted pins. Release constants: schedule semantics. Machine facts: clock and zone. `v1.0.2:cron/jobs.py:2955` · `v1.0.2:cron/jobs.py:3012` · `v1.0.2:cron/jobs.py:3076` · `v1.0.2:cron/jobs.py:1198`. `v1.0.2:hermes_time.py:87-127` · `v1.0.2:hermes_time.py:150-170` · `v1.0.2:cron/jobs.py:2871` · `v1.0.2:cron/jobs.py:3272`.

1. Use the following clock contract. Load one raw job set; carry actual changed fields through the same save. Use the TO schedule wrapper with the approved pinned croniter library and the compatibility gate above. Never invoke Hermes or send a job. Test missing next on valid enabled recurrence versus paused, manual, and invalid expression. Only eligible next is synthesized; exact changes in offset and expression fixtures below. Read the persisted scoped HERMES_TIMEZONE where allowed, not another served home’s environment, then the effective timezone string, then the system-local fallback. Use target ZoneInfo and datetime conversion, preserving target handling of invalid zones, folds, gaps and offsets. Capture one aware scan time, not one per job. A parseable offset is not evidence of a past configured zone. Use actual local rules at conversion, never the zone of a different staging computer. Suppress the environment bridge under multiplexing. `v1.0.2:hermes_time.py:87-170`. For jobs keep the same raw and normalized record; enabled and pause authority before time repairs, completed/error and exact manual/completed-occurrence exceptions per variant; first matching raw ID for writeback. Save changed jobs only as the target jobs writer, preserving unrelated rows, with updated_at from its clock. No simulated execution. `v1.0.2:cron/jobs.py:2871-2955`, `v1.0.2:cron/jobs.py:3272`.

Leave noncomputable slots unchanged; distinguish the J24 scoped diagnostic from the J11 historical mismatch notice.

`cron/jobs.json`, ticker. Needed: eligible enabled nonpaused row with falsey/missing next slot, no preceding receipt branch, a computable result under TO's rules. No scan of live work to generate missed executions.

|First|Last|Behaviour / first source|
|---|---|---|
|F|0.20.0|Recover original eligible one-shot or compute recurring. `v2026.8.3:J:708-736,2315-2354`.|
|0.20.1|0.20.5|Skip half-pauses first. `v2026.8.13:J:2756-2786,2809-2852`.|
|0.20.6|0.20.6|Terminal exclusion. `v2026.8.27:J:3451-3455,3506-3549`.|
|0.21.0|0.21.2|Recurring-error exception; write next, not state. `v2026.8.31:J:3793-3798,3850-3887`.|
|0.21.3|0.21.4|Pending-slot precedence, new C. `v2026.9.14:J:1100-1157,2869-2889,3135-3140`.|
|0.21.5|0.21.5|Once grace test uses elapsed UTC seconds, not same-zone wall subtraction. `v2026.9.24:J:858-919,2870-2890`.|
|0.21.6|0.22.5|On successful missing-slot recovery of recurring `state:error`, also persist `state:'scheduled'`. `v0.21.6:J:2966-2995`.|
|0.22.6|Z|Pin-aware C; offsetless one-shot `run_at` interpreted in its valid pin, otherwise system local; return original string. `v0.22.6:J:2952-2981`, `v0.22.6:cron/jobs_time.py:163-178`.|

1. For `once` require no truthy `last_run_at`, truthy parseable `schedule.run_at`, and `now-run_at ≤ 120s` (future qualifies; latest UTC elapsed). Return original value unchanged, including offset spelling. Else only `interval`/`cron` use C(schedule, **scan.now**, not last_run_at). Write selected `next_run_at` to first matching raw row, with state change only in the specified span. If impossible, no next key is written by this branch, no `state:error` synthesized; owe unavailable context. 2. Freeze UTC at 12:00: interval 5 → 12:05+00:00; `once` at 11:58 qualifies, 11:57:59 doesn't; nonempty `last_run_at` blocks even future once. Exercise terminal and paused controls, 0.21.3 DST arithmetic, 0.21.5 fold, 0.21.6 state, 0.22.6 pin. Absorbs `0.21.2__0.21.3.md:L68`, `0.21.4__0.21.5.md:L76,L178`, `0.22.5__0.22.6.files.md:L69`.

### jobs-offset-reanchor

**Inputs (J11).** Installation data: J10 inputs, raw timestamps and pins. Release constants: older guards. Machine facts: now. Unavailable: past clock or override. `v0.22.6:cron/jobs.py:3009` · `v1.0.2:cron/jobs.py:3012` · `v1.0.2:cron/jobs.py:3076` · `v0.22.5:cron/jobs.py:2996`. `v2026.8.3:cron/jobs.py:2356-2400` · `v2026.8.27:cron/jobs.py:3646-3679` · `v2026.9.7:cron/jobs.py:2932-2960` · `v1.0.2:hermes_time.py:87-127` · `v1.0.2:hermes_time.py:167-170`.

1. Apply the historical offset and lattice gates while carried, including a pinned candidate before 0.22.6. Cannot infer a previous process’s override or former now. Use actual now; no clock rollback, fake occurrence or catch-up. Test identical future-wall due slot immediately before and at pin protection; latter skips the offset repair. Keep old proof on unresolved historical branches.

Preserve undecidable rows and their dependent proof. Report `cron-historical-slot` only under PASSES.md §4.

**Inputs (J10).** Use the installation data, release constants, machine facts and tagged readers specified under `jobs-missing-next-slot` above. Apply this gate in the same traversal, not a second invocation.

Leave noncomputable slots unchanged; distinguish the J24 scoped diagnostic from the J11 historical mismatch notice.

Left for Hermes (J03): Preserve `pending_slot`, occurrence identity and claims. Do not consume simulated results or treat NULL as completion. Tick checks completions, restores unclaimed slots before selection and handles dead workers and uncertain deliveries.

`cron/jobs.json`, ticker after missing-slot repair. Needed: eligible `cron` row, absolute stored instant reached, **aware** stored offset differs from `now` offset, and original naive wall date+time still *greater* than `now`'s wall clock. Extra guards below. Requires successful C.

|First|Last|Behaviour / first source|
|---|---|---|
|F|0.20.0|Recompute from current time if due instant but future wall time. `v2026.8.3:J:2355-2400`.|
|0.20.1|0.20.5|Pause authority first. `v2026.8.13:J:2756-2786,2850-2891`.|
|0.20.6|0.20.6|Terminal gate. `v2026.8.27:J:3451,3550-3587`.|
|0.21.0|0.21.0|Admit recurring error; skip manual where `manual_run_at==next_run_at` **as stored strings**. `v2026.8.31:J:3891-3936`.|
|0.21.1|0.21.2|Exact completed-occurrence branch before offset test. `v2026.9.7:J:2932-2946`.|
|0.21.3|0.21.3|New C and pending-slot precedence. `v2026.9.14:J:2919-2941,3135-3156`.|
|0.21.4|0.21.4|Impossible early completion no longer shadows repair. `v2026.9.21:cron/occurrences.py:21-45`.|
|0.21.5|0.22.5|Compare UTC instants (fold-safe); wall test remains naive. `v2026.9.24:J:2920-2942`.|
|0.22.6|Z|Skip jobs with valid pinned zone entirely. `v0.22.6:J:3009-3032,3198-3224`.|

1. Apply shared gates; compare source raw `utcoffset()` and walls, not normalized wall time for the future test. On nonempty recomputation save `next_run_at` and skip that tick. Legitimate DST boundary can satisfy these guards and skip a slot; copy TO rather than invent a catch-up. 2. On same calendar day now `14:00+02:00`, stored `21:00+10:00`, expr `0 21 * * *`, authoritative current zone fixed at +02 → `21:00+02:00`; equal offsets/no future wall/naive source/manual exact match in protected releases/pinned after 0.22.6 → unchanged. No timezone-migration log for this repair. Absorbs `0.20.0__0.20.1.files.md:L108`, `0.21.4__0.21.5.md:L76,L179`, `1.0.1__1.0.2.md:L279`.

### jobs-expression-reanchor

**Inputs (J11).** Use the installation data, release constants, machine facts and tagged readers specified under `jobs-offset-reanchor` above. Apply this gate in the same traversal, not a second invocation.

Preserve undecidable rows and their dependent proof. Report `cron-historical-slot` only under PASSES.md §4.

**Inputs (J10).** Use the installation data, release constants, machine facts and tagged readers specified under `jobs-missing-next-slot` above. Apply this gate in the same traversal, not a second invocation.

Leave noncomputable slots unchanged; distinguish the J24 scoped diagnostic from the J11 historical mismatch notice.

Left for Hermes (J03): Preserve `pending_slot`, occurrence identity and claims. Do not consume simulated results or treat NULL as completion. Tick checks completions, restores unclaimed slots before selection and handles dead workers and uncertain deliveries.

`cron/jobs.json`, ticker **after** offset repair. Needed: eligible due `cron` instant no longer on current expression, not an authorized exception, with computable C. Never use on a settled future slot.

|First|Last|Behaviour / first source|
|---|---|---|
|0.20.6|0.20.6|All mismatches of normalized due instant, except terminal jobs. `v2026.8.27:J:1069-1102,3645-3679`.|
|0.21.0|0.21.0|Exempt string-exact manual run; allow recurring error. `v2026.8.31:J:3891-3900,4003-4022`.|
|0.21.1|0.21.2|Differentiate offset migration from edit; completed-occurrence branch first. `v2026.9.7:J:2801-2837,2932-2960`.|
|0.21.3|0.21.3|New C/pending-slot precedence. `v2026.9.14:J:2980-3008,3135-3165`.|
|0.21.4|0.21.4|Ignore impossible completion as above. `v2026.9.21:cron/occurrences.py:21-45`.|
|0.21.5|0.21.5|UTC due comparison. `v2026.9.24:J:3157-3168`.|
|0.21.6|0.22.5|Do not reanchor intentionally parked quota recovery or unreachable retry at exact slot + same expr. `v0.21.6:J:3084-3123`.|
|0.22.6|Z|Normalize into job's pinned zone where valid, new croniter pin. `v0.22.6:J:3073-3114,3190-3235`.|

1. Determine lattice match by `prev=croniter(str(expr),dt+1s).get_prev(datetime)`, `abs((prev-dt).total_seconds())<1`; can't check (missing expr/croniter, exception) → **match**, no rewrite. Normalized matches → leave. If normalization shifted naive wall time **and raw time itself matches**, leave for one live catch-up from 0.21.1; do not append `timezone_migration_catchups.jsonl`. Otherwise if quota/retry guards apply, leave parked even though off-lattice (`quota_hold_until==next_run` and `quota_hold_cron_expr==expr`, or `unreachable_retry.at==next_run` and `.expr==expr`; `v1.0.2:J:1108-1164,3076-3112`, `v1.0.2:cron/quota_hold.py:is_recovery_fire`, `v1.0.2:cron/unreachable_retry.py:is_retry_fire`). Else recompute C, set first raw row's `next_run_at` iff nonempty. No synthetic fire/claims.
2. Fixture at 11:00 UTC, expr `0 9 * * *`, stored today 10:00 UTC → tomorrow 09:00 UTC; matching manual string blocks from 0.21.0. Expr `0 4 * * *`, stock `04:00+00`, current Brussels (06:00 local), now later: old guard skips to tomorrow, new classifier leaves current slot; matching quota/retry fingerprint survives from 0.21.6, edited expression does not inherit exemption. Absorbs `0.20.6__0.21.0.files.md:L47,L53`, `0.21.0__0.21.1.files.md:L54,L63`, `0.21.2__0.21.3.md:L68`.

### jobs-pause-legacy-bot-routines

Damaged input (J14): the release handles “Malformed jobs.json” as follows: Final load retries strict=False, flattens jobs maps (id or key), wraps bare lists, replaces invalid nested jobs with [], drops nondicts, clamps invalid repeat.completed to nonnegative int or zero. Invalid top scalar, unreadable or failed retry raises. See `v1.0.2:cron/jobs.py:1374–1473`; the tool applies the target rule: Use target loader only, save repaired objects under jobs writer with replace only for unmergeable and failed peek. Keep preimage. Never save after hard failure, including nested settlement. Successful repair leaves no hold; held back: datum only on unresolved input (Jobs document on failure).

Damaged input (J12): the release handles exact IDs by selecting the first matching row (name ambiguity is a different branch), and each backend failure is swallowed by the pane for that candidate only; accepted duplicate requests re-pause the same first hit, even if it is already paused, refreshing `paused_at` and clearing ordinary `paused_reason`. See `v1.0.2:cron/jobs.py:1942–1957,2148–2172` and `v2026.8.16.2:apps/desktop/src/plugins/hermes-bots/plugin.js:5248–5291,5843`; `v0.22.0:apps/desktop/src/plugins/hermes-bots/cron.tsx:105–151,174–191,1218`; `v1.0.2:apps/desktop/src/plugins/hermes-bots/cron.tsx:105–151,174–191,1203–1218`, `routing.ts:244–281`. The tool applies the target rule: This is release behaviour only. Do not send a request, pause a job, or issue a J12 diagnostic in this no-write pass.

`cron/jobs.json`: Class (b), no offline write. Only a mounted Desktop Routines pane requests the owner-scoped list and sends qualifying pause requests. Scheduler startup never sends them; no persisted data proves a request or its owner. `v2026.8.16.2:apps/desktop/src/plugins/hermes-bots/plugin.js:5248–5291,5843`; `v0.22.0:apps/desktop/src/plugins/hermes-bots/cron.tsx:105–151,174–191,1218`; `v1.0.2:apps/desktop/src/plugins/hermes-bots/cron.tsx:105–151,174–191,1203–1218`, `routing.ts:244–281`.

Left for Hermes (J12): The request remains available through 1.0.2 for stored legacy Bot candidates which pass the live list projection and backend gates below. From 1.0.0 the pause wrapper rejects normalized terminal `completed`/`error` except recoverable recurring `error` (`v1.0.0:cron/jobs.py:2148–2172`); final due selection and claim still test the raw state, so an otherwise eligible due row with padded `completed` can fire but cannot be paused from Desktop (`v1.0.2:cron/jobs.py:508–529,543–577,1942–1957,2148–2172,2742–2747,3272–3301`). No notice: a padded terminal label is damaged input, not a shape written by a release.

**Release behaviour only, not a tool write:**

|First|Last|Behaviour / first source|
|---|---|---|
|0.20.3|0.20.5|Bot-tag + old prompt, pause via ordinary update. `v2026.8.16.2:apps/desktop/src/plugins/hermes-bots/plugin.js:5225-5291`, `v2026.8.16.2:J:2196-2209`.|
|0.20.6|0.20.6|Backend terminal-activation guard rejects rewriting `completed/error` to paused. `v2026.8.27:J:2270-2278`.|
|0.21.0|0.21.2|Recurring-error exception; JS moved to TSX. `v2026.8.31:J:2584-2596`, `v2026.8.31:apps/desktop/src/plugins/hermes-bots/cron.tsx` (`loadRoutines`).|
|0.21.3|0.23.6|Pause also clears `pending_slot` via lifecycle update; genuine terminal pause still refused. `v2026.9.14:J` (`update_job`, search `updated.pop("pending_slot"`).|
|1.0.0|Z|The terminal-state guard is explicit in the pause itself (normalised state). `v1.0.0:J:2148-2172`, `v1.0.2:J:2135-2145,2148-2172`.|

1. List including disabled for owning home. Name matches JS `/^\[bot:([a-z0-9][a-z0-9_-]*)\]\s*/i`; list response's string `prompt_preview` else `prompt` starts exactly `You are running the scheduled routine "`. No leading space. Do not prefer an untrusted on-disk display preview or filter by approximate name. JS boolean test is not `0 == false`. Project raw state through TO (`v2026.8.16.2:J:479-561,585-603,2054-2064`, `v2026.8.16.2:tools/cronjob_tools.py:620-647,1329-1352`; final UI `v1.0.2:apps/desktop/src/plugins/hermes-bots/cron.tsx:75-148`). Resolve ID as TO; an exact ID selects the first hit. Unresolvable or ambiguous names, remote owner or no authoritative home do not authorize a pause or global matching.
2. Merge only `enabled:false,state:'paused',paused_at:now.isoformat(),paused_reason:null` and backend's skill normalization: if `skills is None`, use truthy `skill` singleton else []; strings singleton, otherwise iterable; trim `str(item or '')`, drop empty and later duplicates, set `skills` list and `skill` to first or null. Preserve schedule/prompt/other state except documented pending-slot removal. W. Never write optimistic UI state for a rejected pause. Fixture matched `[bot:qa] Audit`, old prompt prefix, `skills:[' a ','a']` → paused, skills `['a']`, skill `'a'`; ordinary name, `[bot-mode:routine:v2]` prompt or already disabled → unchanged. Terminal and pending-slot fixtures separate variants. Absorbs `0.20.2__0.20.3.md:L60,L162`.

### jobs-scrub-retained-errors

Left for Hermes (J13): When a live-only exact-value mask source is configured for the profile (vault, external source, plugin or MCP server), leave the entire jobs document untouched by this pass, including deterministic-only changes. Otherwise apply the deterministic target scrub. The next ordinary run-outcome save scrubs both retained details across idle siblings with the live policy; startup/list do not. Never expose retained details.

`cron/jobs.json`, progressive, on a run-outcome save (not every generic save). Needed: existing object `last_failure` or `last_fire_error` with truthy `detail` for which TO's bounded, forced sanitizer returns a different stored value. Include **idle sibling rows**. Do not run any job or mint an error to reach the trigger.

|First|Last|Behaviour / first source|
|---|---|---|
|0.23.2|0.23.5|Both retained stamps across all jobs; forced secret and URL-credential redaction, 2,000 chars. `v0.23.2:J:2522-2525`, `v0.23.2:cron/jobs_error_text.py:9-40`, `v0.23.2:agent/redact.py:1528ff`.|
|0.23.6|0.23.6|Same caller, changed reachable redactor: field dumps, segmented tokens, CLI flag contexts and credential-reference exceptions. `v0.23.6:agent/redact.py:1459ff`; `git diff v0.23.5 v0.23.6 -- agent/redact.py agent/redaction`.|
|1.0.0|Z|Also numeric credential fields/diagnostics and generic sk- context rules. `v1.0.0:agent/redact.py:1483ff`; `git diff v0.23.6 v1.0.0 -- agent/redact.py agent/redaction`.|

1. In order for both stamps, if dict and truthy detail, convert to string; call target equivalent of `redact_sensitive_text(text,force=True,redact_url_credentials=True)`; return first 2000 characters. If redactor actually raises, fixed `[REDACTED - redaction failed]`; absence of offline external context is **not** an exception in Hermes and does not authorize that substitution. Run W once with a fresh tagged `updated_at` if scrubbed content differs; do not save identical content just for a timestamp. This does not scrub every historical `last_error`, notebook, output, or executions DB error; new error-write sanitation is not a retroactive UPDATE. No raw detail in reports.
2. Fixtures: idle record with `{detail:'x' repeated 2001}` → 2000 x, fresh envelope timestamp, job outcome time and status untouched; falsey `0`/empty string untouched; truthy integer `7` → string `'7'`; authentic URL password removed according to tag policy. Compare against exact target redactor, not a regex masking whole messages. No restoration of text already redacted. With a configured live-only mask source, leave the whole document for the ordinary save (J13); never read ambient secrets or emit a notice. Absorbs `0.23.4__0.23.5.md:L165`, `1.0.1__1.0.2.md:L280`.

### suggestions-list-envelope

Damaged input (J20): the release handles mixed suggestion arrays according to the particular request and row order: an exact-ID dismissal or status update can reach its row before the non-object and save the entire array with that item retained, but a `.get` on junk before the hit raises (a full pending-index scan can hit junk even later). See `v2026.8.13:cron/suggestions.py:180–220`, `v0.22.0:cron/suggestions.py:132–164`, `v1.0.2:cron/suggestions.py:132–164`; the tool applies the target rule: Leave the file byte-untouched if a bare array or an envelope’s `suggestions` array contains a non-object. Report scoped J20 damage, not a §4 notice. Do not invent a request or choose one positional result as the offline reference.

`cron/suggestions.json`, progressive (save following feature mutation, **not** eager on list). Needed: parseable top-level list of objects. Until a save, the reader just returns `{'suggestions':data}` in memory. Catalogue the representation the writer would use. The tool does not write it without a separate tagged persisted conversion: `_load_raw` is RAM-only and a request must cause `_save_raw`. Never fabricate accept/dismiss/create.

|First|Last|Behaviour / first source|
|---|---|---|
|F|0.21.2|UTF-8 reader; `json.dump(...,indent=2)` default ASCII. `v2026.8.3:S:76-105`.|
|0.21.3|0.21.5|Use `atomic_json_write`, UTF-8 unescaped except surrogate fallback. `v2026.9.14:S` (`_save_raw`), `v2026.9.14:utils.py:282-314`.|
|0.21.6|Z|Reader accepts leading BOM. `v0.21.6:S` (`_load_raw`); `v1.0.2:S:55-77`.|

1. On a real mutation save of an all-object array, preserve every unaffected item and order, write `{suggestions:array,updated_at:now.isoformat()}`. Dict with list already canonical; missing, malformed, or other shape reads as empty, **not** permission to discard unreadable material. 2. Fixture `[{'title':'é'}]` → object, including nonempty original array; `[]` → object with empty list. BOM array not read on earliest spans. No classification of items, expiry or accepted job creation. Clock as W; no stronger era marker. Absorbs: not indexed; `v1.0.2:S:55-82,128,156,201`.

## 4. Order within the area

One topological order (independent surfaces have no universal wall-clock ordering):

1. **Open E:** `executions-widen-status` (on existing only), `executions-declared-schema` (base CREATE and indexes/independent I as described), `executions-handoff-columns`, `executions-delivery-outcome`, `executions-occurrence-column`, `executions-progress-column`. Internally do not issue occurrence index CREATE before its column exists; execute the declarative initializer's prerequisites on a new table, and delegate its column/partial-index tail to named steps on existing tables. On a missing base table CREATE inherently precedes widen's no-op. On an existing table rebuild destroys old indexes: declared-index creation must follow it. Incident initializer doesn't call E initializer or vice versa. Latest statement order is `v1.0.2:E:72-112`, `v1.0.2:I:74-105`.
2. **Open D and N:** `deliveries-widen-status`, `delivery-tombstones-widen-status`, `deliveries-declared-schema`, `notepad-declared-schema`. See `v1.0.2:D:89-136`, `v1.0.2:N:45-61`. Older targets omit not-yet-introduced pieces.
3. **Ticker housekeeping** `cron-mail-disposition` then `cron-mail-settle-suppression` per newly suppressed file from 1.0.0, **every jobs load** `jobs-container`, `jobs-repeat-completed`; **ticker pre-scan** `jobs-legacy-id`, `jobs-schedule-object`, `jobs-invalid-run-times`; **per eligible job** `jobs-honor-pause`, `jobs-missing-next-slot`, `jobs-offset-reanchor`, `jobs-expression-reanchor`. Earlier scan normalized some fields on a deep copy and raw list separately; same stored result. A previous branch returning early excludes all later branches. `v1.0.2:cron/scheduler_tick.py:83-97`, `v1.0.2:J:3180-3236,3273-3310`.
4. **Live, no-write offline:** Desktop list `jobs-pause-legacy-bot-routines`; **progressive writes** `jobs-scrub-retained-errors`, `suggestions-list-envelope`. Reuse normalized input, not another live scan. The table order does not imply a plugin, notifier, model or scheduler should be started.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|cron-mail-disposition|config warning policy of target home, existence of its S|After target configuration and required state opens, test actual existence. Never create S solely to resolve mail. Execution-outcome columns before recording any proven outcome. `v1.0.2:cron/bot_chat_legacy.py:87–115`; `v1.0.2:gateway/warning_notifications.py:95`; `v1.0.0:cron/bot_chat_legacy.py:138–162`.|

## 5. Membership table

|Routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|executions-widen-status|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|executions-declared-schema|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.6|0.20.6|0.21.1|0.21.2|0.21.2|0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|executions-handoff-columns||||||||0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|
|executions-delivery-outcome|||||||||0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|
|executions-occurrence-column||||||||0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|
|executions-progress-column|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|deliveries-widen-status|||||||||||0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|delivery-tombstones-widen-status|||||||||||0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|deliveries-declared-schema||||||||0.21.1|0.21.1|0.21.1|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|notepad-declared-schema|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|
|cron-mail-disposition|||||||||||0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|1.0.0|1.0.0|1.0.0|
|cron-mail-settle-suppression||||||||||||||||||||||||||||||1.0.0|1.0.0|1.0.0|
|jobs-container|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|jobs-repeat-completed|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|jobs-legacy-id|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|jobs-schedule-object|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|jobs-invalid-run-times|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|
|jobs-honor-pause|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.6|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|
|jobs-missing-next-slot|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.6|0.21.0|0.21.0|0.21.0|0.21.3|0.21.3|0.21.5|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|jobs-offset-reanchor|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.6|0.21.0|0.21.1|0.21.1|0.21.3|0.21.4|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|jobs-expression-reanchor||||||0.20.6|0.21.0|0.21.1|0.21.1|0.21.3|0.21.4|0.21.5|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|jobs-pause-legacy-bot-routines|||0.20.3|0.20.3|0.20.3|0.20.6|0.21.0|0.21.0|0.21.0|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|1.0.0|1.0.0|1.0.0|
|jobs-scrub-retained-errors|||||||||||||||||||||||||0.23.2|0.23.2|0.23.2|0.23.2|0.23.6|1.0.0|1.0.0|1.0.0|
|suggestions-list-envelope|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.3|0.21.3|0.21.3|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|

**Carried-spec concordance.** These are additional `absorbs` references for the like-named DB/loader/ticker cards (ranges include independent adjacent steps, not incorporation of those other areas):

* `0.20.0__0.20.1.files.md:L103-L108`; `0.20.0__0.20.1.stores.md:L106`; `0.20.1__0.20.2.files.md:L96-L101`; `0.20.1__0.20.2.stores.md:L113-L114`; `0.20.2__0.20.3.md:L139-L140,L153-L162`; `0.20.3__0.20.4.md:L146-L147,L160-L165`; `0.20.4__0.20.5.md:L110-L111,L124-L129`.
* `0.20.5__0.20.6.files.md:L60,L98-L102`; `0.20.5__0.20.6.stores.md:L111-L113`; `0.20.6__0.21.0.files.md:L94-L95`; `0.20.6__0.21.0.stores.md:L159-L161`; `0.21.0__0.21.1.otherstores.md:L117-L123`; `0.21.0__0.21.1.files.md:L54,L63`; `0.21.1__0.21.2.md:L101,L171-L174,L194-L195`; `0.21.2__0.21.3.md:L152-L155,L171-L172`; `0.21.3__0.21.4.files.md:L52,L102-L103`; `0.21.3__0.21.4.stores.md:L55,L77`.
* `0.21.4__0.21.5.md:L155-L158,L176-L179`; `0.21.5__0.21.6.files.md:L135-L136`; `0.21.5__0.21.6.stores.md:L137-L142`; `0.21.6__0.21.7.md:L116-L119,L135-L136`; `0.21.7__0.22.0.md:L133-L136,L153-L154`; `0.22.0__0.22.2.md:L141`; `0.22.2__0.22.1.files.md:L87,L95,L127`; `0.22.2__0.22.1.stores.md:L126,L133`; `0.22.1__0.22.3.files.md:L70`; `0.22.1__0.22.3.stores.md:L135`; `0.22.3__0.22.4.md:L186`; `0.22.4__0.22.5.md:L150`; `0.22.5__0.22.6.files.md:L69`; `0.22.5__0.22.6.stores.md:L137`.
* `0.23.4__0.23.5.md:L144-L147,L162-L165`; `0.23.5__0.23.6.files.md:L128-L131`; `0.23.5__0.23.6.stores.md:L151-L154`; `0.23.6__1.0.0.files.md:L113-L115`; `0.23.6__1.0.0.stores.md:L164-L168`; `1.0.0__1.0.1.files.md:L122-L123`; `1.0.1__1.0.2.md:L225-L231,L277-L280`. A spec's omission is not a gap in the membership table.

## 6. Left to Hermes

Acceptance column is for the oldest shape that can reach 1.0.2 after §3, and whether deferral blocks conversion or ordinary startup. A live action being delayed is not a schema failure.

|Verdict|Class, work and last-release evidence|Acceptance / consequence|
|---|---|---|
|leave|In-flight scheduling: tick/admission/claim, renew, heartbeat, dispatch, retry, fast-forward, rearm stale `last_status=error` to an earlier legal cron slot/now for interval. `v1.0.2:J:989-1032,3037-3073,3179-3272`; stale-error recovery introduced 0.20.3 (`v2026.8.16.2:J`, `_job_is_stale_error_recurring`).|Yes; optional stamps and empty claims accepted. No change until real scheduling. Don't misclassify this live retry as repair of missing **representation**.|
|leave|Missed slots/catch-up: count/coalesce, record missed execution/provisionally advance, preserve late dispatch, emit `catch_up_occurrences`, `persisted_error_recoveries.jsonl`, `timezone_migration_catchups.jsonl`, release/cancel/hold diagnostics. `v1.0.2:cron/missed_runs.py:25-41,78-159`, `v1.0.2:J:1073-1104,1172-1188,3250-3272`.|Yes. No per-job migration fills `catch_up`, `grace_minutes` or `timezone`. Non-bool catch-up falls through to once=false, valid explicit grace=skip beyond grace, else global flag (default true unless literally false). Read fallback writes **no** key. On an explicit schedule knob edit only, blank/inherited zone and null grace can be dropped, zero grace retained; create omits unset keys, `catch_up:null` in update may remain null. `v1.0.2:J:1908-1920,2008-2015,2115-2135`, `cron/jobs_time.py:148-161`, `cron/jobs_tristate.py:8-14`. Never increment counters offline.|
|leave|In-flight reconciliation: `pending_slot` restoration / completed occurrence dedup, dead worker adoption, one-shot dispatch budget, ambiguous executions, admissions, external-worker files and delivery queue recovery. `v1.0.2:cron/occurrences.py:20-52,98-124`, `v1.0.2:J:3114-3219`, `v1.0.2:E:168-225`, `v1.0.2:D:154-162`, `v1.0.2:cron/scheduler_tick.py:83-97`.|Yes: old NULL scheduled identity is not proof of completion; NULL progress falls back to claim age. No surface needs a fake claim, PID check, handoff ACK or run before schema conversion. Spec: `0.22.3__0.22.4.md:L194`, `0.22.5__0.22.6.stores.md:L102`.|
|leave|Retention/live outcome: trim terminal executions/deliveries, create tombstones, incident open/ack/alert/close, prune terminal jobs, save/prune outputs; notepad CRUD. `v1.0.2:D:55-74,165-199`, `v1.0.2:E:33-41`, `v1.0.2:I:74-105`, `v1.0.2:N:45ff`, `v1.0.2:J:3278-3287,3323-3367`.|Yes; first-open schemas supplied. Nullable incident alert time is not a command to notify. Leave notes, receipt statuses and output history alone. Spec: `0.22.5__0.22.6.stores.md:L102`.|
|leave|Derived data/operator opt-in: monitor hashes/probe output, scripts and provider preflight, suggestion acceptance/expiry, backup/restore with routines paused, edit/resume/pin, user-defined schedule updates; no blanket conversion of projected `skill`, `skills`, display, nullable fields. `v1.0.2:J:460-466,1985-2011,2027-2146`, `v1.0.2:S:83-156`, `v1.0.2:hermes_cli/backup_keep_host.py:750-792`, `v2026.8.3:J:438-454`.|Yes; old shapes can be read without fabricated user actions. No real script, subprocess, network monitor or backup restoration. Unknown current projection doesn't authorize writing defaults.|
|leave|Retired live bookkeeping: drift-guard alert dedup. In 0.20.1–0.21.1 set `drift_alerted` on actual guard skip, pop on successful run. `git diff v2026.9.7 v2026.9.11 -- cron/jobs.py cron/scheduler.py`. At 0.21.2 the mark/clear and guard are retired, **no sweep**. `preflight_alerted` is independent. See `cron-drift-alert`.|No former guard at 1.0.2, but existing unknown `drift_alerted` is harmless and preserved by W. No outstanding alert action to reproduce; removing it retroactively would differ from Hermes. Config key retirement belongs to config.|
|leave|Routing behaviour change, not stored conversion. Floor: for each unpinned axis capture resolved model/provider at **creation** (null on failure, pinned axis or no-agent); at fire drift guard compares live route if enabled, missing snapshot supplies no evidence (`v2026.8.3:J:1138-1233`, `v2026.8.3:cron/scheduler.py:3390-3428`). 0.21.2–0.21.3 route by explicit job > fleet override > creation snapshot > default; explicit resnapshot can rewrite keys, even null when resolution fails. At 0.21.4 snapshot routing/resnap removed; new unpinned jobs follow current defaults, prior snapshots neither deleted nor promoted. `v2026.9.14:cron/scheduler.py:1356ff`, `v2026.9.14:J:2042-2111`, `v2026.9.21:cron/scheduler.py:1561ff`; `0.21.3__0.21.4.files.md:L52`. See `cron-routing-snapshot`.|1.0.2 accepts old fields, ignores them. No conversion breaks, but real future route can differ. Never insert an explicit pin, synthesize old defaults or run opt-in resnapshot on the user's behalf.|
|pull in|Old CLI Bot Chat lane retired; keep deterministic disposition as **`cron-mail-disposition`**. `v0.22.2:cron/bot_chat_delivery.py:98-145` → `v0.22.1:B:35-100`; final `v1.0.2:B:87-162`.|Yes for queued and claimed legacy records; old CLI turn must not replay. Leaving malformed or provably suppressed mail queued would misstate durable status even with owner stopped.|
|pull in · J15|The offline suppression event belongs to `cron-mail-settle-suppression` from 1.0.0. See `v1.0.0:cron/bot_chat_legacy.py:138–162`. See `cron-missing-outcome`.|Do not repeat a settled disposition. Real sends remain separate.|
|leave|Live owner/network: hand off valid queued mail exactly once by original delivery ID, settle from real receipt. `v1.0.2:B:116-135,138-162`, `v1.0.2:cron/delivery_outcome.py:260-284`. See `cron-claimed-delivery`.|Yes: absent/discovery-uncertain owner → still queued, uncertain claimed never resent. No schema blocker. No invented transferred status, model turn or error. Spec: `0.22.3__0.22.4.md:L194`, `0.22.5__0.22.6.stores.md:L102`.|
|leave|Unknown installation context for otherwise locally convertible jobs: prior launch override, managed warning policy, remote target, external redaction patterns, malformed data Hermes retries. `v1.0.2:J:865-876,1235-1264,1458-1475`, `v1.0.2:B:98-121`, `v1.0.2:cron/jobs_error_text.py:12-29`. See `cron-historical-slot`.|The final reader still makes the same decisions given real inputs. An unrepairable jobs file can block that home's scheduler; preserve and identify, don't silently certify. No raw error detail in notices.|

The only user-facing notices for this area are `cron-drift-alert`, `cron-routing-snapshot`, `cron-claimed-delivery`, `cron-missing-outcome`, `cron-historical-slot` (PASSES.md §4). Apply the listed predicates, not mere file presence.

## 7. Capabilities and engine gaps

* SQLite needs ordinary ALTER ADD COLUMN, transactional table rename/copy/drop, SAVEPOINT, `sqlite_schema`, table_info, partial descending indexes; **no** JSON1, FTS5, trigram, `writable_schema` or per-store version ladder here. Initialize/checkpoint staged copies using engine; select target WAL/rollback journal policy (FULL sync on execution/incident/queue; notepad uses regular default). `v1.0.2:E:56-69`, `v1.0.2:D:139-151`, `v1.0.2:N:36-46`, `v1.0.2:hermes_cli/sqlite_util.py:18-89`. No queue write side effects during probes.
* `HomeView` handles globbing, bytes/text and per-home DB staging. API has no supported mapping from an absolute `record.home` (including symlinks, relocation, different host drive) to a HomeView **or back to the exact resolved path required in the missing-target error**. Need coordinator-provided mapping or owe; do not probe arbitrary filesystem paths. `Step.datum` is one fixed path, not per-file levels in a glob nor atomic cross-datum receipt settlement. For families use home enumeration, per-file checks; expose family evidence/multi-datum reconciliation if needed. `engine/api.py:28-76,136-190`.
* Use only croniter 6.2.4 with the certified gate above through 0.22.5. Still need effective IANA data, injectable clock, and a way to identify the conversion-time local zone and effective profile zone. No such input in StepContext. Ordinary write timestamps too are emitted by Hermes in configured/local time; distinguish an equivalent aware instant allowed by coordinator from a guessed wall clock used for scheduling. No new history that implies a job ran. Test numeric folds/UTC instant, raw manual string comparisons, occurrence identity and independent save timestamps, not today's timezone.
* `needed` must be read-only; `ctx.owe` only on apply. Owed-only unresolved rows need `Notice.applies` even if *no* determinate row makes a step needed. For duplicate job IDs scan persistence targets first matching raw row: ambiguous rows may never converge; report rather than generate different IDs. Unknown CHECK text/auxiliary schema should stop before a destructive rebuild. Compare staged JSON in terms of intended serializable values and engine metadata preservation (BOM/newlines vs historical fresh writer). Source: `v1.0.2:J:2895-2905`, `engine/api.py:164-166,181-207`, DESIGN §§4–6.
* Independent forced redaction must reproduce released reachable patterns, without importing Hermes or invoking plugin code. Owe affected rows if external pattern registrations, live env-only secrets, managed config or effective policy cannot be reconstructed. Do not copy entire agent/desktop runtime.

## 8. Unknowns

* UNKNOWN: past launch overrides or elapsed ticks (neither is required for conversion-time scheduling), environment precedence and external managed overlays, worker/plugin redaction inputs, and mapping of moved/external Bot Chat targets. Output in each missing-input branch and owed treatment are specified above; none can be inferred from `updated_at` or hostname.
* UNKNOWN: intent/version of externally edited unversioned documents, duplicate-ID ownership, nonstandard extension tables/indexes/constraints, malformed mixed sequence types. No safe per-job version discriminator or below-floor proof from absence of fields. Never convert a guessed shape.
* UNKNOWN: exhaustive release-specific effective routing/redaction for installations with custom providers/plugins, and a universal relative total order between independent user surfaces. These are not reasons to stamp every job or synthesize execution history.

**Verification commands.** Data-order tag list from `upgrade-tool/src/hermes_upgrade/__init__.py`; for each of the 33 tags `git ls-tree -r --name-only TAG cron`, `git show TAG:cron/jobs.py` (AST compare `create_job` keys, optional fields, `load_jobs`, `_get_due_jobs_locked`, `compute_next_run`, `_ensure_aware`, `_recoverable_oneshot_run_at`, `_evaluate_due_job` and extracted helpers), compare SQL literals in `_initialize_schema`/older inline `_connect`/`_transaction`, `git grep -nE 'CREATE (TABLE|INDEX)|add_column_if_missing|ALTER TABLE|scheduled_instant|progress_at' TAG -- cron`, `git grep -l LEGACY_DELEGATED_ROUTINE_PREFIX TAG -- apps/desktop/src/plugins`, `git log --oneline v2026.8.3..v1.0.2 -- cron/jobs.py`, `git diff PREV TAG -- cron agent/redact.py agent/redaction apps/desktop/src/plugins/hermes-bots`. Pre-floor evidence: `git show v2026.7.30:cron/jobs.py` (load, pre-scan and timezone/missing-slot branches), `git grep 'CREATE TABLE IF NOT EXISTS executions' v2026.7.30 -- cron`. No Hermes execution, network, or real-home observations.
