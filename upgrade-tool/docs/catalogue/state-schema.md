# Catalogue: state-schema

## 1. Data in this area

`state.db`, **each-home**, present before 0.20.0 through 1.0.2. Enumerate `ctx.homes` (root and each named profile), record `store_exists('state.db')` individually and admit the required absent writable destination. From 0.20.1 the same home also owns `cache/schema_columns.json` (`v2026.8.13:hermes_state_schema.py:467–526`). This is not a recursive search for backups, snapshots, arbitrary SQLite files or SQLite files named in source code. `v2026.8.3:hermes_state.py:244–268`; `v1.0.2:persistence/sqlite/_holder.py:545–582`. `state.db-wal`, `state.db-shm`, `state.db-journal` are parts of the same store, not independent data or era markers; the permission routine touches the first two, not the rollback journal. Stage and checkpoint as one store (DESIGN §4.2). A required writable startup open creates a missing store; a read-only probe does not.

## 2. Floor

- Read `SELECT version FROM schema_version LIMIT 1`, **not** `PRAGMA user_version`, `application_id`, `schema_version` pragma or the FTS layout. 25 is the floor; 26–35 supported higher levels; a numeric stamp below 25 is below floor even if the table declarations look new. Above 35: refuse. A feature-only database can lack a version table/row; absence is not zero. Require independent evidence identifying it; an unrelated or ambiguous unstamped file is not an empty Hermes store. `v2026.8.3:hermes_state_schema.py:649–667,924–933`; `v2026.8.3:tools/async_delegation.py:137–179`.
- Floor authority: `v2026.8.3:hermes_state_common.py:155,185–360,367–380`. `schema_version(version INTEGER NOT NULL)` has no singleton constraint. `system_prompts(hash,prompt)`, `sessions` (from `id,source` through `archived,pinned`, parent and prompt hash FKs), `messages` (integer autoincrement ID through `display_metadata`), `session_model_usage` (six-column PK ending in `task`), `state_meta(key TEXT PRIMARY KEY,value TEXT)`, `async_delegations`; also `gateway_routing` and `compression_locks`. Exact columns/types/defaults/FKs for each in declaration order: lines 186–188,190–193,195–250,252–276,278–298,300–303,321–339,305–311,313–318 respectively. Extra old columns, ALTER-appended column order, older inline FTS, missing optional feature tables, NULL prompt hashes, missing provenance, missing title index or pending PK heal do not disprove 25. `0.20.0__0.20.1.stores.md:L182,L194–202`; non-store companion `0.20.0__0.20.1.files.md:L166,L172` distinguishes session index and profile root.
- **Below floor**, not scheduled even with force: `<10` trigram and `<11` inline FTS gates are already unreachable; `<16` delegate tags, `<18` gateway fields from sessions JSON, `<20` accounting seed, `<22` usage-PK rung, `<23` FTS optimization offer, **`<25`** prompt deduplication. Gate lines `v2026.8.3:hermes_state_schema.py:667,695,705,731,744,788,854,886`. The last selects non-NULL inline prompts, stores content-addressed prompt, sets the hash and clears the old column per session (`v2026.8.3:hermes_state_schema.py:39–58`; `v2026.8.3:hermes_state.py:89–91,1877–1891`); from `v2026.8.18:hermes_state_schema.py:88–127` mid-loop OperationalError returns rather than failing the open. It is not a request to deduplicate a stamp-25 store. All older stamps remain unconverted/reported when forced. No `<26`, `<27`, `<28`, `<29`, `<31` or `<32` block at any of the 33 tags; do not turn comments or intermediate development versions into extra migration steps. Stamp-only advances and the single `<30` gate below cover those numbers.

## 3. Routines

Shared fields for every entry: **datum/scope** `state.db` / each-home; **trigger** writable store open; **last carried** 1.0.2; **order** §4. `needed` admits a required fresh writable destination or a recognized present datum at a supported level not past this target. Test absence before opening a reader. Markers are positive lower bounds for this file, not completion of every step. No locks, leases, liveness probes, clock, randomness, environment dependencies or owed work unless the entry says otherwise. Do not copy startup watchdogs, logging, connection caches or IPC. **Verification method for all entries:** in `hermes_upgrade.RELEASES` order read `git show $(git_tag R):path`; compare AST bodies/IF tests and all SQL declarations, then inspect changed statements with `git diff A B -- <owners>`. For the table deltas compare SCHEMA_SQL, DEFERRED_INDEX_SQL, SESSIONS_LIST_REVISION_SQL, their interpolations and out-of-script CREATEs, not just version constants. Source abbreviations below: `D` = `hermes_state_common.py`, `S` = `hermes_state_schema.py`, `H` = `hermes_state.py`, `W` = `hermes_state_wal.py`; from 0.23.3 `D` = `persistence/sqlite/_schema_ddl.py`, `S` = `persistence/sqlite/_schema.py`, `H` = `persistence/sqlite/_holder.py`. Every abbreviated pointer expands using its own tag. Fixtures are expected logical results, not byte comparisons.

### state-file-mode

- Introduced 0.21.3. Needed: POSIX regular main, `-wal` or `-shm` with permission bits not exactly `0600`; link admission is a separate preflight, not a reason to chmod its target. Marker: those regular files private, **not** release evidence.

|first|last|behaviour delta|source|
|---|---|---|---|
|0.21.3|0.23.1|Skip symlinks in chmod loop.|`v2026.9.14:H:218–274`|
|0.23.2|1.0.2|Narrow link acceptance: reject symlinks with ELOOP except operator-owned main link to existing target also owned by effective user; preserve target's mode. Pin inode for chmod.|`v0.23.2:H:250–315`; `v0.23.2:hermes_state_dbfile.py:87–99,116–145`|

1. Windows: no ACL operation. On POSIX writable open Hermes exclusively creates a new main with 0600; for existing data lstat main, WAL, SHM before connect and again after WAL setup. Ignore missing/nonregular; apply variant's link rule; change regular files to 0600. Never close a second ordinary fd on an inode locked by SQLite. Stage only, never tighten the original before commit. No rollback-journal chmod. `v1.0.2:H:137–202,559–582`.
2. Fixture: 0644 main, 0660 WAL, 0600 SHM → three 0600s, then no work; same inputs Windows unchanged; main link fixture as above; sidecar link skipped early/rejected late. Sidecars disappear at commit, not part of final-file mode assertions. Absorbs `0.21.2__0.21.3.md:L44`.

### state-journal-mode

Left for Hermes (Q04): On the tagged optional-WAL path with unverified on-disk mode, or when the tool cannot resolve the target's effective policy (e.g. unresolved variable or unsupported configuration backend), defer only the journal transition, do not unlink sidecars, and proceed with the ordinary open and independent writes. Create an absent store in SQLite's default mode in this case. No notice: the next ordinary writable open re-evaluates policy. Absent or invalid configured mode under a resolved reader defaults to WAL; missing mount information alone does not make the header unknown. Explicit DELETE or require-WAL with known policy and an unverified mode uses the tagged error branch.

- Introduced before 0.20.0. Needed: observed persistent main-header mode differs from the *attainable* result of the following decision for this file; never use immutable connection's reported mode as evidence of its original header. Completion: that header, not sidecars or a config stamp. No dating marker. Lock-free offline store only.

|first|last|behaviour delta|source|
|---|---|---|---|
|0.20.0|0.20.0|WAL default with explicit delete, reset-bug gate, WAL-preserving probe and refusal fallback.|`v2026.8.3:H:517–529,547–570,587–750`|
|0.20.1|0.21.1|Unverified mode cannot authorize explicit DELETE; no-wait DELETE and guarded fallback. 0.21.0 warnings do not change header.|`v2026.8.13:H:946–1123`; `v2026.8.31:H:1378–1581`|
|0.21.2|0.21.2|Unknown mode on WAL request: leave unchanged; on failed WAL and incompatible DELETE fallback read back rather than force a mode.|`v2026.9.11:W:182–236`; `git diff v2026.9.7 v2026.9.11 -- hermes_state_wal.py`|
|0.21.3|0.23.1|Non-WAL on cross-VM virtiofs/9p stays DELETE. Subsequent 0.21.4 warning for inherited WAL and 0.22.1 contended config-lock branch do not change a stopped installation.|`v2026.9.14:W:251–314`; `v0.22.1:W:283–340`|
|0.23.2|1.0.2|Also keep rollback on known network FS when operator did not explicitly configure a string; failed raw config read counts as explicit.|`v0.23.2:W:210–231,317–409`|

The target chooses journal policy on every ordinary writer connection, before schema init: `v2026.8.3:hermes_state.py:2054–2063`, `v2026.8.13:hermes_state.py:2993–3003`, `v2026.8.31:hermes_state.py:5012–5022`, `v2026.9.7:hermes_state.py:590–613`, `v2026.9.11:hermes_state.py:611–639`, `v2026.9.14:hermes_state.py:675–709`, `v0.23.1:hermes_state.py:797–830`, `v0.23.2:hermes_state.py:809–842`, `v0.23.3:persistence/sqlite/_holder.py:524–557`, `v1.0.2:persistence/sqlite/_holder.py:546–579`.

1. Resolve this home's **effective** `database.journal_mode` (scoped overrides, backend and substitutions according to the tagged reader; e.g. `v0.23.0:hermes_cli/config.py:2144–2154,2170–2185,2276–2287`), then strip/lower string `wal` or `delete`, otherwise default WAL (including absent, invalid/nonstring or config lookup failure at 0.23.0, `v0.23.0:hermes_state_wal.py:157–167`). With a verified non-WAL mode on that target, unreadable/missing mount information means the cross-VM detector returns false; proceed to the WAL attempt and ordinary fallbacks, not a deferral (`:179–235,303–340`). Keep the separate later, positively detected network-filesystem branch in the table. Retain already-WAL even with requested DELETE. On vulnerable SQLite do not newly enable WAL: exact exception ranges `v1.0.2:hermes_cli/sqlite_runtime.py:23–30`. On supported SQLite honor explicit DELETE and verify returned row; test cross-VM/network policy for a non-WAL DB before attempting WAL. Apply only the persistent pragma, not busy timeouts, memory sizing or sync tuning.
2. For WAL, trust actual pragma result, not success of execute. On recognized incompatibility re-probe before fallback; retry disk I/O twice for transient errors; never downgrade observed WAL. Final implementation `v1.0.2:sqlite_support.py:165–175,345–437` and `_enable_wal` immediately following. For an unverified on-disk mode, leave it unchanged only on the tagged optional-WAL path; the explicit DELETE and require-WAL branches raise as tagged. Original runtime/FS classification and explicit configuration cannot be inferred from a staged DB filename or the tool interpreter. No retry of a live holder.
3. Fixtures: inherited WAL + configured DELETE stays WAL; rollback + configured DELETE stays rollback; supported local WAL-capable runtime + default switches rollback to WAL; vulnerable runtime stays rollback; cross-VM/network cases above distinguish variants. Verify actual post-checkpoint header, not transient checkpoint size. Absorbs `0.20.0__0.20.1.stores.md:L130` (header only), `0.21.2__0.21.3.md:L44` (separate from permissions).

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### state-declared-schema

**Q01 order.** Check the staged family before any journal change or DDL. Keep updater verification distinct from writable-holder startup. Use the actual target’s update guard only if reached: the early home guard checks its own snapshot root (`v2026.8.3:hermes_cli/update_cmd.py:994–1046`); the per-home guard also sweeps eligible siblings from 0.21.1 (`v2026.9.7:hermes_cli/update_cmd_maint.py:499–548`). Through 0.23.5 test the eligible reverse-ordered snapshots, not the newest arbitrary file. From 0.23.6 require this update’s snapshot and table proof. Verify the selected image before and after restore. A failed restore or quarantine cannot turn into a new empty home by omission. Capture original family, sidecars and quarantine destinations before staging, including on rollback. Recheck all dependent gates against the accepted image.

Damaged input (Q01): the release handles “Corrupt main store or candidate replacement” as follows: Final writer quarantines zero-byte/headerless files and opens fresh only on success. One backed-up malformed-schema repair attempt then reopen; otherwise raise (`v1.0.2:persistence/sqlite/_holder.py:524-544`, `v1.0.2:persistence/sqlite/_holder.py:457-469`). At 0.23.5 try reverse-sorted snapshot directories until first valid image, verify before and after safe restore; from 0.23.6 require this update’s snapshot and table checks. See `v1.0.2:persistence/sqlite/_holder.py:457–469,524–544`; the tool applies the target rule: Stage the proved pre-open quarantine and fresh initialization; hold a malformed catalogue untouched until the engine can stage the tagged backed-up repair and reopen. Preserve the original family in the engine preimage. The visible quarantine family contains only the main entry and existing `-wal`/`-shm`; a rollback `-journal` is not copied or renamed into it (normal SQLite recovery may consume it). At 1.0.2, header probing follows a readable link (`_state/dbfile.py:598–629`), but `_open_writer` calls quarantine before `_connect_and_init` applies link policy (`_holder.py:435–450,524–544,571–579`). Rename the link entry, not its target, and then create a fresh regular store at the original name. If the engine cannot move the entry without dereferencing, hold it as a known difference; do not write or chmod the target. Do not equate inaccessible with corrupt; recheck before replacement. Use historical selection only within its window with exact evidence. Check integrity and required tables; no discretionary doctor or arbitrary rollback. If no verified image stop before dependent work. Successful repair leaves no hold; held back: home (run for shared authority) only on unresolved input (Home; whole pair if shared authority).

**Q01 pre-open header gate, on an admitted readable existing regular store.** Probe at most the first 100 bytes before SQLite connect; a prefix `SQLite format 3` passes this gate even if later SQLite checks reject it. Unavailable reads, nonregular files and out-of-scope families are not affirmative bad-header evidence. Apply the tagged writer only after the eligibility/preflight checks of that span; a tagged reselection after acquiring its lock is not permission to create a live writer lock offline.

|Targets (each target in the span)|Nonempty all-NUL prefix (including a short all-NUL file)|Empty file|Other non-SQLite prefix|Tagged holder and probe witnesses|
|---|---|---|---|---|
|0.20.1–0.20.6|Set aside as `zeroed`|No set-aside; normal empty initialization|No pre-open set-aside; preserve on tagged failed open|`v2026.8.13:hermes_state.py:2954–2981`, `hermes_cli/backup.py:372–396`; `v2026.8.16:hermes_state.py:3351–3378`, `hermes_cli/backup.py:419–443`; `v2026.8.16.2`, `v2026.8.18`, `v2026.8.19:hermes_state.py:3383–3410`, `hermes_cli/backup.py:419–443`; `v2026.8.27:hermes_state.py:4328–4355`, `hermes_cli/backup.py:439–463`|
|0.21.0–0.21.1|`zeroed`|`zeroed`|No pre-open set-aside; preserve on tagged failed open|`v2026.8.31:hermes_state.py:4975–5000,5062–5074`, `hermes_cli/backup.py:439–475`; `v2026.9.7:hermes_state.py:489–509,568–588`, `hermes_state_dbfile.py:168–194`, `hermes_cli/backup.py:322–342`|
|0.21.2–0.21.3|`zeroed`|`zeroed`|`notadb`|`v2026.9.11:hermes_state.py:525–528,588–609`, `hermes_state_dbfile.py:441–474,530–551`, `hermes_cli/backup.py:333–353`; `v2026.9.14:hermes_state.py:584–587,652–673`, `hermes_state_dbfile.py:569–602,658–679`, `hermes_cli/backup.py:371–391`|
|0.21.4–0.23.2|`zeroed`|`zeroed`|`notadb`|The gate continues; `v2026.9.21:hermes_state.py:644–657,724–740`, `hermes_state_dbfile.py:607–623,679–695`; `v0.23.2:hermes_state.py:700–720,790–806`, `hermes_state_dbfile.py:747–763,819–839`.|
|0.23.3–1.0.2|`zeroed`|`zeroed`|`notadb`|Moved to holder, not removed: `v0.23.3:persistence/sqlite/_holder.py:413–434,503–522`, `_state/dbfile.py:755–759,815–835`; `v1.0.2:persistence/sqlite/_holder.py:435–456,524–544`, `_state/dbfile.py:615–629,672–718`.|
|0.20.1–1.0.2, an owned regular family member (`state.db`, `-wal`, `-shm`) without owner read|Repaired first, then as the rows above|Repaired first, then as the rows above|Repaired first, then as the rows above|Every target first restores owner read and write on its own regular store family before it connects: 0600 from 0.21.3 (`v2026.9.14:hermes_state.py:218–274`; `v0.23.2:hermes_state.py:291–315,834–842`; `v1.0.2:persistence/sqlite/_holder.py:187–202,571–579`), u+rw added through 0.21.2 (`v2026.8.13:hermes_state.py:1763–1805`). The pair stages that repair before its Q01 holds and journals the live owner-read grant before the first read, so the header, holds, open and settlement judge the repaired family; a store still damaged after the repair is held (Q01) with its original modes restored, and rollback restores them too.|
|0.20.1–1.0.2, a regular member the effective user cannot read otherwise (another user's, or the repair cannot take effect)|Held (Q01), header not read|Held (Q01), header not read|Held (Q01), header not read|Unavailable reads are not bad-header evidence (`v1.0.2:persistence/sqlite/_state/dbfile.py:598–629`). Damage behind the missing read is not quarantined (S7-4). The release's chmod fails there too. The message names a member only when its stored mode establishes that it cannot be read (owned without owner read, or another user's without group and other read).|

Owner-read repair: a healthy regular `state.db`, `-wal` or `-shm` the effective user owns but cannot read (for example mode 000, 0200 or 0044) is opened as the release opens it, after the release's own mode repair (table above). The mode repair is a `chmod` of the pair staged before the Q01 holds (`Hold.repairs`); the first read of such an original journals a `READ_GRANT` and adds the owner read and write bits to the live file before COMMIT_INTENT, the intent carries the grant as its first operation, and a pair that does not commit, recovery without intent and every undo restore the original mode. Readable read-only members (for example 0400 or 0444 at 0.20.1–0.21.2, where the release also adds u+rw) are not covered here (S7R-07).

**Publish in order:** `state.db.<kind>-YYYYMMDD-HHMMSS-PID[-N].bak` (tagged local clock, fallback `unknown`; counter starts at 1 on collision), then present WAL/SHM to `<backup>-wal` and `<backup>-shm` under the tagged best-effort rules; never add a rollback journal to this family. Reserve the complete name family (Q05) before moving. On successful set-aside, perform the same target's fresh writable open and report scoped Q01 damage naming the actual saved basename and the replacement; no §4 notice. A failed main rename does not permit an empty replacement. Preserve original bytes through the engine preimage and honor its family/scope constraints. `v2026.8.13:hermes_state.py:2458–2487`; `v2026.8.31` same path `:4330–4355`; `v2026.9.7:hermes_state_dbfile.py:250–270`; later naming witnesses in the table and `v1.0.2:persistence/sqlite/_state/dbfile.py:672–718`.

Declared deviation (Q05): Pre-open quarantine reserves the whole backup family name (`.bak`, `.bak-wal`, `.bak-shm`, and any existing `.bak-journal`), including dangling link entries, before moving anything. A rollback journal is not copied into quarantine; a prior `.bak-journal` entry only reserves its basename family. On any collision advance the tagged numeric suffix and retest. The tag tests only whether the main destination exists and separately attempts WAL/SHM renames (`v1.0.2:persistence/sqlite/_state/dbfile.py:672–718`); the tool must not overwrite earlier recovery data. No new notice.

**Inputs (Q01).** Installation data: database family and snapshots. Release constants: repair gates. Unavailable: unrecorded epoch. Machine facts: none beyond the shared writer. `v0.23.5:hermes_cli/update_cmd_maint.py:420` · `v0.23.6:hermes_cli/update_cmd_maint.py:620` · `v1.0.2:hermes_cli/update_cmd_maint.py:620` · `v1.0.2:persistence/sqlite/_holder.py:450`. `v0.23.5:hermes_cli/update_cmd_maint.py:397-458` · `v0.23.6:hermes_cli/update_cmd_maint.py:482-659` · `v1.0.2:persistence/sqlite/_holder.py:426-477`. If the target cannot resolve the affected input, preserve it and report the scoped Q01 error, not a §4 notice.

Fresh branch (FRESH.md §3, State: one open, then settlement): Create the missing admitted writable destination under the applicable mode and journal policy. Finish deferred objects. From 0.20.1 include `cache/schema_columns.json` on a schema reference miss, even when the schema itself needs no repair (FRESH.md §3, Schema cache; `v2026.8.13:hermes_state_schema.py:467–526`).

Declared deviation (Q08): The schema reference cache is published only where the engine can stage it. On POSIX modes, when the target's creation mask would leave a NEW `cache/` directory without owner read or without owner write (0500, 0400, 000 or 0300), the directory is not created and no `schema_columns.json` is written; in an EXISTING `cache/` directory without read that another user owns no file is written and the directory is left as found; and no leaf is written whose mkstemp mode (0600 under the umask) would lack owner read (umask with 0400). The open itself commits and reruns skip. The leaf case is a known difference kept by owner ruling S7R-03 = B: the tag re-derives the reference in memory when the file is absent, and the pair gives the notice `state-schema-umask-cache` (PASSES.md §4) from the committed open itself, only where the release's mkstemp would have written the leaf (owner write and search on `cache/`, existing or as its mkdir creates it) and its final `os.replace` could replace the entry at `cache/schema_columns.json`; a skipped rerun, an unwritable `cache/` (0500), a new 000 `cache/` (umask 0777), a directory at the leaf path (the rename fails with EISDIR) and, for an unprivileged user, another user's entry there in a sticky `cache/` the user does not own (EPERM), where the release publishes no file either, give none (the entry found is left as it is), and neither do the directory cases. An entry at the leaf path that cannot be inspected (an error such as EACCES or EIO) leaves the destination unproven: no notice, and the probe never fails the open, which commits with the entry left as found, as the release treats the cache read and publication as best-effort (`v0.23.2:hermes_state_schema.py:691–700,723–730`). The release creates the directory under its umask and its suppressed `mkstemp` writes the file only with owner write and search, with mode 0600 under the umask and no chmod (`v2026.8.13:hermes_state_schema.py:516–530`, `v0.22.6:hermes_state_schema.py:763–769`, `v0.23.2:hermes_state_schema.py:723–729`, `v1.0.2:persistence/sqlite/_schema.py:833–840`); the engine cannot move a directory without owner write into place, read a leaf without owner read back, or grant itself read on another user's directory to sync the rename into it. An existing 0300 `cache/` directory of the user's own receives the tagged leaf (0600 under the umask) and keeps its mode (owner ruling S7R-04 = A): the commit syncs the rename there under a journaled temporary owner-read grant on the directory, closed before the pair completes and restored by every undo. The cache is derived state: Hermes re-derives the reference in memory and persists it only when permissions allow (LEFT-TO-HERMES Q03); a lasting restrictive mode may keep it from ever being written. Every other case keeps the release's end state, including the leaf mode 0600 under the umask (for example 0400 under umask 0200): an existing directory the release cannot write into is left as found, and a new directory with owner read and write but no search (umask 177) is published empty with mode 0600.

Declared deviation (Q09): At 0.20.1–0.21.2 a fresh `state.db` gets SQLite's creation mode, 0644 under the release's umask, and no chmod (`v2026.8.13:hermes_state.py:2983–3003`; from 0.21.3 the holder creates it 0600). Where that mode lacks owner read (umask with 0400, for example 0244, 0200 or 000 under umask 0400, 0477 or 0777) the store is published with owner read added (0644, 0600, 0400): the engine reads every stage back while settling, verifying and fingerprinting it. Known difference, kept by owner ruling S7R-01 = B; the pair gives the notice `state-schema-umask-store-mode` (PASSES.md §4). Every other mode is the release's.

- Introduced before 0.20.0. Needed: missing target ordinary table, named column, ordinary index, or absent/obsolete managed trigger body. Compare catalog/`PRAGMA table_info` to **this target**, not latest schema or column ordinals. Completed when declared names and managed trigger bodies are present. Same-name incompatible ordinary indexes/column declarations aren't automatically rebuilt; report unsupported drift rather than drop user data. No implicit data initialization beyond declared defaults and trigger installation. PK repair and unique-title conflict repair below; this manifest applies the gateway fragment once (routing PK repair is separate). No core CHECK-only rebuild found: checks introduced on NEW tables are not an ALTER on old tables.

|first|last|objects added or replaced (cumulative; no other drops)|exact declaration sources|
|---|---|---|---|
|0.20.0|0.20.0|Tables/columns in §2, including gateway_routing and state_meta; peer lookup is deferred. Base indexes `idx_sessions_source,idx_sessions_source_id,idx_sessions_parent,idx_sessions_started,idx_messages_session,idx_messages_session_id,idx_messages_assistant_calls_by_session,idx_compression_locks_expires,idx_session_model_usage_session,idx_session_model_usage_model,idx_async_delegations_delivery`. Deferred `idx_messages_platform_msg_id,idx_messages_session_active,idx_messages_active_null,idx_sessions_session_key,idx_sessions_gateway_peer,idx_sessions_handoff_state,idx_sessions_system_prompt_hash`; post-ladder `idx_sessions_title_unique` below. No ordinary triggers.|`v2026.8.3:D:185–360,367–380`; `v2026.8.3:S:613–619,939–966`|
|0.20.1|0.20.1|`sessions.title_source TEXT,last_read_at REAL`, both nullable.|`v2026.8.13:D:249–426,433–446`|
|0.20.2|0.20.5|`sessions.git_metadata_generation,hidden` INTEGER NOT NULL DEFAULT 0. Gateway owns `gateway_hygiene_state,session_turn_leases,idx_session_turn_leases_expires`.|`v2026.8.16:D:249–441,448–461`|
|0.20.6|0.20.6|`messages._compressed_summary INTEGER NOT NULL DEFAULT 0`.|`v2026.8.27:D:359–552,559–572`|
|0.21.0|0.21.0|Only gateway-owned `gateway_heartbeats` table; no core column/index changed.|`v2026.8.31:D:385–595,602–615`|
|0.21.1|0.21.1|`sessions.compression_recovery_deadline REAL,tool_names TEXT`; `conversation_generations(source,session_key,generation)` PK first two; `idx_sessions_effective_activity` expression index.|`v2026.9.7:D:269–510,513–531`|
|0.21.2|0.21.3|`messages.display_identity BLOB,display_order INTEGER`; `async_delegations.origin_session_id TEXT NOT NULL DEFAULT ''` (may already exist nullable from raw opener). Indexes `idx_messages_display_page,idx_messages_display_backfill,idx_messages_display_identity`; triggers `messages_display_order_insert,messages_display_visibility_update,messages_display_identity_update,messages_display_identity_delete`.|`v2026.9.11:D:298–550,553–639`|
|0.21.4|0.21.4|`sessions.transport_profile TEXT`; replace `messages_display_identity_update`: no `display_metadata` in UPDATE OF; null-safe WHEN only actual changes to role,content,timestamp,tool_call_id,tool_calls,tool_name,display_kind invalidate.|`v2026.9.21:D:328–581,584–677`|
|0.21.5|0.21.5|Add `idx_sessions_tool_names`.|`v2026.9.24:D:584–679`|
|0.21.6|0.22.2|`sessions.created_source TEXT,compression_overload_streak INTEGER NOT NULL DEFAULT 0,auto_archived INTEGER NOT NULL DEFAULT 0`; `messages.message_uid,absorbed_message_uids,tool_call_uids,tool_call_uid` nullable TEXT. `messages_message_uid_insert` (NULL insert → lower(hex(randomblob(16)))); partial `idx_messages_session_uid`.|`v0.21.6:D:372–632,635–742`|
|0.22.1|0.22.1|`sessions.runtime_revision,runtime_generation` INTEGER NOT NULL DEFAULT 0; `async_delegations.owner_execution_id TEXT`; tables `runtime_epoch,session_admissions,worker_executions,worker_receipts`, indexes `session_admissions_pending,idx_worker_executions_session_status`, trigger `sessions_runtime_ledger_delete_guard`. Preserve all DDL CHECKs, RESTRICT FKs, UNIQUE constraints. Do not seed runtime rows.|`v0.22.1:D:372–682,690–805`|
|0.22.3|0.23.0|`sessions.transcript_revision INTEGER NOT NULL DEFAULT 0`; `idx_session_admissions_cron_request,idx_sessions_local_created_started`; trigger `messages_transcript_revision_update`.|`v0.22.3:D:451–770,778–910`|
|0.23.1|0.23.1|Trigger `messages_display_revision_update` bumps transcript revision on updates of four additional fields.|`v0.23.1:D:784–925`|
|0.23.2|0.23.5|`sessions.prompt_cache_clock TEXT`; `resumable_subagents(subagent_id,state,pinned,stop_cause,owner_pid,owner_started_at,record_json,created_at,updated_at,expires_at)`. 0.23.3 source move, not another schema.|`v0.23.2:D:458–793,801–942`; `v0.23.3:D:116–451,459–600`|
|0.23.6|0.23.6|Partial expression index `idx_sessions_model_config_key_live`; `sessions_list_revision_insert,sessions_list_revision_delete,sessions_list_revision_update` bump `state_meta.sessions_list_revision` on actual projected change/insert/delete, no eager seed.|`v0.23.6:D:466–493,501–653`; `v0.23.6:persistence/housekeeping/maintenance.py:85–90`|
|1.0.0|1.0.2|`sessions.project_id TEXT` nullable; `idx_sessions_project_id` partial; replace `sessions_list_revision_update` to add project_id to UPDATE OF and WHEN. After reconcile add three **indexes**, not keys: `idx_state_meta_local_lineage,idx_state_meta_local_policy_target,idx_state_meta_local_target` (ordered; guarded JSON and partial predicates as declared).|`v1.0.0:D:166–178,179–515,517–578,586–741`; `v1.0.0:persistence/housekeeping/maintenance.py:85–90`|

1. Apply base CREATE IF NOT EXISTS; from 0.23.1 remove retired CJK objects (state-fts) before any table rename. Parse base schema **in memory**, introspect reference/live `PRAGMA table_info`. Add missing names only, using declared type + NOT NULL if not PK + DEFAULT when present (keep SQL spelling); don't copy PK/FK/UNIQUE/CHECK into ALTER, don't compare existing types, retain extras. Skip absent live tables in parser. Duplicate ADD race benign; on unsupported ALTER report remaining drift, no destructive retry. `v1.0.2:S:796–875,1084–1101`. For raw additive-only connections that might lack columns used by base indexes, reconcile first, execute declared SQL transactionally, reconcile/deferred as the tagged helper specifies; **not** a version stamp, PK repair or backfill. `v1.0.2:S:1974–1998`.
2. Interleave PK heals (gateway routing then usage) and any unconditional reset-marker heal; **then** state_meta value indexes, partial platform-message index, DEFERRED_INDEX_SQL, list-revision triggers. Trigger bodies are part of the schema: compare sqlite_schema.sql to actual expanded SQL; replace stale bodies, do not churn equivalent DROP/CREATE pairs on settled data. Historical releases could drop/create on every open; that is not work on settled data. `v1.0.2:S:360–406,1094–1123`. `idx_sessions_title_unique` installed separately after ladder, not here. Never pre-install later triggers: past row UPDATEs may have materially different effects with them active.
3. Fixtures **per variant**: build previous row's cumulative declarations, insert session `(id='s',source='cli',started_at=1)` and message `(session_id='s',role='user',timestamp=1)`; missing table created empty, missing fields NULL unless NOT NULL/default as above; existing `origin_session_id` or `project_id=''` kept, no inferred repo/project. Remove one deferred object on an otherwise current DB: only that object repaired. Check each delta by name and body/PRAGMA, including two distinct local-target indexes; UPDATE just `display_metadata` at 0.21.2 invalidates identity, at 0.21.4 does not; UPDATE just project_id at 1.0.0 bumps list revision. Fixture for UID trigger: new NULL UID becomes 32 lowercase hex chars, existing non-NULL retained; installation alone doesn't mint old UIDs. Markers: newly introduced named objects/columns/body deltas in table; not `origin_session_id` in isolation (preexisting lazy writer), not SQLite's schema cookie. `0.20.0__0.20.1.stores.md:L56,L73,L77,L78`; `0.21.0__0.21.1.state.md:L50`; `0.21.1__0.21.2.md:L45`; `0.21.4__0.21.5.md:L34`; `0.21.5__0.21.6.stores.md:L36`; `0.22.2__0.22.1.stores.md:L30`; `0.22.1__0.22.3.stores.md:L35`; `0.23.5__0.23.6.stores.md:L29,L37`; `0.23.6__1.0.0.stores.md:L34,L42`.

Gateway fragment of the same manifest (no second invocation):
- floor — gateway_routing, state_meta, peer index `v2026.8.3:hermes_state_common.py:300-380`.
- 0.20.2 — add gateway_hygiene_state(session_key PK,failure_streak NOT NULL DEFAULT 0), session_turn_leases(conversation_id PK,holder,acquired_at,expires_at), idx_session_turn_leases_expires(expires_at). `v2026.8.16:hermes_state_common.py:381-398,435-437`.
- 0.21.0 — gateway_heartbeats(backend_id PK,pid,started_at,last_heartbeat,profile DEFAULT '',host DEFAULT ''). `v2026.8.31:hermes_state_common.py:531-538`.
- 0.21.1 — conversation_generations(source,session_key,generation DEFAULT 0, composite PK), no reconstruction by counting ended sessions. `git grep -n 'CREATE TABLE IF NOT EXISTS conversation_generations' v2026.9.7 -- hermes_state_common.py`.
- 0.22.1 — runtime_epoch, session_admissions and session_admissions_pending, worker_executions and idx_worker_executions_session_status, worker_receipts: `v0.22.1:hermes_state_common.py:506-571`. Runtime admission queue, not user-facing Inbox.
- 0.22.3 — idx_session_admissions_cron_request (plus target column declarations, see state-schema); `git grep -n idx_session_admissions_cron_request v0.22.3 -- hermes_state_common.py`.
- 0.23.6 — deferred idx_sessions_model_config_key_live on sessions(started_at DESC), guarded json_extract `$.cron_inbox` IS NOT NULL and COALESCE(end_reason,'') != 'compression'; JSON false/0 qualify; malformed/null/missing do not. No separate `inbox` table. `v0.23.6:persistence/sqlite/_schema_ddl.py:646-652`; `v1.0.2:gateway/session_inbox.py:1-17,60-75`.
- 1.0.0 — deferred local-receipt expression/partial indexes idx_state_meta_local_lineage, idx_state_meta_local_policy_target, idx_state_meta_local_target; copy exact JSON guards, not raw json_extract on malformed receipts. `v1.0.0:persistence/sqlite/_schema_ddl.py:521-543`. Absorbs `0.20.1__0.20.2.stores.md:L36`, `0.20.1__0.20.2.stores.md:L43`, `0.20.6__0.21.0.stores.md:L47`, `0.21.0__0.21.1.state.md:L50`, `0.23.5__0.23.6.stores.md:L29`.

- Sources and absorbed entries: `v2026.9.7:hermes_state_common.py:431-436`; `v0.22.1:hermes_state_common.py:506-550`; `v0.22.3:hermes_state_common.py:616-618`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`; `0.22.5__0.22.6.stores.md:L36`; `0.23.0__0.23.1.stores.md:L53`; `0.23.1__0.23.2.stores.md:L42`.

### state-usage-primary-key

- Introduced before 0.20.0. Needed: table exists and **`task` is not a PK member** (`pragma_table_info.pk > 0`); not merely missing task column, not exact equality to canonical six names. Completion canonical PK on rebuilt table; task membership alone suffices to bypass a pre-existing nonstandard key. No new release marker.

|first|last|behaviour delta|source|
|---|---|---|---|
|0.20.0|0.21.3|Individual rebuild statements; caught OperationalError can leave partial work.|`v2026.8.3:S:452–570`; `v2026.9.7:S:686–694,727–781`|
|0.21.4|1.0.2|Reuse existing transaction or BEGIN IMMEDIATE; roll back rename/copy/drop on exception.|`v2026.9.21:S:793–814`; `v1.0.2:S:877–922,955–1010`|

1. Reconcile columns first. Outside active transaction switch FK off. Rename `session_model_usage` to `session_model_usage_legacy_pk`; CREATE canonical table; INSERT OR IGNORE explicit projection of all 18 columns. Coalesce only `billing_provider,billing_base_url,billing_mode,task` to `''`; keep all counters, costs, timestamps; do not join sessions or synthesize rows from aggregates. Collision after normalization: first encountered row wins, no explicit order. Drop legacy, recreate `idx_session_model_usage_session` and `idx_session_model_usage_model`, restore FK setting. Do not overwrite preexisting stranded legacy table; surface incomplete repair. Preserve orphans, compare FK violations to baseline. Never create an in-progress half-rebuild on purpose.
2. Fixture: 5-part key plus reconciled task column, orphan session row with NULL task and input_tokens=7 → same row and counter, `task=''`, six-part key and both indexes; upsert can distinguish different tasks. Existing six-key table unchanged. Absorbs `0.20.0__0.20.1.stores.md:L76`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### state-fresh-version

Fresh branch (FRESH.md §3, State: one open, then settlement): Use the cumulative seed table below on the no-row branch only. Apply target file mode and journal policy, and run independent state-file-generation from 0.21.1. Never retroactively seed old store identity.

- Introduced before 0.20.0. Needed: admitted fresh or recognized existing store, **no row** after table creation, not merely absent provenance/done keys. Empty-version branch is not subject to FTS5 veto. It bypasses the numbered data ladder. A missing file or an unauthenticated fragment alone is not consent to mint a store. Completion a row with TO constant; optional keys only as below. No retroactive provenance on already stamped stores.

|first|last|insert version; extra INSERT OR IGNORE keys (cumulative)|source|
|---|---|---|---|
|0.20.0|0.20.1|25; none|`v2026.8.3:S:649–663`|
|0.20.2|0.20.6|26|`v2026.8.16:D:219`; `v2026.8.16:S:883–891`|
|0.21.0|0.21.0|26; add `store_instance_id=str(uuid4())`, `store_created_at_utc=now(UTC).isoformat()`|`v2026.8.31:S:1053–1067`|
|0.21.1|0.21.5|30|`v2026.9.7:S:847–855`|
|0.21.6|0.22.1|31; add `message_uid_backfill='1'`|`v0.21.6:S:989–998`|
|0.22.3|0.23.0|32|`v0.22.3:D:289`; `git grep -n 'INSERT INTO schema_version' v0.22.3 -- hermes_state_schema.py`|
|0.23.1|0.23.5|33; add `legacy_refusal_repair='1'`|`v0.23.1:S:972–985`|
|0.23.6|0.23.6|34|`v0.23.6:D:87`; `git grep -n 'INSERT INTO schema_version' v0.23.6 -- persistence/sqlite/_schema.py`|
|1.0.0|1.0.2|35|`v1.0.0:S:1147–1160`|

1. Read first row without ORDER BY. If none INSERT version, then INSERT OR IGNORE indicated keys; keep existing values even if empty. Don't fill absent keys on a later open if a version row already exists. UID/refusal markers describe the **fresh branch**, not evidence that every external writer has supplied complete rows.
2. Fixtures per row: empty version table on independently recognized store, preexisting one sentinel value → exactly one version row and listed keys, sentinel unchanged; repeat with a preexisting integer stamp and no keys → no provenance. Compare new instance UUID by format and UTC time by interval, not byte identity. Absorbs `0.20.0__0.20.1.stores.md:L80`; `0.21.0__0.21.1.state.md:L51`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### state-rung-33

Damaged input (S11): the release handles malformed or nonobject lineage JSON with guarded reads and best-effort writes, then may publish the numbered stamp anyway (`v0.23.1:hermes_state_schema.py:1075–1092,1124–1125`; `v0.23.6:persistence/sqlite/_schema.py:1260–1303,1335–1336`; `v1.0.2:persistence/sqlite/_schema.py:1264–1348`); the tool applies the target rule: Before selecting ordinary pending work, independently probe structurally eligible damaged candidates for each applicable rung, even on a store with no other pending work. Preserve affected raw JSON and edges. Withhold only the affected candidate's write and any dependent rung work for that candidate, and the shared numbered stamp while a held candidate remains. Do not block unrelated candidates, rungs, UID, refusal, FTS layout stamp or claimed rebuild. Read and report S07 wherever the tag reaches the UID scan; honor its own stop. Never reopen a closed rung.

**Protection lasts only until the next ordinary Hermes writable open that can stamp.** With FTS5, successful or inapplicable rung 30, and no intervening fatal error, stock Hermes skips malformed JSON or attempts the ineffective nonobject write, advances `schema_version` anyway, and never revisits those rows through the closed rungs (`v0.23.1:hermes_state_schema.py:1075–1092,1124–1125`; `v0.23.6:persistence/sqlite/_schema.py:1260–1303,1335–1336`; `v1.0.2:persistence/sqlite/_schema.py:1197–1208,1264–1316,1344–1348`). Repair the affected input before starting Hermes to retain that opportunity.

**Pending user decision:** Alternatively, follow the tagged guards, traversal and best-effort writes literally and allow the ordinary numbered stamp even though damaged rows remain. That would match the next stock open but would close the repair opportunity immediately.

- Introduced 0.23.1. Needed for supported stamped `25 <= v < 33` when a qualifying row exists; with zero matches the shared final stamp still has work. Completion = qualified JSON changes and conditional final stamp, not a per-rung key. Once v≥33 never reapply on row appearance.

|first|last|behaviour delta|source|
|---|---|---|---|
|0.23.1|0.23.5|Suppress OperationalError in UPDATE.|`v0.23.1:S:1075–1092,1124–1125`|
|0.23.6|1.0.2|Re-raise lock error on stamp-capable open; otherwise suppress like previous release.|`v0.23.6:S:1193–1204,1260–1277`|

1. UPDATE `sessions` with source exactly `'subagent'`, non-NULL `parent_session_id`, valid `COALESCE(model_config,'{}')`, SQL NULL extracted `$._delegate_from` (JSON null counts), **not** EXISTS parent with `source='subagent' AND end_reason='compression'`. Set `model_config=json_set(COALESCE(model_config,'{}'),'$._delegate_from',parent_session_id)`. No parent existence requirement; no created_source filter; keep other JSON, skip invalid. Use tagged SQL, not Python truthiness (existing empty-string marker stays). The separate damage probe uses source, parent ID and parent compression exclusion before filtering for JSON writability (SQL NULL is the writable `{}` case); report malformed/nonobject roots there, not a row with an ordinary valid non-NULL marker. Shared `state-version-advance` publishes only after all applicable work, not 33 here.
2. Fixture: missing parent ID `p` referenced by subagent with NULL config → `{"_delegate_from":"p"}`; identical child of compression-ended subagent, malformed JSON, existing marker or ordinary source unchanged. Stamp may advance with zero eligible rows. Absorbs `0.23.0__0.23.1.stores.md` §3 (see crosswalk below).

- Absorbs: `0.23.0__0.23.1.stores.md:L61`.

### state-rung-34

Damaged input (S11): the release handles malformed or nonobject lineage JSON with guarded reads and best-effort writes, then may publish the numbered stamp anyway (`v0.23.1:hermes_state_schema.py:1075–1092,1124–1125`; `v0.23.6:persistence/sqlite/_schema.py:1260–1303,1335–1336`; `v1.0.2:persistence/sqlite/_schema.py:1264–1348`); the tool applies the target rule: Before selecting ordinary pending work, independently probe structurally eligible damaged candidates for each applicable rung, even on a store with no other pending work. Preserve affected raw JSON and edges. Withhold only the affected candidate's write and any dependent rung work for that candidate, and the shared numbered stamp while a held candidate remains. Do not block unrelated candidates, rungs, UID, refusal, FTS layout stamp or claimed rebuild. Read and report S07 wherever the tag reaches the UID scan; honor its own stop. Never reopen a closed rung.

- Introduced 0.23.6. Needed: `25 <= v < 34` and eligible row as below. Completion/marker shared final stamp ≥34 on success, not a receipt for individual rows.

|first|last|behaviour|source|
|---|---|---|---|
|0.23.6|1.0.2|Adopt explicit markerless subagent handoffs, including requests that did not complete.|`v0.23.6:S:1278–1303,1335–1336`; `v0.23.6:D:34–42`|

1. Set `$._chat_adopted` via `json_set(COALESCE(model_config,'{}'),…,json('true'))` (JSON boolean, not string). Require `handoff_state IN ('pending','running','completed','failed')`, `created_source='subagent'`, valid COALESCE JSON, empty/null delegate marker, adopted marker SQL NULL. Exclude row if `COALESCE(end_reason,'')='compression'` and there exists child of it with source not tool and none of child branch/delegate/reset markers naming *that parent*. Markers referring to another ID are not exclusions for this child search. Do not adopt a continuation by inference, or require route lookup. For the separate damage probe use the same handoff/source/compression gates, before excluding unwritable JSON. If the compression-child decision itself depends on a malformed non-tool child's markers, hold only that handoff candidate (a clean qualifying continuation independently excludes it). Same exception handling and delayed stamp as rung 33's newest variant.
2. Fixture: failed handoff with NULL config → JSON true; already false stays false, nonempty delegate stays, compressed with real continuation unchanged; compressed with only tool child qualifies. No route change here. Absorbs `0.23.5__0.23.6.stores.md:L45`.

### state-rung-35

Damaged input (S11): the release handles malformed or nonobject lineage JSON with guarded reads and best-effort writes, then may publish the numbered stamp anyway (`v0.23.1:hermes_state_schema.py:1075–1092,1124–1125`; `v0.23.6:persistence/sqlite/_schema.py:1260–1303,1335–1336`; `v1.0.2:persistence/sqlite/_schema.py:1264–1348`); the tool applies the target rule: Before selecting ordinary pending work, independently probe structurally eligible damaged candidates for each applicable rung, even on a store with no other pending work. Preserve affected raw JSON and edges. Withhold only the affected candidate's write and any dependent rung work for that candidate, and the shared numbered stamp while a held candidate remains. Do not block unrelated candidates, rungs, UID, refusal, FTS layout stamp or claimed rebuild. Read and report S07 wherever the tag reaches the UID scan; honor its own stop. Never reopen a closed rung.

- Introduced 1.0.0. Needed: `25 <= v < 35` and proof below. Completion/marker shared final stamp ≥35, no private done key.

|first|last|behaviour|source|
|---|---|---|---|
|1.0.0|1.0.2|Rebind provably wrong first worker segment, not all mismatching parent IDs.|`v1.0.0:D:24–42,80–114`; `v1.0.0:S:1308–1316,1347–1348`|

1. Snapshot `(s.id,s.parent_session_id,named,own,parent_own)` by LEFT JOIN parent; `named=$._delegate_from`, `own,parent_own=$._subagent_id` from each config using guarded JSON. Require non-NULL parent and nonempty named different from parent. No source/created_source filter. Accept if both worker IDs are nonempty strings and differ, OR recursive UNION from named reaches parent via compression-ended parent edges whose child is not tool and has no branch/delegate/reset marker naming the immediate parent. UNION, not UNION ALL. Snapshot the entire candidate list and all proof outcomes before the first UPDATE, including which walks depend on malformed/nonobject edge metadata. Do not accept a walk that needs to cross a damaged edge; hold that candidate only when no independent clean proof succeeds. A distinct nonempty string worker-ID proof does not read the recursive path; an unrelated malformed row (including an earlier-rung hold) does not veto it. Without a readable mismatching marker on the candidate, do not invent a v35 mismatch from damaged JSON alone. For accepted pairs only set `json_set(model_config,'$._delegate_from',?) WHERE id=?` with actual parent, never alter ancestry/other fields. Use best-effort handling of rung 33, then advance only via shared publisher.
2. Fixture: P and S different named workers, S names ancestor A → set S marker to P; same/missing worker IDs without segment proof → unchanged. Named later compression segment of P qualifies independently; invalid JSON doesn't prove anything. Absorbs `0.23.6__1.0.0.stores.md:L50`.

### state-rung-30

Damaged input (F04): the release handles “Broken index or orphan shadows” as follows: Known stale layout can rebuild or detach for fail-open; structural damage can escape recovery. See `v1.0.2:persistence/sqlite/_schema.py:573–728`; the tool applies the target rule: Stage tagged stale recovery, detach only recognized objects, preserve messages and deferred recovery state. Unknown collision stops destructive DDL and dependent stamp. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent rung).

- Introduced 0.21.1. Single combined 29/30 rung, **after** the newer JSON rungs and independent bounded UID pass. Needed for existing supported 25 ≤ v < 30 with FTS5 and external current projection trigram present; inline/old tool_calls projection or absent trigram = no rebuild, but permit stamp. If present but unreadable/ensure fails do not claim stamp. Completion: body succeeds or recognized skip, then `state-version-advance`; no independent marker. This rung owns the filtered view/trigger DDL and conditional rebuild; the ordinary FTS opener is separate.

|first|last|behaviour delta|source|
|---|---|---|---|
|0.21.1|0.21.1|Filtered external trigram uses unguarded json_extract(COALESCE(model_config,'{}'),…).|`v2026.9.7:S:327–353,920–924,957–961`; `v2026.9.7:D:648–731`|
|0.21.2|1.0.2|Guard malformed model_config during eligibility test (malformed behaves as no marker); same gate/skip/stamp.|`git diff v2026.9.7 v2026.9.11 -- hermes_state_common.py` (`fts_trigram_session_sql`); `v1.0.2:S:494–523,1318–1323`|

1. Test inline or trigram tool_calls projection before probing. Absent → normal FTS bootstrap later. On eligible external index drop only its three sync triggers and `messages_fts_trigram_src`, reinstall TO view/triggers; always `INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('rebuild')`, even if source view already looked new (interrupted before stamp). Non-tool rows joined to sessions excluding sources cron/subagent and any non-NULL delegate marker. No change to canonical messages or word index. Record in invocation-local state whether the canonical T rebuild actually completed, for F07 in `fts-finish-rebuild`; a recognized no-op, unsuccessful admission or a prior release stamp is not completion evidence. Stopped: admission has no live holder; no PID probe. Refuse missing required FTS capability in preflight, not by manufacturing stamp.
2. Fixture: v26, one external trigram row per ordinary/cron/marked/tool message → only eligible ordinary row remains searchable; all messages remain. Inline fixture keeps content and can advance; inaccessible existing trigram holds old stamp. Malformed eligible session distinguishes versioned predicate above. Absorbs `0.21.0__0.21.1.state.md:L30,L51`.

In the following FTS checks W = word index, T = trigram index, C = CJK index.

1. Legacy W or v1 T → return success without touching either. Probe `SELECT * FROM messages_fts_trigram LIMIT 0`: missing → success (normal bootstrap later); unusable existing → false, hold main stamp, report capability problem. No FTS5 → no rung; existing main version not advanced. Neither failure nor absent T justifies creating an incompatible replacement.
2. Drop three T triggers then `DROP VIEW IF EXISTS messages_fts_trigram_src`; reapply target T DDL. Keep vtable. On successful ensure execute under admission `INSERT INTO messages_fts_trigram(messages_fts_trigram) VALUES('rebuild')` even if view previously correct. No W/C rebuild, no frontier deletion. `v1.0.2:persistence/sqlite/_schema.py:494-520,1318-1322`.
3. Eligible rows: inner join `messages m JOIN sessions s ON s.id=m.session_id`; `m.role <> 'tool' AND s.source NOT IN ('cron','subagent') AND json_extract(safe_config,'$._delegate_from') IS NULL`. No parent-id exclusion, no active/visibility filter. SQL NULL follows SQL comparison rules. Triggers use matching EXISTS tests, old/new separately on UPDATE. Fixture: one interactive, one ordinary continuation, cron, subagent, marked gateway child, tool, orphan; only first two T docsize IDs, W unchanged. Malformed config interactive qualifies from .21.2; do not sanitize stored JSON in first variant. Absorbs `0.21.0__0.21.1.state.md:L30`, `0.21.1__0.21.2.md:L146`.

- Sources and absorbed entries: `v2026.9.7:hermes_state_schema.py:327-353,919-924`; `v2026.9.7:hermes_state_common.py:649-731`; `v2026.9.11:hermes_state_schema.py:375-401`; `v2026.9.11:hermes_state_common.py:41-48,759-837`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### state-version-advance

Damaged input (S07): the release handles “Bad UID progress with no done key” as follows: Integer conversion can raise; done-key presence bypasses it. Later rowid scan fixes text MAX, not invalid cursor. See `v1.0.2:persistence/sqlite/_schema.py:1316–1364`; the tool applies the target rule: Honor genuine done, resume valid chunks; never zero a bad cursor. Stop dependent layout and version advance. Successful repair leaves no hold; held back: datum only on unresolved input (State store ladder).

Damaged input (Q06): the release handles multiple version rows by reading the first row and later updating the whole table (`v0.22.3:hermes_state_schema.py:1006–1018,1136–1137`; `v1.0.2:persistence/sqlite/_schema.py:1147–1160,1344–1348`); the tool applies the target rule: Read all version rows as typed values before any store-family write, including permission or journal changes. Equal values are ordinary (still apply version validation and era gates); disagreement holds that store and its family bytes untouched and emits a damage diagnostic naming the physical store. Do not choose MAX, coerce types to equality, or normalize disagreement. Other stores are independent. Not a §4 notice.

- Introduced before 0.20.0. This is the **one shared stamp advance of all the numbered rungs above** and the entire body of the stamp-only bumps. No intermediate commits/versions, including 27–29. Needed: established `25 <= first_version < TO constant`, FTS5 available and applicable `<30` rung permits stamping. Verify stamp even when every row body matched zero rows; body predicates are independent of whether the final stamp can advance. Do not confuse `fts_storage_version` settlement with permission to stamp. Marker: persisted integer ≥ N proves at least the first release shipping N (but not DDL completeness).

|first|last|target N; change|source|
|---|---|---|---|
|0.20.0|0.20.1|25; no supported older stamped input|`v2026.8.3:S:924–933`|
|0.20.2|0.21.0|26, no numbered data body|`v2026.8.16:S:1155–1163`|
|0.21.1|0.21.5|30, conditional on single <30 result|`v2026.9.7:S:920–924,957–961`|
|0.21.6|0.22.1|31; no <31 block; UID pass independent|`v0.21.6:S:1110–1111`|
|0.22.3|0.23.0|32; record previously unversioned runtime ledger DDL, no <32 block|`v0.22.3:S:1136–1137`|
|0.23.1|0.23.5|33 after applicable retag|`v0.23.1:S:1124–1125`|
|0.23.6|0.23.6|34 after applicable adoption|`v0.23.6:S:1335–1336`|
|1.0.0|1.0.2|35 after applicable rebind|`v1.0.0:S:1341–1348`|

1. Branch on same saved current_version from the existing row. `fts_migrations_complete=True` unless applicable rung 30 returns false. If newer target, complete, FTS5, `UPDATE schema_version SET version=?` TO constant (whole table; normal DB has one row). Otherwise no UPDATE, no downgrade. FTS5 gate applies at floor already, **not** to no-row INSERT. Don't require opt-in optimize or completion of external-layout promotion. Capture `current_version` once at the tagged ladder entry after pre-rung repairs and pass that snapshot to every rung and the shared publisher; do not reread after an UPDATE fires a retained trigger (`v0.23.6:S:1143–1156,1260–1336`; `v1.0.2:S:1147–1160,1264–1348`).
2. Fixture for every row: prior supported stamp, no matching row work → N; repeat → no UPDATE. Absent FTS5 with existing stamp leaves it unchanged; same empty version table takes fresh branch. Inline-FTS skip does *not* hold main stamp. `v1.0.2:S:1147–1165,1316–1348`. Absorbs `0.20.1__0.20.2.stores.md:L50`; `0.21.0__0.21.1.state.md:L51`; `0.22.1__0.22.3.stores.md:L35`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`; `0.23.0__0.23.1.stores.md:L61`.

### state-title-unique

- Introduced before 0.20.0. Needed: missing `idx_sessions_title_unique`, irrespective of duplicates or stamp. Completion `CREATE UNIQUE INDEX … ON sessions(title) WHERE title IS NOT NULL`. A missing index with duplicate titles is a supported state, not permission to clear them all. No release marker from a particular resulting title.

|first|last|behaviour delta|source|
|---|---|---|---|
|0.20.0|0.21.5|On constraint failure clear duplicates with a greater same-title rowid; greatest rowid keeps base; retry.|`v2026.8.3:S:939–966`; `v2026.9.7:S:996–1018`|
|0.21.6|1.0.2|Source-ranked conflict repair with numbered title lineage and savepoint.|`v0.21.6:S:1172–1215`; `v1.0.2:S:75–89,1417–1461,1913–1918`|

1. Try index creation first. Call the target `sessions-duplicate-titles` row algorithm on constraint failure; retry the index within the same repair savepoint where applicable. Roll back the repair if the retry fails.
2. Fixture: duplicate X (older NULL-source, newer user, newest llm), existing X #3 → 0.21.6+: X, X #4, NULL; early variant: NULL,NULL,X. Multiple NULLs legal. Absorbs `0.20.0__0.20.1.stores.md:L84`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### state-file-generation

- Introduced 0.21.1. Needed: no `db_file_generation` key **or** PRAGMA application_id=0, not a mismatch between two nonzero values. Completion: row exists and persistent application_id nonzero. Presence of Hermes key (not arbitrary nonzero application_id) is a 0.21.1+ marker. Not store_instance_id; also applies to previously stamped stores.

|first|last|behaviour|source|
|---|---|---|---|
|0.21.1|1.0.2|Mint once per physical DB, first writer wins. 0.21.2 read-first optimization yields same data.|`v2026.9.7:H:906–937`; `v2026.9.11:H:959–999`; `v1.0.2:H:1113–1154`|

1. Candidate `uuid4().hex`; `INSERT OR IGNORE` key, reread. If persisted value truthy, take `str(value)` as token; existing empty/NULL key is **not replaced**, candidate remains for deriving header. If header zero set `(int(token[:8],16) & 0x7fffffff) or 1`; otherwise retain even mismatching nonzero header. Invalid nonempty nonhex plus zero has no valid derivation; don't guess/overwrite. Hermes catches sqlite errors not ValueError; report rather than silently stamping successful. Passive checkpoint best effort; strip lock/holder accounting and let engine checkpoint.
2. Fixtures: token `80000000abcdef` and zero → 1, same token; nonzero 17 retained even when new token minted. Compare format/derivation for minted tokens, not random value; no old token replacement on repeat. Absorbs `0.21.0__0.21.1.state.md:L42`.

**Spec crosswalk (additional absorbs).** The following are the state-open entries for all migration targets, in data order; within combined entries map CREATE/reconcile/deferred objects to `state-declared-schema`, task PK to `state-usage-primary-key`, fresh-row keys to `state-fresh-version`, the named JSON/FTS rungs to their corresponding `state-rung-*`, final integer to `state-version-advance`, titles to `state-title-unique`, file token to `state-file-generation`. Only the structural, not gateway/FTS-recovery/independent-backfill, portions are absorbed.

|spec|entries|
|---|---|
|`0.20.0__0.20.1.stores.md`|L56,L73–84,L182,L194–201|
|`0.20.1__0.20.2.stores.md`|L30,L50,L60,L91–92|
|`0.20.2__0.20.3.md`|L45,L114|
|`0.20.3__0.20.4.md`|L43,L80 (below floor),L117–128|
|`0.20.4__0.20.5.md`|L17,L92|
|`0.20.5__0.20.6.stores.md`|L66,L93|
|`0.20.6__0.21.0.stores.md`|L47,L69–71,L95–98|
|`0.21.0__0.21.1.state.md`|L30,L42,L50–51,L68–84|
|`0.21.1__0.21.2.md`|L45,L88,L142–149|
|`0.21.2__0.21.3.md`|L18,L44,L130|
|`0.21.3__0.21.4.stores.md`|L71,L96–99,L107,L112|
|`0.21.4__0.21.5.md`|L34,L122–123|
|`0.21.5__0.21.6.stores.md`|L32,L36,L70–71,L90–94|
|`0.21.6__0.21.7.md`|L89–97|
|`0.21.7__0.22.0.md`|L106–114|
|`0.22.0__0.22.2.md`|L72–82|
|`0.22.2__0.22.1.stores.md`|L30–39|
|`0.22.1__0.22.3.stores.md`|L35–45|
|`0.22.3__0.22.4.md`|L84–90|
|`0.22.4__0.22.5.md`|L78–88|
|`0.22.5__0.22.6.stores.md`|L26–34|
|`0.22.6__0.22.7.md`|L19|
|`0.22.7__0.23.0.md`|L20|
|`0.23.0__0.23.1.stores.md`|L53 (display revision trigger),L61 (rung 33)|
|`0.23.1__0.23.2.stores.md`|L42,L49,L75|
|`0.23.2__0.23.3.stores.md`|L15,L71|
|`0.23.3__0.23.4.md`|L19|
|`0.23.4__0.23.5.md`|L19,L101–114|
|`0.23.5__0.23.6.stores.md`|L29,L37,L45,L80–82|
|`0.23.6__1.0.0.stores.md`|L34–35,L42,L50,L81|
|`1.0.0__1.0.1.stores.md`|L15,L74–87,L155|
|`1.0.1__1.0.2.md`|L158–171,L183–184|

Independent SQL check: extracted `SCHEMA_SQL` and `DEFERRED_INDEX_SQL` as AST string expressions from `git show TAG:DDL_PATH` at all 33 tags; substituted only the literal `CRON_PRINCIPAL_ID='cron-owner'` where interpolated, executed the two strings on a fresh SQLite `:memory:` connection per tag, and compared `SELECT type,name,sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY name`. The 16 change points match the declared variants above. Out-of-script indexes, generated list-revision triggers, row bodies and file metadata were checked separately against source; no Hermes process or installation was used.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

## 4. Order within the area

Writable open, 1.0.2: **state-file-mode → state-journal-mode** (repeat permission check for visible sidecars) → **state-declared-schema** base → state-fts retired CJK cleanup → reconcile columns → gateway routing PK → **state-usage-primary-key** → state-backfills reset/delegate repair → finish **state-declared-schema** deferred indexes/triggers → state-backfills NULL-active repair → FTS probe/detach check → **state-fresh-version** OR existing row: **state-rung-33 → state-rung-34 → state-rung-35** → state-backfills UID pass → **state-rung-30 → state-version-advance** → **state-title-unique** → state-fts init/layout settlement → commit, refusal repair → **state-file-generation**. `v1.0.2:H:450–471,545–582`; `v1.0.2:S:1084–1169,1211–1348`. Earlier releases omit routines not yet introduced. Before separate post-init FTS settlement the FTS layout check is *before* existing-version publication (`v2026.9.7:S:926–961`); no implied dependence on successful inline optimization. Raw declared-schema-only consumers do not stamp, repair PKs or mint identities. Row-trigger installation before the ladder matters for revision counters. The declared routine has two phases; see §7 for atomic step composition.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|state-journal-mode|config and installation/host WAL policy|Read known effective setting before opening for write; no guessed filesystem or host-default conversion. `v0.23.2:hermes_state_wal.py:210–231,317–409`.|
|state-rung-30, state-version-advance|FTS objects, probe and rung completion|After messages-uid-backfill when carried. Stamp only on actual eligibility and successful/recognized skip; no dependency on optional whole-store optimization. `v1.0.2:persistence/sqlite/_schema.py:1316–1348`.|
|state-usage-primary-key|gateway routing PK repair in same store-open sequence|After routing-heal-primary-key, before sessions-reset-delegate-heal; this is a call-order edge, not a join on routing rows. `v1.0.2:persistence/sqlite/_schema.py:1094–1101`.|

## 5. Membership table

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|state-file-mode||||||||||0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|state-journal-mode|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.2|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|state-declared-schema|0.20.1|0.20.2|0.20.2|0.20.2|0.20.2|0.20.6|0.21.0|0.21.1|0.21.2|0.21.2|0.21.4|0.21.5|0.21.6|0.21.6|0.21.6|0.21.6|0.22.1|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.1|0.23.2|0.23.2|0.23.2|0.23.2|0.23.6|1.0.0|1.0.0|1.0.0|
|state-usage-primary-key|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|state-fresh-version|0.20.0|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.0|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|1.0.0|1.0.0|1.0.0|
|state-rung-33||||||||||||||||||||||||0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|0.23.6|0.23.6|0.23.6|
|state-rung-34|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|state-rung-35||||||||||||||||||||||||||||||1.0.0|1.0.0|1.0.0|
|state-rung-30||||||||0.21.1|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|
|state-version-advance|0.20.0|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|1.0.0|1.0.0|1.0.0|
|state-title-unique|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|state-file-generation||||||||0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|

## 6. Left to Hermes

|routine/class|still exists and accepts oldest output at 1.0.2?|impact if omitted / verdict|
|---|---|---|
|Damaged schema quarantine, backup, salvage/reopen — recovery|Yes, writable open still catches malformed-schema errors and attempts guarded repair (`v1.0.2:H:450–469`); trigger is damage, not old DDL.|Healthy upgraded DB needs none. Q01 stages only the automatic target recovery and rechecks it before dependent writes. Leave discretionary salvage to the operator.|
|Connection-time lock/backoff, read pools, pragma tuning, close/checkpoint — runtime|Yes; works with either journal mode, not a versioned row format (`v1.0.2:H:545–610`; `git grep -n wal_checkpoint v1.0.2 -- persistence/sqlite/_holder.py`).|No required persisted conversion lost. Engine checkpoints staged DB per DESIGN; no live-pool simulation. **leave**|
|Parsed reference schema JSON cache / read probe — derived|Yes, cache missing/stale/corrupt recomputes from canonical DDL (`v1.0.2:S:220–258,796–842`).|Neither cache nor a probe result proves conversion. **Pull in** the reached cache writer from 0.20.1 under `state-declared-schema`; **leave** runtime probing to Hermes.|
|Actual admissions/worker execution transitions, generation increments — runtime/in-flight|Yes; tables and constraints present even empty (`v1.0.2:D:311–366,397–405`; `git grep -n 'INSERT INTO runtime_epoch\|INSERT INTO conversation_generations' v1.0.2 -- persistence`).|Missing live work is normal; don't seed an epoch, replay a worker, increment a generation or manufacture a receipt. **leave** Spec: `0.22.1__0.22.3.stores.md:L64`, `0.22.2__0.22.1.stores.md:L40`.|
|Recovery: updater's post-update snapshot selection and epoch-safe restore (distinct from SQLite holder salvage)|`v1.0.2:hermes_cli/update_cmd_maint.py:592–657` still checks damaged SQLite but **no** longer restores the newest valid *historical* snapshot: requires verified same-run, same-home image, skips unreadable/unproven damage. `git diff v0.23.5 v0.23.6 -- hermes_cli/update_cmd_maint.py`. A damaged image can block later store steps; stop instead of reporting migration success or rolling valid later rows back.|Follow Q01 and preserve all preimages. Never reintroduce automatic rollback to an arbitrary old snapshot. Spec: `0.22.0__0.22.2.md:L26`, `0.22.1__0.22.3.stores.md:L27`, `0.22.3__0.22.4.md:L40`, `0.22.4__0.22.5.md:L39`.|

No retention, opt-in optimizer or FTS fail-open work is implied by a main-schema stamp; state-fts owns their classification. Gateway owns leases/routing/hygiene/heartbeats/delivery and optional hosted/topic schema. State-backfills owns unconditional NULL-active/reset corrections, display ordering, refusal and background UID filling. No CHECK rewrite on a lazy gateway table belongs in the core declaration routine.

## 7. Capabilities and engine gaps

- SQLite: introspection, transactional DDL, partial/expression indexes, UPSERT, recursive CTE, JSON functions including json_valid/json_set/json_extract/json_array_length; FTS5 and trigram for supported stamp path; writable_schema only for separate retired-FTS cleanup before rename. Runtime cannot infer unavailable FTS means a healthy existing DB may be stamped; DESIGN §7 preflight rather than fake success. No extension loading.
- `HomeView` (`engine/api.py:28–112`) lacks lstat, mode/ownership/link target facts, secure store-mode setter, original filesystem kind and header-mode reader. `writable()` is not a portable way to mutate a store's permission metadata or discover original FS. Preserve the mode of a permitted main symlink target; ELOOP refusal rules differ from ordinary overlay symlink-following. Commit/checkpoint must retain the selected journal mode and tightened POSIX mode, remove original sidecars atomically and retain original mode in baseline. A read-only probe's mode may not match the main header.
- `Step` has one apply call (`engine/api.py:180–191`), no inter-step result channel: coordinate phased declared reconciliation with external gateway/FTS/PK work, and communicate the `<30` boolean to the one final publisher via shared orchestration or revalidated result. Do not duplicate success in a new state_meta key. Detection/plan on pre-step data cannot treat a currently missing prerequisite table as definitive no-work for downstream steps. For malformed or unrepairable inputs use owed/error semantics (DESIGN §5 rule 7), not invented intermediate stamps.

## 8. Unknowns

- UNKNOWN original deployment SQLite build, filesystem WAL suitability and external/config overrides when not evidenced by installation. Identical rollback headers can require different target modes. Keep unresolved state and report `journal-mode: original SQLite/filesystem policy not established` rather than guessing from the upgrade host.
- UNKNOWN origin/release of feature-only unstamped fragments, malformed or contradictory multirow versions, same-name custom DDL; no reliable chronology for identical declarations. Do not treat lack of optional data as older-than-floor evidence. No inference of real session events from a table's presence.
