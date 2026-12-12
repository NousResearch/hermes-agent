# Catalogue: state-fts

## 1. Data in this area

`state.db`, **each-home**, already present before 0.20.0, still used at 1.0.2. Enumerate `ctx.homes`, root and named profiles; inspect the canonical store in each, not backups, snapshots, plugin databases or every `*.db`. No standalone FTS file. Sidecars belong to engine staging. `v2026.8.3:hermes_state.py:244-268`; `v1.0.2:persistence/sqlite/_schema.py:1080-1095,1136-1166`. Ordinary `idx_sessions_title_unique` and `idx_sessions_tool_names` are not FTS objects (`v1.0.2:persistence/sqlite/_schema.py:187`, `v1.0.2:persistence/sqlite/_schema_ddl.py:713`). There is **no fourth virtual table for bounded tools**: the word table and its writing projection change.

|Family (all inside that store)|First / last use within chain|Objects and source|
|---|---|---|
|Word `messages_fts` (W), substring `messages_fts_trigram` (T)|floor or earlier / still used|Each has `{family}_insert`, `_delete`, `_update` on `messages`; T optional. Legacy inline tables have private `_content`; FTS5 owns `_data`, `_idx`, `_config`, `_docsize`; external tables do not need `_content`. Qualify every suffix with the **whole family name**. T external view `messages_fts_trigram_src` already at floor; W external view `messages_fts_src` introduced 0.21.4. `v2026.8.3:hermes_state_common.py:402-521,538-610`; `v2026.9.21:hermes_state_common.py:708-790`; `v1.0.2:persistence/sqlite/_schema_ddl.py:1147-1185`.|
|Optional bigrams `messages_fts_cjk` (C)|floor or earlier / 0.23.0; retired on writable open from 0.23.1|`messages_fts_cjk_src`, three same-suffix triggers, FTS shadows. Uses native `cjk_unicode61`, not `trigram`. `v2026.8.3:hermes_state.py:1473-1530`; `v0.23.1:hermes_state_fts.py:165-224`. `lib/libfts5_cjk.so` is not migration data; do not install, execute or remove.|
|`state_meta(key,value)`|floor or earlier / still used|Text `fts_storage_version`; `fts_rebuild_high_water`, `fts_rebuild_progress`; C's independent `fts_cjk_rebuild_high_water`, `fts_cjk_rebuild_progress`, `fts_cjk_stale` through retirement. `fts_tool_full_content_high_water` written 0.21.1–0.21.3; some later layouts retain it. `fts_optimize_available` is an offer, not completion; `fts_stale` (from 0.20.1), `fts_rebuild_deferral` are recovery, not upgrades. `v2026.8.3:hermes_state_schema.py:855-933`; `v2026.8.13:hermes_state_schema.py:839-855`; `v2026.9.7:hermes_state_schema.py:269-319`; `v1.0.2:persistence/sqlite/_schema_ddl.py:961-966`.|
|`fts_v22_trash_*` plain tables|floor or earlier / still recognized|Demoted FTS shadows; later C retirement adds the exact names in §3. Presence blocks settlement, **not** normal transcript access. `v2026.8.3:hermes_state.py:2795-2826`; `v1.0.2:persistence/sqlite/_schema.py:1754-1830`.|

`fts-filter-trigram-sessions` is owned by state-schema as `state-rung-30`; no standalone step here.

## 2. Floor

`SELECT version FROM schema_version LIMIT 1` = 25 is floor, numeric <25 is below floor; not `PRAGMA user_version`, and not FTS storage version. Missing file, uninitialized version row or unavailable optional tokenizer does not prove age. A schema-25 store can keep its pre-v23 layout indefinitely. The old v10/v11 and v23 ladder branches are **not** supported-floor conversions. Source: `v2026.8.3:hermes_state_common.py:155-166,185-188,300-304`; `v2026.8.3:hermes_state_schema.py:641-704,855-933,971-1030`; `0.20.0__0.20.1.stores.md:L182,L194-L200`; `0.20.0__0.20.1.files.md:L153-L155`.

Read `SELECT type,name,sql FROM sqlite_master` plus individual `state_meta` rows. The following are the actual arguments after `CREATE VIRTUAL TABLE <name> USING fts5`; SQL comparison for the later registry collapses whitespace, strips spaces around `(),`, unquotes a double-quoted object name in the CREATE prefix, drops ` IF NOT EXISTS` and final `;` from reference DDL; **not** arbitrary semantic SQL equivalence (`v1.0.2:persistence/sqlite/_schema_ddl.py:1042-1107`).

|Layout|W arguments|T arguments and view|Meaning|
|---|---|---|---|
|Old single-column external|`(content,content=messages,content_rowid=id)`|`(content,content=messages,content_rowid=id,tokenize='trigram')`|Older physical shape; Hermes's legacy predicate is simply *W exists and stored SQL lacks literal `tool_name`*, so includes this as well as inline. Not proof main stamp <25.|
|Inline|`(content)`|`(content,tokenize='trigram')`; no source views required|Private concatenated text, including tool rows on both. `fts_storage_version` normally absent/0. Healthy inline is never automatically externalized.|
|External v1|`(content,tool_name,tool_calls,content='messages',content_rowid='id')`|`(content,tool_name,tool_calls,content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram')`; view selects id, role, content, tool_name, tool_calls from messages where role <> 'tool'|Normal new floor DDL; settled marker `'1'` but may be unstamped. V1 T recognized by `tool_calls` in lowercased stored T SQL, **not** by its source name.|
|External v2 (0.21.1)|Same raw W; bounded triggers refer to `fts_tool_full_content_high_water`|`(content,tool_name,content='messages_fts_trigram_src',content_rowid='id',tokenize='trigram')`; source joins sessions and excludes classes below|Stamp `'2'` if eligible. On existing v1 T, IF NOT EXISTS doesn't remove its third column. V1→v2 T replacement is opt-in.|
|External v3 (0.21.4)|`(content,tool_name,tool_calls,content='messages_fts_src',content_rowid='id')`|As v2 for fresh T; a v1 T can coexist with a v3 W|Recognize base view SQL as well as W SQL. Role-based 8192-character projection, no moving threshold. A stamp `'3'` is **not proof** of this layout, T population, or no remaining conversion.|

DDL authority: `v2026.8.3:hermes_state_common.py:402-452,466-521,549-610`; `v2026.8.3:hermes_state.py:1473-1530,2247-2279`; `v2026.9.7:hermes_state_common.py:214-236,553-623,649-731`; `v2026.9.21:hermes_state_common.py:708-790`; all eight normalized table declarations `v1.0.2:persistence/sqlite/_schema_ddl.py:1067-1085`. C SQL: three columns `content,tool_name,tool_calls`, `content='messages_fts_cjk_src',content_rowid='id',tokenize='cjk_unicode61'`; C view selects same five fields/filter as floor T. Absence of C, an incomplete frontier, live legacy UPDATE triggers or trash can all occur at floor. No FTS-only older-than-floor discriminator.

## 3. Routines

**Common fields for every entry:** datum/scope = `state.db` / each-home; trigger = writable open unless marked progressive. If canonical schema not present yet, depend on the state-schema owner, not a second store creator. Use datum-specific later evidence before applying earlier variants. `needed` below refers to work with a determinate result, not a repeatable failed probe or `CREATE IF NOT EXISTS` on existing objects. Strip logger, holder flags, process/admission locks, warning counters, clocks and pacing; keep persisted consequences. Stopped-means-stale: none except the specified rebuild admissions (exclusive staged store, no live competitors; do not fabricate deferral). Non-determinism: none in logical output; compare DDL, keys, MATCH/docsize membership, not segment bytes, timing or physical row layout. Never-guess: use actual canonical SQL rows and recorded frontier, never another profile's settings, host extension or tokenizer substitution. General verification for all entries: in RELEASES order `git ls-tree -r <tag>`; `git grep -l 'def <symbol>(' <tag> -- 'hermes_state*.py' 'persistence/sqlite/*.py'`; `git show <tag>:<owner>` function-range SHA-256, `git diff <A>:<oldpath> <B>:<newpath>` and `git log --oneline A..B -- <owner>` at changes. DDL templates and their interpolated predicates matter separately. Spec aliases in **absorbs** refer also to the carried entries cross-indexed after §4.

### fts-retire-cjk

Damaged input (F06): the release handles “Bad cursor or occupied trash destination” as follows: Recognized interrupted teardown can continue; malformed progress or a conflicting rename can stall or fail. See `v1.0.2:persistence/sqlite/admin/_maintenance.py:180`; the tool applies the target rule: Resume tagged recognized progress; stop at nonprogress, preserve old names and working cursor, no overwrite or unconditional optimizer. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent layout).

- Introduced 0.23.1; last carried 1.0.2. Needed: **any** `sqlite_master.name` in `{C,C_src,C_insert,C_delete,C_update,C_content,C_data,C_docsize,C_idx,C_config}` (C = full table name above). No type condition in initial probe; keys alone, `.so` or trash alone are false. Completion: no such object; after actual retirement no three C keys. Marker: specifically named demoted C shadows are evidence of retirement, absence alone proves nothing.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.23.1|1.0.2|Atomic catalogue retirement *without loading the tokenizer*.|`v0.23.1:hermes_state_fts.py:165-224`; `v0.23.1:hermes_state_schema.py:914-925`|

1. After core CREATE (state_meta exists), **before any table rename/rebuild**, reuse caller transaction or own `BEGIN IMMEDIATE`; recheck presence. Drop three C triggers, then `DROP VIEW IF EXISTS messages_fts_cjk_src`; delete only three keys `fts_cjk_stale`, `fts_cjk_rebuild_high_water`, `fts_cjk_rebuild_progress`.
2. `PRAGMA writable_schema=ON`; `DELETE FROM sqlite_master WHERE type='table' AND name='messages_fts_cjk'`; `PRAGMA writable_schema=RESET`. Do not issue `DROP TABLE C` (tokenizer dependency/large page deletion). `PRAGMA legacy_alter_table=ON`; for suffix **content,data,docsize,idx,config** in order, if exact ordinary table exists `ALTER TABLE messages_fts_cjk_<suffix> RENAME TO fts_v22_trash_messages_fts_cjk_<suffix>`; `finally` set legacy_alter_table OFF. Commit/rollback owned transaction. No base stamp or trash purge; collision is a failed transaction, not license to overwrite.
3. Fixture: C + four real shadows + triggers + keys, T unavailable, one unrelated similarly prefixed table. Exact four renames preserving rows, unrelated table untouched, no active C. Marker-only input unchanged; destination collision leaves preimage. Verified also `git show 8b216354d24`; absorbs `0.23.0__0.23.1.stores.md:L42`.

### fts-bound-tool-output

Fresh branch (FRESH.md §3, State: one open, then settlement): Reopen the empty store as needed to settle the tagged layout under the actual capability gates. Accept `fts_tool_full_content_high_water='0'` only as a fresh seed for 0.21.1–0.21.3. Let SQLite initialize native shadows; do not invent postings, CJK support or rebuild work.

- Introduced 0.21.1; last carried 0.21.3. 0.21.4 stops writing the id threshold; external W is realigned based on SQL, inline is not forced into v3. Needed: FTS-capable, not `fts_stale`, no **row** for `fts_tool_full_content_high_water`, no later evidence, W-present guard below. Completion/marker: text MAX id at transition; presence not value. Order: in FTS init before trigger-gap bootstrap; retain pre-change gap information across the two steps.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.1|0.21.1|Can create W even if absent. With missing W + existing messages + intact T triggers this can suppress the later bootstrap; don't invent a rebuild.|`v2026.9.7:hermes_state_schema.py:269-319,1020-1056`|
|0.21.2|0.21.3|Return when base table absent; later admitted bootstrap owns initial DDL and high-water stamp.|`v2026.9.11:hermes_state_schema.py:333-367,418-432,1139-1172`|

1. Select all three W triggers; add three T triggers only if inline and T exists. Remember `W existed AND messages not empty AND any selected trigger absent`. In `SAVEPOINT bounded_tool_fts` upsert `str(COALESCE(MAX(messages.id),0))`; drop selected triggers; apply complete statements of external W or legacy W + present legacy T DDL. Release; rollback-to/release on exception. Full trigger-gap rebuild later **restamps** MAX, then rebuilds both supported families; usually no rewrite of historic rows.
2. `CASE WHEN role='tool' AND id > boundary THEN substr(COALESCE(content,''),1,8192) ELSE content END`, same old/new projection, names/calls intact, legacy concatenates coalesced strings. Exact expressions/default for absent threshold: `v2026.9.7:hermes_state_common.py:216-236,553-623,758-815`. Fixture long tool at ID 5, threshold absent: key `'5'`, suffix searchable in old row, not newly inserted long tool 6, canonical text unchanged. Empty → `'0'`; existing marker → no rewrite. Absorbs `0.21.0__0.21.1.state.md:L36,L53,L58`; `0.21.1__0.21.2.md:L90,L99`; `0.21.3__0.21.4.stores.md:L85`.

### fts-align-word-source

Damaged input (F06): the release handles “Bad cursor or occupied trash destination” as follows: Recognized interrupted teardown can continue; malformed progress or a conflicting rename can stall or fail. See `v1.0.2:persistence/sqlite/admin/_maintenance.py:180`; the tool applies the target rule: Resume tagged recognized progress; stop at nonprogress, preserve old names and working cursor, no overwrite or unconditional optimizer. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent layout).

- Introduced 0.21.4; last carried 1.0.2. Needed: FTS5, non-stale, known nonlegacy W and (raw W or existing stale W view or retired marker), with span-specific restrictions below. W absent → bootstrap; W pointing to correct view with view absent is not *stale view* in this test (normal DDL creates missing view). Completion: correct W primary declaration + `messages_fts_src` SQL, no retired key following successful alignment. A matched W/view proves ≥0.21.4, not the latest alignment variant. Order: before base DDL/trigger-gap measurement.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.4|0.22.1|Only existing W with `tool_name` but without literal `messages_fts_src` in its SQL. No registry/current-view-body test. Rebuild W only; clears shared frontier even if T incomplete, deletes retired threshold and immediately stamps `'3'` even with v1 T. Empty uses savepoint around helper calling executescript (see §7).|`v2026.9.21:hermes_state_schema.py:282-293,342-379`|
|0.22.3|0.23.2|Only registered W; also replace existing noncanonical view. Rebuild pending T too if W populated, detach T triggers if unusable. No unconditional `'3'` here. Marker alone doesn't force alignment. Empty savepoint as above.|`v0.22.3:hermes_state_schema.py:351-403,1023-1048`; `v0.22.3:hermes_state_fts.py` (locate `base_index_recognised`, `base_source_view_is_stale`)|
|0.23.3|1.0.2|Even fully aligned W/view with *any* retired threshold row requires a new rebuild. Atomic reassessment and swap.|`v0.23.3:persistence/sqlite/_schema.py:406-484`|

1. Apply §2 registry comparison. For recognized nonlegacy W, layout off iff stored W SQL lacks `messages_fts_src` or **existing** view's normalized SQL differs from target. If neither, test existence of `fts_tool_full_content_high_water` (not numeric value). No work on foreign/future definition. Under admitted `BEGIN IMMEDIATE` recheck need and population; empty needs no admission. Drop three W triggers, drop W table; drop `messages_fts_src` **only if stale**.
2. Execute v3 W DDL complete statement by complete statement, **no implicit commit**. View selects id, `CASE WHEN role='tool' THEN substr(COALESCE(content,''),1,8192) ELSE content END AS content`, tool_name, tool_calls from messages. Old/new trigger values use same projection. If messages exists, full W `'rebuild'`; if also shared high-water exists: probe T, rebuild when usable, drop only three T sync triggers if unusable, do nothing if absent. Delete shared high-water/progress and retired threshold. No stamp write here. `v1.0.2:persistence/sqlite/_schema.py:407-485`.
3. Fixture: raw W with long old tool containing suffix token, v1 T, schema already current. W loses suffix (raw message does not); T remains v1. In first variant stamp `'3'`, later no new stamp over drift. Already-aligned W + stale view: redoes from .22.3; aligned W + threshold `'0'`: redoes only from .23.3. Partial T + frontier → completed in .22.3+; T with missing tokenizer → detached, not erased. Unknown W with tool_name but foreign source is no longer replaced from .22.3. Absorbs `0.21.3__0.21.4.stores.md:L38,L74,L85`; `0.23.2__0.23.3.stores.md:L52-L53`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.1__0.22.3.stores.md:L55`; `0.22.3__0.22.4.md:L99`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### fts-reconcile-search-schema

Damaged input (F04): the release handles “Broken index or orphan shadows” as follows: Known stale layout can rebuild or detach for fail-open; structural damage can escape recovery. See `v1.0.2:persistence/sqlite/_schema.py:573–728`; the tool applies the target rule: Stage tagged stale recovery, detach only recognized objects, preserve messages and deferred recovery state. Unknown collision stops destructive DDL and dependent stamp. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent rung).

**Inputs (F04).** Installation data: index definitions and shadows. Release constants: fail-open and rebuild paths. Machine facts: none beyond the shared writer. `v1.0.2:persistence/sqlite/_schema.py:573` · `v1.0.2:persistence/sqlite/_schema.py:1692` · `v1.0.2:persistence/sqlite/_schema_ddl.py:1147` · `v1.0.2:persistence/sqlite/_state/repair.py:1160`. `v1.0.2:persistence/sqlite/_schema.py:652-669` · `v1.0.2:persistence/sqlite/_schema.py:728`. If the target cannot resolve the affected input, preserve it and report the scoped F04 error, not a §4 notice.

- Introduced before 0.20.0; last carried 1.0.2. Needed: eligible W or T table/source view missing or sync-trigger name missing on a usable family, or no FTS5 and active W/T sync triggers (remove, not create). Use target's existing-layout branch, not exact-trigger-body drift as a blanket repair. `fts_stale` is handled by recovery, never blindly reattach. Completion: selected declarations exist and the warranted population pass finished; optional family may be absent. Layout-specific DDL is evidence per §2; trigger completeness alone is not release evidence.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.20.0|Six-name combined pre-DDL trigger count; inline retains both private tables, else external v1.|`v2026.8.3:hermes_state_schema.py:219-294,971-1030`|
|0.20.1|0.20.5|Detached stale branch no longer eligible for ordinary ensure. Combined count still rebuilds W on every open on a build lacking T if T triggers absent; not an outstanding conversion after W populated.|`v2026.8.13:hermes_state_schema.py:1191-1248`|
|0.20.6|0.20.6|Separate missing W vs missing **enabled** T trigger count, admitted rebuild; absent unsupported T no longer reindexes W.|`v2026.8.27:hermes_state_schema.py:1370-1439`|
|0.21.0|0.21.0|Probe distinguishes UTF-8 decode failures (including OperationalError text) from absence, leaves unreadable index alone.|`v2026.8.31:hermes_state_schema.py:387-425,1380-1473`|
|0.21.1|0.21.1|V2 W/T DDL, T two columns, excludes cron/delegates; full rebuild stamps tool threshold; include remembered bounded-migration gap.|`v2026.9.7:hermes_state_schema.py:369-385,1020-1056`; `v2026.9.7:hermes_state_common.py:553-623,649-731,758-815`|
|0.21.2|0.21.3|Safe JSON T predicate; base gap includes orphan recovery signal, initial DDL+rebuild under admission, not merely final rebuild.|`v2026.9.11:hermes_state_schema.py:1133-1191`; `v2026.9.11:hermes_state_common.py:41-48,775-837`|
|0.21.4|1.0.2|V3 W/source, stable prefix expression, no full-rebuild threshold restamp; T unchanged. C has its own tokenizer/ensure lifecycle until retirement, but this shared initializer also owns C in shared-stale trigger detach and orphan shadow-family cleanup (`v0.23.0:hermes_state_schema.py:224–228,995–1004,1257–1265`). The capability-only no-FTS5 branch calls the W/T detach, not the all-family helper.|`v2026.9.21:hermes_state_schema.py:1160-1225`; `v2026.9.21:hermes_state_common.py:708-790,833-895,922-978`|

1. At FTS capability probe (`CREATE VIRTUAL TABLE temp._hermes_fts5_probe USING fts5(x)`; drop), no FTS5: remove the six W/T triggers, leave canonical rows, views, tables, shadows; skip FTS init and existing main-version advancement. Fresh main-version insert is independent. Post-stale-key versions disconnect on that key (§6). Ordinary supported path chooses inline iff existing W SQL lacks `tool_name`. Source: `v1.0.2:persistence/sqlite/_schema.py:285-307,1136-1166,1599-1613`. Missing T tokenizer alone is not missing FTS5: leave W operational. An attempted external T CREATE may already have created its view before vtable failure.
2. Remember W/T missing triggers **before** their DDL. Orphan repair is a recovery prerequisite, not a blanket shadow purge. Ensure W then T; probe first (true=queryable, false=absent, None=unavailable; other DB errors not absence), execute named `IF NOT EXISTS` objects. For inline create only W, T and their six triggers; for external add `T_src`, and at v3 also `W_src`. No replacement of surviving narrow triggers by text diff, no automatic v1 T replacement. If W failed, stop. A base gap or usable T gap requires a rebuild of W **and all usable T**, not just missing family. If no gap do not rebuild. Exact algorithms `v1.0.2:persistence/sqlite/_schema.py:523-570,1463-1520,1665-1681`; exact trigger/projection SQL `v1.0.2:persistence/sqlite/_schema_ddl.py:775-853,897-959,980-1036`.
3. External: `INSERT INTO <family>(<family>) VALUES('rebuild')` from the **actual** external source; delete shared progress pair. Inline: `DELETE FROM <family>` then insert `rowid=id, content=COALESCE(content,'')||' '||COALESCE(tool_name,'')||' '||COALESCE(tool_calls,'')` from **all** messages, even tool rows and for both families. Historical full inline rebuild uses full text even when new inline writes bound tool text. External DDL gates every write by `id > COALESCE(CAST(high_water AS INTEGER),-1) OR id <= COALESCE(CAST(progress AS INTEGER),-1)` (scalar key subqueries); delete uses FTS `'delete'` with old tokens, update deletes old then adds new. Inline uses rowid DELETE. No NULL-to-empty normalization except where DDL explicitly does it.
4. Fixtures: drop one W trigger over populated external v1, include user text with NULL tool fields and long tool. Expect both usable indexes rebuilt; at floor T includes only non-tool; latest T on current DDL excludes additional sessions. Drop one inline T trigger; expect both private indexes contain concatenated strings, **no external view added**. No T capability + W intact: from .20.6 no W rebuild. No FTS5 + live W/T triggers: no postings synthesized. Order: after optional alignment/bounded swap, before narrowing. Absorbs `0.20.0__0.20.1.stores.md:L85`, `0.20.5__0.20.6.stores.md:L94`, `0.20.6__0.21.0.stores.md:L96,L123-L124`, `0.21.0__0.21.1.state.md:L53,L58`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.1__0.22.3.stores.md:L55`; `0.22.3__0.22.4.md:L99`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### fts-reconcile-cjk

- Introduced before 0.20.0; last carried 0.23.0. At 0.23.1 the exact opposite runs: retire even a complete or tokenizer-less family. Needed offline: external base eligible, C present and ≥1 named C trigger live, tokenizer unavailable; no work solely because C missing. On capable Hermes: missing C/view or missing trigger on nonstale C. Completion: C missing is valid; disabled existing C has no sync triggers after actual detach and stale key `'1'`; capable C created with triggers (pending may be unservable). No unique release marker. Order after supported base bootstrap, before narrowing.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.20.6|Env bridge `HERMES_CJK_FTS`, optional `HERMES_FTS5_CJK_SO`; unavailable branch outside caught presence-check errors.|`v2026.8.3:hermes_state.py:1473-1568,2310-2424`|
|0.21.0|0.21.2|Presence probe and tokenizer-less branch catch OperationalError; degrade to trigram/LIKE rather than abort.|`v2026.8.31:hermes_state.py:5519-5635`|
|0.21.3|0.23.0|Routed profile reads `sessions.cjk_fts` from its config; unrouted env bridge as before. Disabled strings 0/false/off/no (strip and lowercase); otherwise default enabled, not proof library is loadable.|`v2026.9.14:hermes_state_common.py:26-43`; `v2026.9.14:hermes_state_fts.py:99-126,242-317`|

1. Never load a supplied `.so`. Not loaded + C absent → nothing. Not loaded + C present + live named trigger(s): upsert `fts_cjk_stale='1'` **first**, drop only live C triggers. Not loaded + no live → no new stale key. Keep view/table/shadows/frontiers. Report owed native work only if applicable (§6); never create substitute bigrams. Do not copy release's loader.
2. Reference capable branch: execute C table/view DDL in §2. For newly created C clear old stale row; if at least one `role <> 'tool'` row, upsert `fts_cjk_rebuild_high_water=str(COALESCE(MAX(id),0))` across **all** messages and `fts_cjk_rebuild_progress='0'`; tool-only/empty gets no markers. Existing stale **row**, regardless value → don't install triggers or serve. Otherwise install 3 triggers using C-specific frontier; serve only if no C high-water. OperationalError on ensure → unavailable. Fixture live C with frontier `'8','4'`: offline retains both, writes stale and removes three triggers. Fixture C absent never creates native C offline. Absorbs `0.20.0__0.20.1.stores.md:L86,L200`, `0.20.6__0.21.0.stores.md:L97,L125`, `0.21.2__0.21.3.md:L67,L79,L136`.

### fts-narrow-update-triggers

- Introduced before 0.20.0; last carried 1.0.2. Needed: W enabled and `type='trigger'` for a selected update name, with whitespace-collapsed uppercase SQL **containing** `AFTER UPDATE ON ` and **not containing** `AFTER UPDATE OF `. Empty/NULL SQL false. Already-narrow but different body isn't matched. Completion: no selected broad trigger; no independent release marker. Order after ensures; no historic reindex solely for OF.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.21.0|W + inline T: OF content, tool_name, tool_calls; external T and C also role. C candidate only external.|`v2026.8.3:hermes_state_schema.py:85-218`; `v2026.8.3:hermes_state_common.py:402-610`|
|0.21.1|0.21.1|Reinstalled W and inline T now include role and id-bounded tool clause; external T only content,tool_name,role; v2 session predicate.|`v2026.9.7:hermes_state_schema.py:224-265`; `v2026.9.7:hermes_state_common.py:553-815`|
|0.21.2|0.21.3|Reinstalled T has safe JSON predicate.|`v2026.9.11:hermes_state_common.py:775-837`; `v2026.9.11:hermes_state_schema.py:235-275`|
|0.21.4|0.23.0|Reinstalled base/inline triggers use stable prefix instead of threshold.|`v2026.9.21:hermes_state_common.py:708-790,922-978`; `v2026.9.21:hermes_state_schema.py:238-281`|
|0.23.1|1.0.2|C no longer a candidate (retired before this).|`v0.23.1:hermes_state_schema.py:237-270`|

1. Select `messages_fts_update`, `messages_fts_trigram_update` (+ pre-retirement external `messages_fts_cjk_update`). Drop matched names only; re-ensure chosen W/T DDL. `v1.0.2:persistence/sqlite/_schema.py:310-338`.
2. Historically if C update actually dropped, call C ensure; if missing/still broad, set unavailable, upsert `fts_cjk_stale='1'`, drop residual C update; quarantine then rethrow on raised ensure. Fixture previously broad T (and eligible C for old variants): only matched trigger(s) replaced/quarantined, rowids unchanged, metadata-only UPDATE no longer invokes selected trigger. Absorbs `0.20.0__0.20.1.stores.md:L87`, `0.21.3__0.21.4.stores.md:L111`, `0.23.0__0.23.1.stores.md:L115`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.1__0.22.3.stores.md:L55`; `0.22.3__0.22.4.md:L99`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### fts-stamp-layout

Damaged input (F06): the release handles “Bad cursor or occupied trash destination” as follows: Recognized interrupted teardown can continue; malformed progress or a conflicting rename can stall or fail. See `v1.0.2:persistence/sqlite/admin/_maintenance.py:180`; the tool applies the target rule: Resume tagged recognized progress; stop at nonprogress, preserve old names and working cursor, no overwrite or unconditional optimizer. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent layout).

Damaged input (F04): the release handles “Broken index or orphan shadows” as follows: Known stale layout can rebuild or detach for fail-open; structural damage can escape recovery. See `v1.0.2:persistence/sqlite/_schema.py:573–728`; the tool applies the target rule: Stage tagged stale recovery, detach only recognized objects, preserve messages and deferred recovery state. Unknown collision stops destructive DDL and dependent stamp. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent rung).

Damaged input (S07): the release handles “Bad UID progress with no done key” as follows: Integer conversion can raise; done-key presence bypasses it. Later rowid scan fixes text MAX, not invalid cursor. See `v1.0.2:persistence/sqlite/_schema.py:1316–1364`; the tool applies the target rule: Honor genuine done, resume valid chunks; never zero a bad cursor. Stop dependent layout and version advance. Successful repair leaves no hold; held back: datum only on unresolved input (State store ladder).

Left for Hermes (F02): Retain trash and withhold the layout stamp while it remains. The optimizer drains historical and retired C shadows independently of ordinary search.

Fresh branch (FRESH.md §3, State: one open, then settlement): Reopen the empty store as needed to settle the tagged layout under the actual capability gates. Accept `fts_tool_full_content_high_water='0'` only as a fresh seed for 0.21.1–0.21.3. Let SQLite initialize native shadows; do not invent postings, CJK support or rebuild work.

- Introduced before 0.20.0; last carried 1.0.2. Needed: FTS5 and eligible settled layout per variant, different/missing `fts_storage_version` (never lower later evidence). Completion: text `'1'`, `'2'`, or `'3'`; excluded layout retains previous value, including absent. This is bookkeeping, not a conversion of postings. Release markers: `'2'` from .21.1, `'3'` from .21.4; no finer-grained inference.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.21.0|Existing-version branch, before FTS init; allow non-inline, stamp 1.|`v2026.8.3:hermes_state_schema.py:649-667,894-918`|
|0.21.1|0.21.3|Also exclude old T declaring tool_calls; stamp 2.|`v2026.9.7:hermes_state_schema.py:926-955`|
|0.21.4|0.22.1|Same pre-init settlement gating, stamp 3. Alignment has its own unconditional writer (even if settlement excluded T).|`v2026.9.21:hermes_state_schema.py:342-366,1080-1095`|
|0.22.3|1.0.2|Single open-time writer **after init**, including fresh store; nonstale, exact current W/T declarations and W view.|`v0.22.3:hermes_state_schema.py:1020-1048`|

1. Reject if detached, `fts_layout_current` false, shared high-water row exists (even `'0'`), any literal `fts_v22_trash_` prefixed table, or messages nonempty AND `messages_fts_docsize` exists but empty (probe OperationalError → false for this last exclusion). No test on C markers, lone shared progress row, T view SQL or T doc count. Registry compares **present** W/T; absent T allowed; absent W makes view test unnecessary. If passes and key not exactly desired string, upsert. `v1.0.2:persistence/sqlite/_schema.py:1171-1193,1754-1765,1848-1857`; `v1.0.2:persistence/sqlite/_schema_ddl.py:1128-1144`.
2. Re-evaluate settlement after completed pending work as next clean open would; never stamp through trash. Fixture split W-v3/T-v1 over populated history: first alignment variant can write 3; current settlement does not change it. Otherwise settled v3 + empty W docsize + messages → leave unstamped; add one indexed row → eligible. No per-document completeness implied. Absorbs `0.20.0__0.20.1.stores.md:L83,L199`, `0.21.0__0.21.1.state.md:L52,L58`, `0.21.3__0.21.4.stores.md:L74,L105`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.1__0.22.3.stores.md:L55`; `0.22.3__0.22.4.md:L99`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### fts-finish-rebuild

Damaged input (F06): the release handles “Bad cursor or occupied trash destination” as follows: Recognized interrupted teardown can continue; malformed progress or a conflicting rename can stall or fail. See `v1.0.2:persistence/sqlite/admin/_maintenance.py:180`; the tool applies the target rule: Resume tagged recognized progress; stop at nonprogress, preserve old names and working cursor, no overwrite or unconditional optimizer. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent layout).

**Inputs (F06).** Installation data: progress and trash objects. Release constants: maintenance guards. Machine facts: none beyond the shared writer. `v1.0.2:persistence/sqlite/admin/_maintenance.py:180` · `v1.0.2:persistence/sqlite/_schema.py:1779` · `v1.0.2:persistence/sqlite/_schema.py:392`. If the target cannot resolve the affected input, preserve it and report the scoped F06 error, not a §4 notice.

Fresh branch (FRESH.md §3, State: one open, then settlement): Reopen the empty store as needed to settle the tagged layout under the actual capability gates. Accept `fts_tool_full_content_high_water='0'` only as a fresh seed for 0.21.1–0.21.3. Let SQLite initialize native shadows; do not invent postings, CJK support or rebuild work.

- Trigger: progressive, **already claimed** external backfill only. Introduced before 0.20.0; last carried 1.0.2. Needed: eligible external W + existing `fts_rebuild_high_water` and runnable integer cursor or a finishable zero/terminal frontier for that span. No timer is required or implied; the task requests completion of pending index population, **not** initiation/completion of the surrounding opt-in storage optimizer. Actual normal missing-trigger bootstrap is synchronous, not chunked. Source/callers `git grep -n 'fts_rebuild_step' <tag> -- '*.py' ':!tests'`; `v2026.8.3:hermes_state.py:2809-2817`; `v1.0.2:persistence/sqlite/admin/_maintenance.py:144-165,180-245,565-632`. Completion: both shared keys absent *after* finish, or cleared by appropriate full rebuild. No release marker.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.21.0|500-id windows, full raw W values; T all non-tool with name+calls; positive frontier required to finish. OperationalError returns retry.|`v2026.8.3:hermes_state_search.py:96-158,202-268`|
|0.21.1|0.21.1|W chunks still full; W boundary sweep truncates tool only for id > **rebuild** high-water; T only content/name and session-filtered; finish shared zero-water too.|`v2026.9.7:hermes_state_search.py:194-244,254-326`|
|0.21.2|0.21.3|T chunk and sweep now use safe JSON.|`v2026.9.11:hermes_state_search.py:196-245,269-327`; `v2026.9.11:hermes_state_common.py:41-48,759-772`|
|0.21.4|0.22.5|Always prefix tool content in W chunk and boundary sweep, regardless of ID.|`v2026.9.21:hermes_state_search.py:209-269,292-350`|
|0.22.6|1.0.2|Next window by row count, adaptive; failed transaction raises instead of endless retries. Same logical final set.|`v0.22.6:hermes_state_search.py:381-479`; `v1.0.2:persistence/sqlite/admin/_maintenance.py:159-176,180-245`|

1. Do **not** seed from MAX on ordinary open. Foreground demotion seeds `high_water=str(COALESCE(MAX(id),0)), progress='0'` before initial external ensure; later live inserts beyond that bound are already independently indexed. After open routines, if no shared high-water or W unavailable, stop. Read `H=int(value)`. In `BEGIN IMMEDIATE` re-read progress; if missing or `P=int(value)>=H` go to finish test. Else find nth next id (`id>P AND id<=H ORDER BY id LIMIT 1 OFFSET chunk-1`); `U=nth id` or H for short/empty final window. Earlier: `U=min(P+500,H)`. First newer chunk is 500 rows; dynamic sizing affects pacing only (50..100000). No `OFFSET` pagination across the whole history.
2. In same transaction insert W `(rowid,content,tool_name,tool_calls)` from messages `P<id<=U` using variant projection; insert usable T `(rowid,content,tool_name)` from same range joined to eligible sessions (v1 additionally tool_calls, no session join). No C write. Update progress to `str(U)` **in this transaction**; commit. Repeat while `U<H`. No anti-join inside chunk, so never rewind a partly populated index arbitrarily.
3. Terminal test: `H<=0` (from .21.1 for shared only) or status non-NULL and `int(progress or 0)>=H` with positive H. In a write txn re-read H; insert only missing rowids in `(H-1000,H+1000]` using same family-specific sweep and `NOT EXISTS (SELECT 1 FROM <family>_docsize d WHERE d.id=m.id)`. Delete both shared keys. Stop when keys removed. Check durable predicate, not bool return: old zero-water, missing progress with positive H, malformed text, persistent SQL errors may not finish. Preserve retry/owed without busy-loop; recovery/explicit reseed is **not** ordinary open. Never mark gap complete. `v0.23.1:hermes_state_search.py:325-367,369-436`; `v1.0.2:persistence/sqlite/admin/_maintenance.py:180-245,331-388`.
4. Fixture: split history ids 1,3,2000,2002; H=2000,P=1; id 1 indexed; maybe post-boundary 2002 missing. Finish indexes 3 and 2000, sweep restores eligible 2002 once; preexisting indexed 1 not inserted twice. Use roles tool and cron to distinguish each projection; `H=P=0` leaves old keys vs clears from .21.1. Order after synchronous bootstrap/alignment (they may already clear keys); settlement can then recheck. Absorbs `0.20.0__0.20.1.stores.md:L123,L129,L200`; `0.23.0__0.23.1.stores.md:L116`.

### fts-finish-cjk-rebuild

Damaged input (F06): the release handles “Bad cursor or occupied trash destination” as follows: Recognized interrupted teardown can continue; malformed progress or a conflicting rename can stall or fail. See `v1.0.2:persistence/sqlite/admin/_maintenance.py:180`; the tool applies the target rule: Resume tagged recognized progress; stop at nonprogress, preserve old names and working cursor, no overwrite or unconditional optimizer. Successful repair leaves no hold; held back: datum only on unresolved input (Index and dependent layout).

Fresh branch (FRESH.md §3, State: one open, then settlement): Reopen the empty store as needed to settle the tagged layout under the actual capability gates. Accept `fts_tool_full_content_high_water='0'` only as a fresh seed for 0.21.1–0.21.3. Let SQLite initialize native shadows; do not invent postings, CJK support or rebuild work.

- Trigger progressive; introduced before 0.20.0; last carried 0.23.0. Needed in Hermes: W enabled, custom tokenizer loaded, C high-water present and runnable cursor; **not executable offline**. When capability unavailable, return false, retain cursor and C, owe eligible work instead; never replay with trigram. At 0.23.1 retirement supersedes, not a reason to synthesize C postings. Completion: own two keys deleted by finish; no release marker. Order after C ensure/shared population; never share its frontier.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.22.5|Positive H, 500-id windows; separate C-only insert and boundary sweep; errors may return retry.|`v2026.8.3:hermes_state_search.py:270-358`|
|0.22.6|0.23.0|Row-count windows, same positive-only finish, propagate chunk failure.|`v0.22.6:hermes_state_search.py:381-409,425-479`|

1. Capable reference only: use preceding loop with `prefix=fts_cjk_rebuild`, C alone, inserting id/content/tool_name/tool_calls for `role <> 'tool'` (all sessions, no T eligibility). Re-read P and commit insertion+advance together. At positive `P>=H` sweep same ±1000 anti-join against C_docsize, delete **only** C pair, mark servable in memory. Tool-only/zero H does not acquire a fake C finish marker. No reset of stale C without opt-in. Fixture pending C `(4,1)`, non-tool 2 and tool 4: capable inserts 2 only and clears pair; offline inserts neither, frontier unchanged. Verified `git diff v0.23.0 v0.23.1 -- hermes_state_search.py`; absorbs `0.20.0__0.20.1.stores.md:L86,L129,L200`; `0.23.0__0.23.1.stores.md:L116,L139`.

## 4. Order within the area

1. Writable open at 1.0.2: core CREATE → **fts-retire-cjk** → ordinary column/PK reconciliation and reset/delegate repair → FTS probe (no-module removal branch of **fts-reconcile-search-schema** precedes ladder) → `state-rung-30` (state-schema) → schema version publication → ordinary unique title index → **fts-align-word-source** → **fts-reconcile-search-schema** (normal capable branch) → **fts-narrow-update-triggers** → **fts-stamp-layout** → commit. Then **fts-finish-rebuild** if an existing claim survived; recheck settlement on next logical open. `v1.0.2:persistence/sqlite/_schema.py:1084-1105,1136-1168,1318-1336,1463-1520`. Reset-row repair's targeted T reinsertion is part of the row owner's atomic heal, not a second complete T rebuild (`v0.23.2:hermes_state_schema.py:842-945,979`).
2. Through 0.22.1 inclusive, **fts-stamp-layout** was inside existing-version ladder, before main stamp/title/FTS init, not post-init. 0.21.1–0.21.3 insert **fts-bound-tool-output** before FTS ensure (not before filtered-T rung). From 0.21.4 its slot is W alignment. Through 0.23.0 **fts-reconcile-cjk** follows capable external W/T ensure and precedes narrowing; **fts-finish-cjk-rebuild** follows shared progressive phase only on a capable host. Since 0.22.3 post-init settlement; since 0.23.1 retirement precedes even unrelated table renames. Source call sites in variant rows. No update-tail FTS rewrite.

**Carried-entry cross-index** (absorbs by topic in the lines cited: stamp→stamp-layout, filtered T→state-schema’s state-rung-30, align→align-word-source, ensure/rebuild→reconcile-search-schema, C→reconcile-cjk/finish-cjk-rebuild/retire-cjk according to date, broad triggers→narrow-update-triggers). Main version publication is the state-schema owner's responsibility:

- `0.20.0__0.20.1.stores.md:L83-L87`; `0.20.1__0.20.2.stores.md:L90,L93-L95`; `0.20.2__0.20.3.md:L119-L122`; `0.20.3__0.20.4.md:L126-L130`; `0.20.4__0.20.5.md:L90-L94`; `0.20.5__0.20.6.stores.md:L91-L95`; `0.20.6__0.21.0.stores.md:L96-L97,L120-L126`.
- `0.21.0__0.21.1.state.md:L30-L40,L52-L53,L58`; `0.21.1__0.21.2.md:L89-L90,L99,L146-L151`; `0.21.2__0.21.3.md:L67,L79,L131-L136`; `0.21.3__0.21.4.stores.md:L38-L44,L74,L85,L105-L111`; `0.21.4__0.21.5.md:L130-L135`; `0.21.5__0.21.6.stores.md:L99-L106`; `0.21.6__0.21.7.md:L91-L96`; `0.21.7__0.22.0.md:L108-L113`.
- `0.22.0__0.22.2.md:L176`; `0.22.2__0.22.1.stores.md:L163`; `0.22.5__0.22.6.stores.md:L150`; `0.23.0__0.23.1.stores.md:L42-L51,L115-L116,L139`; `0.23.2__0.23.3.stores.md:L52-L53,L73`; `0.23.4__0.23.5.md:L102,L112-L118`; `0.23.5__0.23.6.stores.md:L83,L96-L101`; `0.23.6__1.0.0.stores.md:L103,L118,L121-L124`; `1.0.0__1.0.1.stores.md:L73,L89`; `1.0.1__1.0.2.md:L161,L182-L188`.

- `0.22.1__0.22.3.stores.md:L44,L59-L62,L164,L185` (`settle-search` combines filtered-T gate, recognized-base realignment, ensure, narrowing and the stricter single settlement writer). Registry recognition and stale-view predicate: `v0.22.3:hermes_state_fts.py:196-238`.

State schema calls `state-rung-30` once using this target's trigram DDL, before publishing the version.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|fts-reconcile-search-schema, fts-stamp-layout|state-schema canonical session/message projections|After row and schema ladder and unique-title index at Z; before post-commit refusal scan. Earlier layout-stamp placement differs (see state-schema §4). `v1.0.2:persistence/sqlite/_schema.py:1160–1168`; `v2026.9.7:hermes_state_schema.py:926–961`.|

## 5. Membership table

Cells name the variant's first *in-chain* release. Conditional membership does not assert native work can be done, or that a user opted in.

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|fts-retire-cjk||||||||||||||||||||||||0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|
|fts-bound-tool-output||||||||0.21.1|0.21.2|0.21.2|||||||||||||||||||||||
|fts-align-word-source|||||||||||0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|
|fts-reconcile-search-schema|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.6|0.21.0|0.21.1|0.21.2|0.21.2|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|fts-reconcile-cjk|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.0|0.21.0|0.21.0|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3||||||||||
|fts-narrow-update-triggers|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.1|0.21.2|0.21.2|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|
|fts-stamp-layout|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.1|0.21.1|0.21.1|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|
|fts-finish-rebuild|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.1|0.21.2|0.21.2|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|fts-finish-cjk-rebuild|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.22.6|0.22.6|0.22.6||||||||||

## 6. Left to Hermes

|Work / class|1.0.2, oldest reachable shape, effect if not run|Verdict|
|---|---|---|
|Inline→external / v1 T→v2 T; explicit optimize, interrupted bookkeeping recovery|`v1.0.2:persistence/sqlite/admin/_maintenance.py:331-443,547-632` still recognizes both floor shapes. Demotes vtables via writable_schema, renames shadows, seeds markers, installs external DDL. Neither canonical writes nor conversions require deliberate demotion. Old layout may consume more space; search still uses its actual layout.|leave|
|Trash drain, FTS segment optimize and VACUUM / opt-in|`v1.0.2:persistence/sqlite/admin/_maintenance.py:42-70,247-330,565-632`. Still accepts floor trash prefix and newly retired C shadows. Skipping keeps disk use and can withhold settlement stamp (correct); no surface requires deletion. Do not finish whole optimizer just to force a stamp.|leave|
|Incremental segment merge and query-time gap/LIKE fallback / derived runtime|`v1.0.2:persistence/sqlite/_schema.py:1832-1847,1875-1889`; `v1.0.2:persistence/sqlite/conversation/_store/search.py:901-942`. Still applicable to usable older tables or pending frontier; no conversion depends on compaction or executing a query.|leave|
|Corrupt-index detachment, orphan-shadow removal, admitted stale rebuild, doctor/recover / recovery|`v1.0.2:persistence/sqlite/_schema.py:573-785,1469-1480,1692-1753`; `v1.0.2:persistence/sqlite/_schema_ddl.py:1147-1185`; `v1.0.2:persistence/sqlite/_state/repair.py:1160-1201`. Recovery still knows inline/modern layouts; true structural damage blocks upgrade, and orphans block CREATE until repaired. Preserve/diagnose, don't fake healthy coverage; don't treat arbitrary interrupted/corrupt states as version conversions. C retirement precedes this on later targets.|Apply recognized automatic recovery under F04. Leave explicit doctor work. Spec: `0.22.0__0.22.2.md:L72`, `0.22.1__0.22.3.stores.md:L55`, `0.22.3__0.22.4.md:L99`, `0.22.4__0.22.5.md:L78`, `0.22.5__0.22.6.stores.md:L26`.|
|Native C feature load, stale-C reset/rebuild requiring release binary / needs plugin or release files|Through 0.23.0, only capable host can serve it; before retirement see `state-fts-retired-tokenizer` Not owed after retirement: no 1.0.2 C feature, all C shapes accepted by retirement at `v1.0.2:persistence/sqlite/_schema.py:1779-1830`. No other index needs C. Never delete library.|`state-fts-retired-tokenizer`|
|Population of an already claimed unfinished search index / resumable derived conversion|Don't defer the instructed, determinable W/T gap; later alignment can erase the old claim. `v1.0.2:persistence/sqlite/admin/_maintenance.py:180-245`. Native C counterpart disappears entirely at .23.1; report its unavailable branch as above, not fabricated completion.|pull in: `fts-finish-rebuild`, `fts-finish-cjk-rebuild`|

The only user-facing notices for this area are `state-fts-retired-tokenizer` (PASSES.md §4). Apply the listed predicates, not mere file presence.

## 7. Capabilities and engine gaps

- Need FTS5 for W, SQLite trigram for T, JSON functions for filtered T, SQLite writable_schema **including RESET/schema reload** and legacy_alter_table for C retirement, not the original loadable tokenizer. Check capabilities in disposable memory, never TEMP CREATE on a read-only original; `HomeView.store_reader` for `sqlite_master`/meta, `home.store` for staged transactions. No filesystem operation beyond staged `state.db`. On required missing capability DESIGN §7 refuses preflight; report Hermes's optional degraded outcomes separately, do not manufacture a layout or stamp unavailable work. Staging/verification must tolerate a retired/unloadable C definition long enough to examine metadata; a generic integrity check that fails only because of missing tokenizer is not proof of disk damage.
- `StepContext` has no ephemeral per-step flag for bounded-trigger preexisting gaps; keep measurement and required rebuild under one coordinated operation or snapshot the pre-DDL fact in engine memory, **never** a made-up state_meta key. Stage plan predicates need to be re-evaluated in sequence; settlement before init in older releases can become eligible only on the next logical open. Similar dependence for <30 rung success and main-version publication. Historical `executescript` inside `SAVEPOINT fts_align_empty` can implicitly commit then fail on RELEASE/ROLLBACK; keep staged originals safe and report failure, not a fictional successful transaction. Transactional fix is in 0.23.3 (`v0.23.3:persistence/sqlite/_schema.py:392-484`).
- Check postings by MATCH or `<family>_docsize`, **not** unrestricted SELECT/count from an external-content table (reads the source). Optional rank=1 FTS integrity check on **aligned** golden W only; do not require a raw-v2 W with bounded tokens to agree with full `messages.content`. `v1.0.2:persistence/sqlite/_schema.py:341-351,1848-1857`. Collision on trash rename, permanent malformed JSON/cursor, or unable-to-prepare existing T: preserve, describe actual blocked work, no destructive retry/synthetic marker.

## 8. Unknowns

- UNKNOWN: which historical C library path/env value and host loadability a given home had. Library presence is not proof; do not load it for detection. UNKNOWN: runtime outcome of malformed/nonstock schema, unexpected shadow-name collision, or historical empty-store savepoint on every supported SQLite/Python build. Preserve original on unsafe failure.
- No evidence of an automatic foreground optimizer or per-open chunk scheduler in these tags: writable open bootstraps synchronously; the resumable cursor helper is driven by explicit optimization. Completing already-claimed cursors here follows the area's instruction, not a claim that opening a healthy inline store starts externalization. No independent release discriminator from FTS absence, lone C keys or progress completion.
