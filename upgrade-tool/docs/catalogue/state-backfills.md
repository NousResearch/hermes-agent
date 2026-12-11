# Catalogue: state-backfills

## 1. Data in this area

`state.db`, **each-home**, present before 0.20.0 through 1.0.2. One main file per root or profile; no recursive discovery of backups, JSONL exports or other SQLite files. Work on existing session stores only. Enumerate `sessions.id`, the session's `messages`, and the particular `state_meta` keys identified below, not just sessions exposed by the picker. For cross-store work, the launch store, owning store and recipient need not be the same. `v2026.8.3:hermes_state.py:244–268`; `v1.0.2:tui_gateway/methods_session.py:631–658`; `v1.0.2:gateway/session_recovery.py:38–94`. The optional `sessions/sessions.json` mirror is a gateway input/output, not the transcript.

## 2. Floor

`SELECT version FROM schema_version LIMIT 1`: 25 is floor, a numeric value below 25 is below floor, not `PRAGMA user_version`. A ledger-only file, missing DB or empty version table is not evidence of a numeric pre-floor version. At the floor `sessions.id` is TEXT PK; `messages.id` INTEGER PRIMARY KEY AUTOINCREMENT; messages already have `active`, `compacted`, `api_content`, `display_kind`, `display_metadata`, but neither display slots nor UIDs. `sessions` can retain legacy inline `system_prompt` beside `system_prompt_hash`; `state_meta(key,value)` and `system_prompts(hash,prompt)` exist. Exact DDL: `v2026.8.3:hermes_state_common.py:155,186–276,300–339`. Read-only opening, a previously nullable `active`, absent optional markers, duplicate titles before index creation, a NULL root or an inline prompt **do not** date individual rows. Declared schema and historical writes are not interchangeable. `v2026.8.3:hermes_state_schema.py:624–639,649–667,887–893,935–967`; `0.20.0__0.20.1.stores.md:L182,L194–204`, `0.20.0__0.20.1.files.md:L166,L172`.

## 3. Routines

**Fields common to every entry:** datum / scope = `state.db` / `each-home`; last carried = **1.0.2**, except the Kanban retag dropped after 0.22.2. In the variant tables “floor” means present before 0.20.0; use `0.20.0` as the variant identifier. Order = §4 plus local qualifications. Stopped-means-stale = none, never-guess = no external input, non-determinism = none, unless specified. In `needed`, require an existing supported store and respect the engine's *per-datum* higher-level skip. Test on a reader; use the overlay for verification and application. A canonical marker below describes completion, **not** release evidence unless expressly indicated. Ordinary row values are generally indistinguishable from user or new-session writes. Never invent a second done key. Strip RPC, retry sleeps, locks protecting live threads, watchdog, logging and UI callbacks, not data guards or transaction boundaries. Fixtures use the first-tag declarations of the variant (`hermes_state_common.py` or `persistence/sqlite/_schema_ddl.py`) with only the stated drift. Source ranges in the tables are also the copy units. Verification method for each entry is given in §4.

### sessions-reset-delegate-heal

- Trigger: open of state.db; introduced: 0.23.2. Needed: a keyed session (`session_key IS NOT NULL AND session_key != ''`) with valid model_config JSON and both `$._delegate_from` and `$._reset_from` extracted non-NULL. Empty marker strings still qualify. No search-index-wide repair predicate.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.23.2|1.0.2|Remove contradictory marker and admit precisely these sessions' eligible messages to trigram search.|`v0.23.2:hermes_state_schema.py:842–889`|

1. Save all qualifying IDs, `UPDATE sessions SET model_config=json_remove(model_config,'$._delegate_from')` with same predicate. No marker addition or route change. If no IDs return. Do not strip the marker from keyed delegates without a reset.
2. In the same heal skip legacy inline or unusable/missing trigram. Otherwise copy the INSERT/SELECT at `v1.0.2:persistence/sqlite/_schema.py:1038–1059`: only saved sessions, non-tool role, target `fts_trigram_session_sql`, not already in `messages_fts_trigram_docsize`; admit `m.id > COALESCE(high_water,-1) OR m.id <= COALESCE(progress,-1)` using the exact state_meta integer casts. Leave the uncovered middle to state-fts; never rebuild base FTS here.
3. Completion: no matching contradictory row; indexed membership only in that covered window. Fixture: reset+delegate, ordinary keyed delegate, invalid JSON. Only first loses the delegate marker; with progress 2/high-water 8, eligible message IDs 2 and 9 indexed, 5 left pending. No new release marker. Absorbs `0.23.1__0.23.2.stores.md:L56`, `1.0.1__1.0.2.md:L165`.

### messages-null-active

- Trigger: open of state.db; introduced: before 0.20.0. Needed: `SELECT 1 FROM messages WHERE active IS NULL LIMIT 1`.

| First | Last | Behaviour | Source |
|---|---|---|---|
|floor|1.0.2|Unconditional on version. Later read-before-write changes lock acquisition, not rows.|`v2026.8.3:hermes_state_schema.py:624–639`|

1. After active column reconciliation, `UPDATE messages SET active=1 WHERE active IS NULL`; no statement necessary if probe empty. Do not replace 0 or other non-NULL values. Historical suppression of OperationalError is not evidence of success.
2. Completion: no SQL NULL, no stamp. Fixture: nullable active `[NULL,0,1]` → `[1,0,1]`; not a read-side COALESCE. Absorbs `0.20.0__0.20.1.stores.md:L198`, `0.22.3__0.22.4.md:L88`, `1.0.1__1.0.2.md:L170`.

### messages-uid-backfill

- Trigger: progressive, existing-version branch of writable open; introduced: 0.21.6. `needed`: **no row** for `state_meta.key='message_uid_backfill'`, even on an empty messages table. The existence of a row (even value `'0'`, or SQL NULL on a permissive schema) skips without inspecting holes or clearing a leftover cursor. `v1.0.2:persistence/sqlite/_schema.py:56–62,1148–1160,1351–1380`.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.21.6|0.22.1|Walk `messages.id`; text MAX is not a Python integer; do not silently fix it with later SQL.|`v0.21.6:hermes_state_schema.py:1113–1138`|
|0.22.3|1.0.2|Walk intrinsic `rowid`, including positive rowids of JSONL-imported `id TEXT` rows. Same durable keys, budget and completion.|`v0.22.3:hermes_state_schema.py:1139–1169`|

1. Depend on **state-schema declarations since 0.21.6**: `messages.message_uid` plus the old-writer safety net `messages_message_uid_insert` (`AFTER INSERT WHEN new.message_uid IS NULL`, fill via `WHERE id=new.id`), `idx_messages_session_uid ON messages(session_id,message_uid) WHERE active=1`. The writer spec is **DDL**, not a second historical scan; install at the deferred-DDL slot, not here. `v0.21.6:hermes_state_common.py:647–655,724–727`; still id, **not rowid**, in trigger `v1.0.2:persistence/sqlite/_schema_ddl.py:625–632`. Application inserts reuse a nonempty string UID, otherwise mutate the message dict with `uuid4().hex`; old-writer trigger instead uses SQL random bytes. Neither is permission to renumber old empty strings. `v0.21.6:agent/message_metadata.py:60–88`; `v1.0.2:persistence/sqlite/conversation/_store/rules.py:41–52`.
2. If fresh/empty-version branch, `INSERT OR IGNORE` done `'1'` with store provenance; do not scan extant rows on that branch. Else start at `int(cursor.value)` if cursor row exists, otherwise zero. High = `MAX(rowid) or 0`. While low < high, upper = low + 2000; execute `UPDATE messages SET message_uid=lower(hex(randomblob(16))) WHERE rowid>? AND rowid<=? AND message_uid IS NULL`. Advance to upper even over gaps. One second monotonic budget after at least one chunk: if not finished save upper as decimal `message_uid_backfill_id`, return, repeat opens until finished. Never rewind to a NULL below cursor; nonpositive IDs can remain NULL.
3. Completion: upsert `'message_uid_backfill'='1'`; delete `'message_uid_backfill_id'`. Verification is completion of the **range**, not zero NULLs globally. Malformed cursor raises converting to int; early text MAX raises comparing int to str; no done written. Preserve cursor, rows and missing marker, report owed; never wait forever. Rowid fixes the latter at 0.22.3, not a malformed cursor. There is no stricter marker comparison in 1.0.2 (unlike refusal's non-NULL-value test).
4. Fixtures: empty messages → done and no cursor; IDs 1,2001,4001 with cursor `'2000'`, UIDs NULL,`''`,NULL → NULL,`''`,32 lowercase hex; packed TEXT `'m-a'` row gives unfinishable earlier, assigned at later positive rowid; `'bad'` cursor never reset. Non-determinism: compare format/unchanged pre-existing identities, never exact random bytes. Markers: column/trigger or genuine UID progress key ≥0.21.6; no key distinguishing rowid variant. Absorbs `0.21.5__0.21.6.stores.md:L36,L44`, `0.22.3__0.22.4.md:L92`, `0.23.2__0.23.3.stores.md:L56`, `1.0.1__1.0.2.md:L181`.

### sessions-duplicate-titles

- Trigger: open of state.db after numbered work; introduced: before 0.20.0. Needed: unique-title index creation would collide, i.e. missing `idx_sessions_title_unique` and `SELECT title FROM sessions WHERE title IS NOT NULL GROUP BY title HAVING COUNT(*)>1 LIMIT 1`. An absent index without duplicates is state-schema work. Never reinterpret an existing same-name incompatible index as permission to discard titles.

| First | Last | Behaviour | Source |
|---|---|---|---|
|floor|0.21.5|Clear title for every older row with same non-NULL title and higher-rowid peer; maximum rowid wins even if started earlier.|`v2026.8.3:hermes_state_schema.py:935–968`|
|0.21.6|1.0.2|Rank by provenance; retain all user titles, numbering duplicates; savepoint guards index restoration.|`v0.21.6:hermes_state_schema.py:1172–1216`; `v0.21.6:hermes_state_titles.py:23–36`|

1. Try `CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_title_unique ON sessions(title) WHERE title IS NOT NULL`. Only on IntegrityError: `SAVEPOINT title_repair`; fetch rowid,title,title_source,started_at of duplicate groups. Sort descending by `(rank,started_at,rowid)`: rank user **or NULL**=2, llm=1, derived/unrecognized=0. For user rows reverse that order; oldest keeps base. Otherwise first (newest highest rank) wins.
2. For each remaining user row in ascending order compute next title from current DB: strip trailing ` #digits` from base, query exact base and escaped `base #%`, take maximum numbered suffix or 1, append ` #<max+1>` (if no matching titles, bare base). Set all losing non-user rows' titles to NULL, leave provenance intact. Retry index; release savepoint or undo/release on sqlite error. Do not invent title on repair failure. `v1.0.2:persistence/sqlite/_schema.py:75–89,1417–1460,1913–1918`.
3. Completion: partial index exists and no duplicate non-NULL titles. Fixture: older user `X`, newer NULL-source `X`, latest llm `X`, existing `X #4` → old variant only latest `X` survives; new → `X`,`X #5`,NULL,existing `X #4`. No release proof. Absorbs `0.20.0__0.20.1.stores.md:L198`, `0.22.3__0.22.4.md:L90`, `1.0.1__1.0.2.md:L184`.

### messages-refusal-tail

- Trigger: progressive, **after schema commit**, writable open; introduced: 0.23.1. Needed: non-fresh store with `SELECT value FROM state_meta WHERE key='legacy_refusal_repair'` absent or SQL NULL (any non-NULL value means skip). Fresh branch seeds done, never queue all rows because the store version moved. Requires target state-schema message display and session count/rewind columns and `idx_messages_session_id`.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.23.1|1.0.2|Bounded discovery, queue and per-session rollback/recheck; the module move is not a new scan.|`v0.23.1:hermes_state_legacy_refusal.py:48–319`; `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:31–292`|

1. Prefix `legacy_refusal_repair`; auxiliary keys are **`legacy_refusal_repair_session_cursor`, `legacy_refusal_repair_scanned`, `legacy_refusal_repair_pending`**. Resume cursor or `''`, scanned iff non-NULL; decode pending JSON array or `[]`. Until scanned, take batches of 250 session IDs `>cursor ORDER BY s.id`; exclude sources subagent,cron,batch,kanban,curator,tool, explicit delegate and ephemeral children. Probe newest active assistant by id which is `failed_turn` or ordinary final reply (empty display_kind, tool_calls NULL/empty/`[]`); keep only failed metadata containing literal `content_policy_blocked`. Short batch ends scan; otherwise continue until 1s budget. Source SQL `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:42–59,202–214`.
2. Ordered unique queue = persisted pending then discoveries. At least one candidate per invocation if any, rest within shared deadline. For each `BEGIN IMMEDIATE`, reread and plan. Skip missing/compression-ended sessions, inactive refused boundary here or refused boundary anywhere in a compression ancestor; bounded by seen parent IDs, matching real continuation (not marker referencing this parent or tool). Decode structured `error_surface.code`: substring test is only discovery. Read active non-system/non-session_meta in id order. Newest settled boundary must be refused; after last real answer, split at failed_turn boundaries. Never answered + tool row before last boundary → skip. From first refusal all completed turns must be refusals, each headed by a non-summary user row; later unsettled rows remain. Do not touch history followed by a real answer. Canonical predicate and compaction/user-origin tests `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:68–159`.
3. Reject live turn lease or compression lock; offline holders proven stopped are stale, no wait, PID probe, blanket lease deletion or new lease. Deactivate **all** rows of each proven turn by integer id; only user-originated heads get `compacted=1`, `display_kind='content_refused'`, original metadata merged with `content_refused:{notice:"This message was refused by the model's safety filter — try a different query."}`. Internal heads are unshown. Recount all active messages and sum `_tool_calls_len(...,scalar=1)` over them; set both session counts, increment `COALESCE(rewind_count,0)+1` **once per repaired chat**. Commit per session. `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:160–200`; `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1785–1789`; `v0.23.1:agent/turn_failure_copy.py:85–91`.
4. Merge still-stored pending minus handled/kept, then deferred/unreached, de-duplicate. If scan complete AND remaining empty set done `'1'`, delete all three auxiliary keys in same transaction. Otherwise save max old/new cursor, scanned `'1'` when applicable, remaining as JSON; repeat until terminal. Cursor-only or empty pending alone is not done. Unexpected parse/SQLite error rolls back current session; prior committed sessions stay repaired. Non-integer message IDs in the **plan** raise at `int(id)`; malformed pending JSON also aborts before final progress write. Wrapper warns and retries next open. Offline: retain last real progress/done state and report offending unresolved input; do not consume it, synthesize IDs, or spin. If numeric-text IDs are not canonical, do not claim matching integer binds updated the same rows without checking the actual SQLite affinity.
5. Fixtures: chat user id1 + matching failed boundary id2, no prior tool/answer → both inactive, user compacted with exact notice, counts 0, rewind +1, done and no auxiliary keys. Same tail on cron or followed by ordinary answer → unchanged, scan still finishes. Resume from scanned+pending with one target; malformed candidate id `'x'` → no final marker, last queue survives. Markers: genuine progress/done ≥0.23.1. No clock persisted by the loop itself. Absorbs `0.23.0__0.23.1.stores.md:L69`, `0.23.4__0.23.5.md:L119`, `1.0.1__1.0.2.md:L189`.

### sessions-owner-profile

- Trigger: desktop enumeration, also gateway authority startup; introduced: 0.20.6. Needed: known eligible store/serving identity AND at least one `profile_name IS NULL OR TRIM(profile_name)=''` (SQLite single-argument TRIM; not all Python whitespace).

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.20.6|0.22.2|Desktop registered serving topology required; offline REST selects the serving profile.|`v2026.8.27:apps/desktop/src/lib/legacy-session-owner-backfill.ts:47–92`; `v2026.8.27:hermes_state.py:9388–9425`|
|0.22.1|1.0.2|Also every owner boot/hot-serve, after exclusive ownership; path-derived stamp, independent of desktop registry.|`v0.22.1:gateway/session_authority.py:1034–1064`; `v0.22.1:hermes_state_sessions.py:332–347`|

1. Desktop: prove the local serving connection/profile using registry object or bridge list capability. Null/`local` selects primary, named ID must map, unknown requires a unique eligible candidate. Do not use page row count, active profile or arbitrary registry label as proof. `v2026.8.27:apps/desktop/src/lib/session-owner-stamp.ts:71–98`.
2. Gateway: resolved DB parent equals resolved root → `default`; direct `<root>/profiles/<name>` with `[a-z0-9][a-z0-9_-]{0,63}` → name; else no derived stamp. Strip stamp; if nonempty run `UPDATE sessions SET profile_name=? WHERE profile_name IS NULL OR TRIM(profile_name)=''` over whole store. Never replace a foreign stamp. `v1.0.2:gateway/session_authority.py:1824–1846,1885`; `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:884–901`. No live ownership claim is manufactured. Resolve eligibility after deterministic imports, recheck after copying rows.
3. Completion: no eligible blank; fixture `[NULL,' ','other','\t']` in a proven `work` store → `['work','work','other','\t']`. No release evidence. Never-guess: unresolved registry or aliased/external owner: owe, leave unchanged. Absorbs `0.20.5__0.20.6.stores.md:L45`, `0.22.3__0.22.4.md:L107`, `1.0.1__1.0.2.md:L246`.

### sessions-compression-source

- Trigger: start of gateway after owner stamp; introduced: 0.22.3. Needed: the candidate SELECT finds a concrete child of an unset compression parent **and** the preferred-edge check below admits a change; a nonpreferred sibling alone is not pending work.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.22.3|0.23.5|Eligible non-tool child excluding branch/delegate/reset. Walk only preferred continuation.|`v0.22.3:hermes_state_compression.py:28–50,112–170,225–238`|
|0.23.6|1.0.2|Narrow preferred edge: do not inherit an unadopted worker child's provenance onto a non-worker chat. Existing concrete stamps are not undone.|`v0.23.6:persistence/sqlite/conversation/_store/compression.py:29–58,101–158,206–218`|

1. Unset means NULL, `''`, `'unknown'`, `'local'`. Snapshot `_UNSTAMPED_EDGE_CHILD_SQL`, exact `v1.0.2:persistence/sqlite/conversation/_store/compression.py:104–158,209–222`; invoke stamp helper per selected child in one transaction. Parent/child fork markers in candidate query use `_non_continuation_child_sql`, **not** the preferred-child query.
2. Starting at known child surface, traverse parents up to 1000. Require preferred direct continuation `_CHAIN_STEP_SQL`: parent ended compression, no branch/delegate marker, not reset, not tool, plus worker guard in newest variant. Prefer compressed then live then other; tie-break by last activity, started_at, id descending. Traverse equal surface, stop at different known surface or missing/nonpreferred edge. Set only unset parents; repeat starts until **no changeable candidate**, not until no sibling candidate. Shared write-time ancestor stamping uses same helper; do not fabricate usage records to trigger it.
3. Completion is concrete provenance at eligible ancestors, no key. Fixture: root NULL→mid `unknown`→tip `cli` yields all `cli`; mismatched known mid is a boundary; unmarked subagent-created child under chat allowed by first variant, excluded by second unless chat-owned. Markers: none for stamp. Absorbs `0.22.3__0.22.4.md:L107`, `0.23.5__0.23.6.stores.md:L67,L72`, `1.0.1__1.0.2.md:L247`.

### sessions-compression-receipt

- Trigger: start of gateway (also receipt restore); introduced: 0.22.3. **Existing** `gateway.local_policy.v1:` binding only; creation/retirement of legacy local bindings remains gateway's responsibility. Needed: `owned_receipt` passes, matching route still points to old tip, nonempty valid untracked preferred compression path (§3 previous entry), no cycle, every child has exact receipt identity.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.22.3|0.23.0|Path bound to serving profile. Catch up verified existing receipts.|`v0.22.3:hermes_state_local_lineage.py:55–66,103–163`; `v0.22.3:gateway/session_local_adoption.py:26–66`|
|0.23.1|0.23.5|Stored minting path can differ from current home; still hash original identity and verify current route namespace. Before this a moved home was refused.|`v0.23.1:gateway/session_local_recovery.py:112–131`; `git show 67c9a47c026 -- gateway/session_local_recovery.py`|
|0.23.6|1.0.2|Preferred-child worker exclusion also limits adoptable chains. Never undo an already committed receipt.|`v0.23.6:persistence/sqlite/conversation/_store/compression.py:29–58`; `v0.23.6:persistence/sqlite/authority/_local.py:263–348`|

1. Enumerate existing local receipt IDs as target does: 0.22.3 reads all keys with the policy prefix (`v0.22.3:gateway/session_local_recovery.py:354–358`). Latest boot scan includes target with NULL ended_at (also a missing LEFT JOIN), ended compression, outstanding queued/started/unknown admissions or an existing viewer-close key (`v1.0.2:persistence/sqlite/authority/_local.py:210–225`); an ended inactive receipt can still be checked on first restore. Never infer that every closed receipt must be deleted. `v1.0.2:gateway/session_local_recovery.py:161–175,538ff`; `v1.0.2:gateway/session_local_adoption.py:26–80`. Check principal/request hash or legacy session ID, profile, source, namespace, stored entry. Do not insert an adoption receipt for an unknown session. Gateway handoff/closed-receipt rules precede this step where carried.
2. Starting at entry.session_id, repeatedly walk preferred compression steps in bounded batches to true end (one cap is not end). Seen includes existing lineage; cycle/empty path → no adoption. Require each child's `(session_key,chat_id,user_id)==(receipt.route,receipt.session_id,receipt.principal_id)` and matching scope `''` routing row still naming tip. Repeat check in write txn with expected binding. Copy full target validation of lineage (including reset boundaries), never just append the first child. `v1.0.2:persistence/sqlite/authority/_local.py:263–348`.
3. Replace only entry.session_id and append children to prior `lineage` or `[logical_id]`; retarget route JSON in scope `''`, update existing policy JSON, `UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?` for logical session, atomically (`v1.0.2:persistence/sqlite/conversation/_store/local_lineage.py:16–53`). Completion: validated receipt tip and route equal final child; no further adoptable steps. No new release marker. Stopped: retain epoch/expected-identity semantics; do not start an epoch. Never-guess: if namespace/identity/owner cannot be established, leave receipt and owe; a foreign/cyclic/invalid chain is not an invitation to merge.
4. Fixture: receipt `[p]`, p ended compression, route→p, inputs c,d with matching identity → `[p,c,d]`, both targets d, one revision increment, unrelated JSON retained. Swap one principal → no change. Move home → previous variant refuses, next can adopt; worker sibling ignored only from 0.23.6. Absorbs `0.22.3__0.22.4.md:L114`.

### sessions-reset-child-marker

- Trigger: session reopen; introduced: 0.20.1. Needed: at least one convertible child matching the target predicate below. Materialize all such children before evidence on their parents can be cleared; **do not reopen all parents**.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.20.1|0.21.3|Same nonempty key, reset reason, no existing reset marker. No branch/delegate/source/time exclusions.|`v2026.8.13:hermes_state_common.py:101–134`; `v2026.8.13:hermes_state.py:5156–5181`|
|0.21.4|1.0.2|Also exclude explicit branch/delegate, source tool and children predating parent's **start**, not end. Does not strip already-frozen markers.|`v2026.9.21:hermes_state_sessions.py:481–501`|

1. Join child.parent_session_id to parent.id with `parent.end_reason IN ('session_reset','session_switch','idle','daily','suspended','resume_pending_expired')`, exact same nonempty session_key, extracted `$._reset_from IS NULL`. In latest also require extracted `$._branched_from IS NULL` and `$._delegate_from IS NULL`, `COALESCE(child.source,'')!='tool'`, child.started_at >= parent.started_at.
2. `SET model_config=json_set(COALESCE(child.model_config,'{}'),'$._reset_from',child.parent_session_id)`; preserve every existing non-NULL marker, including empty. Malformed JSON cannot safely be written and a scalar/array can stay unchanged: leave/report, not `{}` replacement. Newer marker reads are guarded but target json_set is not a general repair. `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:506–526`.
3. Completion: recognized children carry marker with real parent ID. Fixture: matching child `NULL` config → `{"_reset_from":"p"}`, parent unchanged; same key with `_branched_from` → first variant adds reset, second preserves branch only. Marker first written at 0.20.1 (also written by live resets). Absorbs `0.20.0__0.20.1.stores.md:L31`, `0.21.3__0.21.4.stores.md:L80,L86`.

### sessions-captured-route

- Trigger: gateway route load/lookup; introduced: 0.23.6. Needed: route-to-delegate with positive proof below; no fresh session, traffic or teardown. Coordinate one save with gateway catalogue; source sessions can reside in a different home from routing store.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.23.6|1.0.2|Restore proven chat rather than pick a new session. Distinct from earlier generic stale-peer recovery.|`v0.23.6:gateway/session_recovery.py:36–92`; `v0.23.6:gateway/session.py:1012–1039,1142–1160`; `v0.23.6:gateway/session_persistence.py:572–635`|

1. At startup local-receipt target has priority. On eligible ended route with origin and not suspended, or lookup of stale child not explicitly reset/local/API-bound, prove owner. Follow `_delegate_from` while delegate (truthy marker or `created_source=='subagent'`, excluding reset/adopted chat). Require string, unseen parent and cap (`len(chain)>16` before hop fails). Require owner same key and started no later than child. Allow live owner or ended `session_switch` with end no earlier than child's start.
2. Scan all other same-key rows incl archived/hidden/children without projected tips. Exclude chain and delegates. Reject if other live, started later than owner, or ended later than ended owner. Reopen proven owner first (including reset freeze, retire queued accepts, clear ended fields, unarchive **only auto-archive**); CAS existing route only while it names child. Keep settings, origin, model/yolo/name; clear active_turn_token, active_turn_started_at, resume_reason, last_resume_marked_at; set resume_pending and suspended false. Save via target gateway routine, respecting retirement fences/mirror scope. `v1.0.2:gateway/session_recovery.py:38–94`; `v1.0.2:gateway/session.py:1184–1201`.
3. Completion: reopened owner and existing route pointing to it; child remains. Fixture: p switched at 5, delegate child c started 4, same-key route→c, no competitors → p open, route→p, child unchanged. Later same-key live competitor → no restore. Never-guess: need both stores, key, proven owner; no fabricated live route. No release marker. Non-determinism: routing save's changed-entry timestamp, compare by range not exact clock. Absorbs `0.23.5__0.23.6.stores.md:L54,L108`.

### sessions-stranded-lineage

- Trigger: profile-scoped TUI session.resume miss; introduced: 0.20.6. Needed: evidence of the **specific requested ID, serving donor and recipient**, missing in recipient after its normal lookup (including title/live fallback), donor exact ID unarchived, distinct stores. Never infer a recipient by matching title or by enumerating every donor ID against every home. No release marker.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.20.6|0.21.0|Default export/import, compare ordinary message counts. Existing segments skipped; on a failed retirement, continue attempts for the remaining segments.|`v2026.8.27:tui_gateway/methods_session.py:487–541`; `v2026.8.27:hermes_state_portability.py:269–435,437–845`|
|0.21.1|0.21.1|Short-circuit `all(...)` stops on first failed retirement: later segments remain unretired. Same success path.|`v2026.9.7:hermes_state_portability.py:309–338`|
|0.21.2|0.21.5|Import session started_at via tolerant coerce_epoch, substituting current time on no usable epoch.|`git show 496eb13bd7f -- hermes_state_portability.py`; `v2026.9.11:hermes_state_portability.py:467–483`|
|0.21.6|0.22.1|Export/count **including inactive**; restore archived/compacted rows, hide/pin/automatic-archive flags, per-message identity; prevalidate imported values. Preserve live-only count/checkpoint semantics.|`v0.21.6:hermes_state_portability.py:341–424`; `git log v2026.9.24..v0.21.6 -- hermes_state_portability.py`|
|0.22.3|0.23.5|Refuse to import a retired ID; do not recreate or retire donor on refusal.|`git show 9292bc03d03 -- hermes_state_portability.py`; `v0.22.3:hermes_state_portability.py:681–759`|
|0.23.6|0.23.6|Export follows narrowed preferred worker/continuation edge described under compression-source.|`v0.23.6:persistence/sqlite/conversation/_store/compression.py:29–58,703–720`|
|1.0.0|1.0.0|Restore provable destination project membership in import; not arbitrary project IDs into unrelated profiles.|`v1.0.0:persistence/sqlite/housekeeping/_portability.py:345–404`|
|1.0.1|1.0.2|Reject IDs containing control characters before inserting anything.|`v1.0.1:persistence/sqlite/housekeeping/_portability.py:310–346`; `git show 2c4e4339921`|

1. Export donor's actual compression lineage, not all descendants. Precompare donor message counts with recipient for every segment already present. Follow target-release validation, message writer, reset field/column whitelist, parent-link pass and limits, not `INSERT ... SELECT *`. Latest units: `v1.0.2:lineage_adoption.py:18–93`; `v1.0.2:persistence/sqlite/housekeeping/_portability.py:114–426`. Preserve session IDs, allocate destination message rows; skip existing segments rather than append, detach unavailable/circular parents; no active routing or live owner import.
2. Only `result.ok AND imported+skipped==len(segments)` is adoption. With retirement on and no pre-import donor-ahead, recheck actual counts per segment, reopen donor, end `adopted_by_profile`, deliberately archive without delete notification. Latest `all(...)` stops on first failed retirement. Never delete original messages. Donor ahead before import → may import others but no retirement. Equal counts are accepted, not byte-compared. Timestamp of donor end uses runtime clock; compare by range. Completion: exact target ID resolves, not a guarantee of donor retirement. `v1.0.2:tui_gateway/methods_session.py:631–658,709`.
3. Fixture: known profile miss, unarchived p/c on donor, one inactive archived message → latest both segments in recipient including inactive row, donor retained and retired; earliest ordinary export omits archived messages. No actual request/recipient → zero writes and report conditional adoption. Invalid ID rejected by target validation → no normalization. Require both levels compatible before writing either home. Absorbs `0.20.5__0.20.6.stores.md:L54`.

### sessions-acp-cwd

- Trigger: ACP session manager start/open; introduced: 0.21.4. Needed: existence under the WHERE below. State-schema reconciles `sessions.cwd` beforehand.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.21.4|1.0.2|Promote stored JSON cwd, no filesystem lookup.|`v2026.9.21:hermes_state_sessions.py:836–854`; `v1.0.2:acp_adapter/session.py:411`|

1. `UPDATE sessions SET cwd=json_extract(model_config,'$.cwd') WHERE source='acp' AND COALESCE(cwd,'')='' AND json_valid(model_config) AND COALESCE(json_extract(model_config,'$.cwd'),'')!=''`. Use SQLite expression/column affinity, **not** Python truth, string type check, `strip()`, expansion or directory-existence test. `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:904–922`.
2. Completion: no match, no flag. Fixture: ACP `(NULL,'{"cwd":"/old"}')`→`/old` even if directory gone; explicit space, other source, malformed JSON → unchanged. No release evidence. Absorbs `0.22.3__0.22.4.md:L107`, `1.0.1__1.0.2.md:L275`.

### sessions-project-root

- Trigger: TUI projects discovery with backfill enabled; introduced: before 0.20.0. Needed: known nonempty `cwd → common repo root` and row with that cwd and `COALESCE(git_repo_root,'')=''`.

| First | Last | Behaviour | Source |
|---|---|---|---|
|floor|0.21.2|Projects discovery can invoke backfill when enabled.|`v2026.8.3:tui_gateway/server.py:11435–11458`; `v2026.8.3:hermes_state.py:3606–3625`|
|0.21.3|1.0.2|Explicitly skip foreign read-only handles; own writable refresh still carries conversion.|`v2026.9.14:tui_gateway/methods_projects.py:292–297`|

1. Take only authoritative mappings that reproduce the target's common repo root resolution. Hermes warms probes per distinct cwd and records mapping **before** junk filtering; explicit refresh, not a compulsory git call for every tree display. For each nonempty pair `UPDATE sessions SET git_repo_root=? WHERE cwd=? AND COALESCE(git_repo_root,'')=''`. No global bit. `v1.0.2:tui_gateway/methods_projects.py:303–339`; `v1.0.2:persistence/sqlite/conversation/_store/sessions.py:612–620`.
2. Fixture: known `/a/sub→/a`, two matching rows with NULL and `/custom` → `/a`, `/custom`; non-git, moved or externally dependent path not derivable from recorded data → no invention. Never-guess: owe external repository discovery, do not execute git against a user's cwd. No release marker. Absorbs `0.20.0__0.20.1.stores.md:L204`, `1.0.1__1.0.2.md:L276`.

### sessions-kanban-worker-source

- Trigger: Kanban worker-spawn setup; introduced: before 0.20.0; **last carried: 0.22.2**. In the next chain target (0.22.1), `_default_spawn` stopped calling `_retag_legacy_worker_sessions`; its definition remains, not an automatic conversion. Verified `git grep -n '_retag_legacy_worker_sessions(' v0.22.2 v0.22.1 v1.0.2 -- '*.py' ':!tests'`: actual call `v0.22.2:hermes_cli/kanban_db_dispatch.py:2923`, definition only from 0.22.1. Do not write missing receipts after this drop. Same step as `kanban.md`'s `kanban-worker-source-retag`, not two writes. Needed: known target board workspace prefix (trim trailing `/` and `\`), nonempty, `state_meta['kanban_worker_source_retagged:'+prefix]` not exactly `'1'`. Even a board with no matching worker needs its receipt. This is a session-store **row** repair, not a board DB migration.

| First | Last | Behaviour | Source |
|---|---|---|---|
|floor|0.21.5|Match exact prefix or escaped prefix followed by `/`.|`v2026.8.3:hermes_state.py:8433–8466`|
|0.21.6|0.22.2|Also match descendants with literal backslash separator. Same existing done key prevents retrospectively sweeping a finished prefix.|`v0.21.6:hermes_state.py:1650–1671`|

1. Copy `v1.0.2:persistence/sqlite/conversation/_store/core.py:199–219`: within one transaction change only `source='cli'` to `'kanban'` where cwd equals prefix or matches its LIKE patterns with `ESCAPE '\'`. Escape literal backslash, percent and underscore in prefix. Set per-prefix `'1'` regardless of affected count. Do not rewrite `created_source`, titles, or unrelated worker origins.
2. Fixture: prefix `/b_w`, cwds `/b_w/x`, `/bXw/x`, `/b_w\x`; first changes in both variants, wildcard lookalike neither, backslash descendant only newest. Completion is receipt, not zero remaining CLI rows. Never-guess: need actual board prefix/path, including overrides and platform spelling; owe unknown. Absorbs `0.20.0__0.20.1.stores.md:L204`, `0.21.5__0.21.6.stores.md:L74`.

### messages-display-slots

- Trigger: every writable compacted-history/paged display read; introduced: 0.21.2. Needed: both declared columns exist and a session contains `(active=1 OR compacted=1) AND (display_order IS NULL OR display_identity IS NULL)`. Not a test for wrong-but-non-NULL digest, duplicate order, missing page cache or selected visible role. Enumerate **every** affected session incl hidden/archived, not only latest page. Completion is per-session absence of this predicate, not a state_meta flag. Read-only legacy paging computes an answer without any write.

| First | Last | Behaviour | Source |
|---|---|---|---|
|0.21.2|0.21.3|Fetch all active/compacted by id, group full historical key, write minimum id and digest to every member, including zero/negative IDs.|`v2026.9.11:hermes_state_messages.py:676–694,710–743`|
|0.21.4|0.21.5|Keyset batches of 1000, initial id > 0, id index, update only differences. Model-only exclusion in later read projection does not narrow the missing-field SQL.|`v2026.9.21:hermes_state_messages.py:828–871`|
|0.21.6|0.22.1|Assistant tool-call rows with complete call IDs use stable tuple instead of volatile arguments; compaction also calls reconciliation. Tool **results** retain payload key.|`v0.21.6:hermes_state_identity.py:99–111`; `v0.21.6:hermes_state_messages.py:1185–1197,1225–1277`|
|0.22.3|0.23.5|Fold compressed summary carrier onto original's identity by UID, retain existing slot when identity matches. Do not refold every complete session.|`v0.22.3:hermes_state_messages.py:1104–1116,1171–1208`|
|0.23.6|0.23.6|Also fold re-stated in-flight user request/carrier by first recognized absorbed request UID (row must have own UID).|`v0.23.6:persistence/sqlite/conversation/_store/messages.py:1084–1127,1192–1250`|
|1.0.0|1.0.2|Steer sidecar text distinguishes prompt from steer; include removed steer rows in reconciliation but do not modify their slot.|`v1.0.0:persistence/sqlite/conversation/_store/messages.py:1067–1096,1213–1278`|

1. Require state-schema declarations since 0.21.2 (`messages.display_identity`, `display_order`, lookup indexes/trigger) and at later variants the target UID, summary, absorbed UID and api_content columns. Recheck missing predicate inside write txn. Initialize `last_id=0`, identity→slot and UID→identity maps **once per session**. Read `id>last_id ORDER BY id LIMIT 1000` via `idx_messages_session_id`, active/compacted or steer. Close reader then write changes, continue until no id progress. No cursor stored. Data outside ranges (nonpositive id) can leave missing predicate permanently true; preserve/report without retry loop. Text-ID storage is not a reason to cast/rekey all message IDs: comparisons, slot affinity and id-based UPDATE use target SQLite schema. Never certify a session whose qualifying rows remain missing.
2. Compute key `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1067–1096`: historical `(role,encoded_content,timestamp,tool_call_id,tool_calls,tool_name)`; user handoff carrier uses encoded live content, user steer uses its decoded sidecar text if available. Assistant with complete stable call IDs uses `('assistant',None,timestamp,tool_call_id,tuple(call_ids),tool_name)` (`identity.py:96–108` same tag/path directory); never merge id-less calls or full/stub tool results by UID alone. Digest is SHA256 of Python `repr(tuple).encode('utf-8','surrogatepass')` **raw 32 bytes**, not hex or JSON. Use target decoding/encoding/coalescing helpers verbatim.
3. For inactive noncompacted steer recompute digest only, preserve its order. For displayed rows apply `_fold_summary_carrier` including `_restated_uids`: first recorded matching restated UID wins, else compressed summary with known own UID uses its first copy's key, non-summary records first key for UID. For first occurrence of digest keep extant non-NULL slot **only** if stored identity matches; otherwise slot = current id. Reuse across pages. Update `display_order,display_identity WHERE id=?` only on drift. Complete sessions are not rescanned on reads; don't synthesize compaction to clean them. `v1.0.2:persistence/sqlite/conversation/_store/messages.py:1104–1140,1213–1278`.
4. Fixtures: same logical inactive compacted id=3, active id=1005 across batch boundary → both order 3 and identical binary digest; independent identical words at *different* timestamps remain distinct. Identical complete tool call IDs with differing arguments collapse from 0.21.6; with UID-linked changed summary from 0.22.3; stored matching identity at slot 2 remains 2 from 0.22.3. Re-stated message with acknowledged source UID folds from 0.23.6; steer of original prompt with distinct sidecar gets separate digest from 1.0.0. No row removed. Markers: slots/identity columns ≥0.21.2; digest contents alone not reliable release evidence. Absorbs `0.21.1__0.21.2.md:L53`, `0.21.3__0.21.4.stores.md:L79`, `0.23.5__0.23.6.stores.md:L66`, `1.0.1__1.0.2.md:L274`.

## 4. Order within the area

1. **Writable open:** state-schema tables/columns and routing/usage PK heals → `sessions-reset-delegate-heal` → deferred DDL (including UID writer at/after 0.21.6) → `messages-null-active` → existing-version ladder, including v33–35 as applicable → `messages-uid-backfill` → applicable FTS rung/version stamp → `sessions-duplicate-titles` → target FTS setup, commit → `messages-refusal-tail`. Fresh branch seeds UID/refusal keys instead of invoking either progressive loop on old rows. `v1.0.2:persistence/sqlite/_schema.py:1096–1168,1264–1349`. At floor no UID/refusal/reset-delegate steps (`v2026.8.3:hermes_state_schema.py:624–645,924–970`).
2. **Gateway authority:** `sessions-owner-profile` → `sessions-compression-source` → applicable gateway receipt settlement → `sessions-compression-receipt`. **Reopen/route:** `sessions-reset-child-marker` before the parent evidence can be cleared, then `sessions-captured-route`. Respect gateway load/merge, existing receipt and v34 handoff markers before attempting route proof. `v1.0.2:gateway/session_authority.py:1885–1892`; `v1.0.2:gateway/session_recovery.py:38–94`; `v1.0.2:gateway/session_local_adoption.py:73–80`.
3. **Other surfaces, one valid serialization:** `sessions-stranded-lineage` (only on established request), `sessions-acp-cwd`, `sessions-project-root`, `messages-display-slots`. At targets through 0.22.2 also place `sessions-kanban-worker-source` at worker-spawn setup (no actual worker is launched); omit at 1.0.2. Re-evaluate owner/UID/display/lineage predicates for newly imported rows using actual TO insert/import behavior, never reset existing done flags. Before 0.22.1 ownership runs on desktop only. Independent surfaces have no universal wall-clock ordering. Per-entry source pointers give real triggers, not a directive to start Hermes.
4. **Verified across tags:** in `RELEASES` order resolve `_DATED_TAGS` else `v<release>`; `git ls-tree -r <tag>`; `git grep -nE 'def .*backfill|_ensure_display_order|_reconcile_display_orders|_fold_summary_carrier|_heal_.*delegate_marker|_ensure_unique_title_index|stamp_compression_ancestors|adopt_untracked_compression|active IS NULL' <tag> -- 'hermes_state*.py' persistence gateway/session_authority.py`; compared extracted function-body fingerprints across the 33 trees, then `git diff <before> <after> -- <owner paths>` including helpers/SQL, not just the entry-point name. History checks: `git log -G 'kanban_worker_source_retagged|freeze.*reset' -- 'hermes_state*.py'`, `git log v2026.8.27..v1.0.2 -- hermes_state_portability.py lineage_adoption.py persistence/sqlite/housekeeping/_portability.py`, `git tag --contains <commit>` intersected with the ordered chain. Declared schema and data ladder use the target's **state-schema** catalogue variant, not the module where an old researcher happened to find the SQL. `0.22.2` precedes `0.22.1`.

**Shared implementation slots:** `state-schema.md#state-declared-schema` supplies floor active/cwd/profile/model_config; 0.20.1 title_source; 0.20.6 `_compressed_summary`; 0.21.1 tool_names; 0.21.2 display columns/paging triggers; 0.21.4 changed display invalidation trigger; 0.21.5 tool_names index; 0.21.6 UID writer and created_source; 0.22.1 runtime_revision; 0.23.1 display revision; 0.23.2 resumable ledger and clock; 1.0.0 project_id. Use the actual target variant of `state-declared-schema`. `sessions-duplicate-titles` is the conflict branch of `state-schema.md#state-title-unique`; `sessions-captured-route` and `gateway.md#routing-restore-captured-owner` describe one transaction; the worker retag and `kanban.md#kanban-worker-source-retag` are one historical step. Schedule each once.

**Additional absorbed spec entries** (file:line, grouped by the subject of the entry; these are leads, not extra steps):

| Routine | Further entries |
|---|---|
| `messages-null-active` | `0.20.1__0.20.2.stores.md:L80`; `0.20.3__0.20.4.md:L124`; `0.21.0__0.21.1.state.md:L72`; `0.21.1__0.21.2.md:L89,L144`; `0.21.5__0.21.6.stores.md:L96`; `0.22.1__0.22.3.stores.md:L42`; `0.23.5__0.23.6.stores.md:L91`; `0.23.6__1.0.0.stores.md:L112` |
| `sessions-duplicate-titles` | `0.20.0__0.20.1.stores.md:L84`; `0.20.1__0.20.2.stores.md:L92`; `0.20.2__0.20.3.md:L121`; `0.20.6__0.21.0.stores.md:L122`; `0.21.0__0.21.1.state.md:L77`; `0.21.1__0.21.2.md:L149`; `0.21.2__0.21.3.md:L134`; `0.21.4__0.21.5.md:L133`; `0.21.5__0.21.6.stores.md:L71,L102`; `0.21.6__0.21.7.md:L94`; `0.21.7__0.22.0.md:L111`; `0.22.1__0.22.3.stores.md:L45`; `0.23.4__0.23.5.md:L114`; `0.23.5__0.23.6.stores.md:L98`; `0.23.6__1.0.0.stores.md:L120` |
| `messages-uid-backfill` | `0.21.5__0.21.6.stores.md:L95,L98`; `0.21.6__0.21.7.md:L90`; `0.21.7__0.22.0.md:L107`; `0.22.1__0.22.3.stores.md:L47`; `0.23.4__0.23.5.md:L111`; `0.23.5__0.23.6.stores.md:L95`; `0.23.6__1.0.0.stores.md:L117` |
| `messages-refusal-tail` | `0.23.2__0.23.3.stores.md:L55`; `0.23.5__0.23.6.stores.md:L102`; `0.23.6__1.0.0.stores.md:L125` |
| `sessions-owner-profile` | `0.20.6__0.21.0.stores.md:L132`; `0.21.1__0.21.2.md:L199`; `0.21.4__0.21.5.md:L183`; `0.21.5__0.21.6.stores.md:L158`; `0.21.6__0.21.7.md:L140`; `0.21.7__0.22.0.md:L158`; `0.22.1__0.22.3.stores.md:L72`; `0.23.4__0.23.5.md:L156`; `0.23.5__0.23.6.stores.md:L109` |
| `sessions-compression-source`, `sessions-compression-receipt` | `0.22.1__0.22.3.stores.md:L79,L86`; `0.23.4__0.23.5.md:L157`; `0.23.5__0.23.6.stores.md:L110` |
| `sessions-reset-child-marker`, `sessions-stranded-lineage` | `0.20.5__0.20.6.stores.md:L54,L126`; `0.21.3__0.21.4.stores.md:L80,L86` |
| `sessions-acp-cwd` | `0.21.3__0.21.4.stores.md:L62`; `0.21.4__0.21.5.md:L180`; `0.21.5__0.21.6.stores.md:L156`; `0.21.6__0.21.7.md:L137`; `0.21.7__0.22.0.md:L155`; `0.23.4__0.23.5.md:L167`; `0.23.5__0.23.6.stores.md:L118`; `0.23.6__1.0.0.stores.md:L183` |
| `sessions-project-root`, `sessions-kanban-worker-source` | `0.20.0__0.20.1.stores.md:L59,L118,L204`; `0.20.4__0.20.5.md:L128`; `0.20.6__0.21.0.stores.md:L133`; `0.21.0__0.21.1.state.md:L104`; `0.21.2__0.21.3.md:L69`; `0.21.5__0.21.6.stores.md:L74,L160`; `0.23.4__0.23.5.md:L168`; `0.23.5__0.23.6.stores.md:L119` |
| `messages-display-slots` | `0.21.1__0.21.2.md:L45,L53`; `0.21.2__0.21.3.md:L173`; `0.21.5__0.21.6.stores.md:L72`; `0.21.6__0.21.7.md:L139`; `0.21.7__0.22.0.md:L157`; `0.22.3__0.22.4.md:L135`; `0.23.0__0.23.1.stores.md:L118`; `0.23.5__0.23.6.stores.md:L117`; `0.23.6__1.0.0.stores.md:L83` |

## 5. Membership table

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|sessions-reset-delegate-heal|||||||||||||||||||||||||0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|
|messages-null-active|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|messages-uid-backfill|||||||||||||0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|
|sessions-duplicate-titles|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|messages-refusal-tail||||||||||||||||||||||||0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|
|sessions-owner-profile||||||0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|
|sessions-compression-source||||||||||||||||||0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.6|0.23.6|0.23.6|0.23.6|
|sessions-compression-receipt||||||||||||||||||0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|0.23.6|0.23.6|0.23.6|
|sessions-reset-child-marker|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|sessions-captured-route|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|sessions-stranded-lineage||||||0.20.6|0.20.6|0.21.1|0.21.2|0.21.2|0.21.2|0.21.2|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.6|1.0.0|1.0.1|1.0.1|
|sessions-acp-cwd|||||||||||0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|sessions-project-root|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|0.21.3|
|sessions-kanban-worker-source|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.6|0.21.6|0.21.6|0.21.6|||||||||||||||||
|messages-display-slots|||||||||0.21.2|0.21.2|0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.6|1.0.0|1.0.0|1.0.0|

## 6. Left to Hermes

| Routine / class | Final-release evidence; compatibility, consequence, verdict |
|---|---|
|Mint on normal insert / runtime|`v1.0.2:persistence/sqlite/conversation/_store/rules.py:41–52`, `_schema_ddl.py:625–632` (same sqlite package). Accepts missing UID on a new dict/row. No missing historical identities are left for that future insert to fill; §3 handles them. **leave**.|
|Display paging/dedup projection / derived|`v1.0.2:persistence/sqlite/conversation/_store/legacy_display.py:12–103` explicitly projects without persisted slots; selector/representative changes are not persisted conversions. Writable lazy slot conversion is §3; no rendering, export or mutation needed. **leave**.|
|Healing a locked historical refusal / previously background maintenance|Without this the next model turn can include the same refused tail. Still accepts old failed-turn shape at `v1.0.2:persistence/sqlite/conversation/_store/legacy_refusal.py:160–200,233–292`. **pull in** `messages-refusal-tail`.|
|Live turn/compression/queue recovery / in-flight|E.g. `v1.0.2:persistence/sqlite/conversation/_store/compression.py:254ff,673ff`, `sessions.py:477–505` in same directory. Reopen orphaned compression, retire undrained accept rows; no artificial crash, new turn or general queue sweep to exercise a conversion. Still handles these rows; no §3 step requires running it (keep actual intrinsic reopen side effects only). **leave**.|
|Resumable subagent ledger / in-flight|No general row import at introduction: `v0.23.2:hermes_state_common.py:760–771`; actual recovery/upsert of interrupted units `v1.0.2:persistence/sqlite/authority/subagents.py:59–96,175ff`. Table may be empty; its absence is **state-schema** DDL. Old running/claimed records are handled by recovery, not by synthesizing continuations; no §3 dependency. **leave**.|
|Session metadata on new writer/upsert / runtime|Parent cwd/git/profile and routing inheritance or user-selected project applies to actual parent edge/write, not all extant child rows (`v1.0.2:persistence/sqlite/conversation/_store/sessions.py:385–418`). No unconditional metadata stamp from process environment. Still accepts old NULL fields; no §3 dependency on inventing a write. **leave**.|
|Prompt hash, tool-name pin and prompt-cache clock / writer and derived read fallback|`v1.0.2:persistence/sqlite/conversation/_store/sessions.py:680–708`, `usage.py:179` same directory; v25 historical prompt interning only under `<25` (`v1.0.2:persistence/sqlite/_schema.py:260–277,1261–1263`). Clock introduced nullable, fallback reads existing active assistant only with cache counters (`v0.23.2:hermes_state_usage.py:389–399`); don't write fallback timestamp. Session tool-name indexing is just nonunique `idx_sessions_tool_names` from 0.21.5, no content conversion (`v2026.9.24:hermes_state_common.py:672–673`; `0.21.4__0.21.5.md:L34`; `0.23.1__0.23.2.stores.md:L49`). Existing NULL/inline data readable; no conversion blocked. **leave**.|
|Stranded recipient, external repository discovery, or ambiguous serving identity / needs live or external evidence|Conditional conversions in §3 act on **proved** data. Otherwise `ctx.owe('session-provenance','Cannot prove the target profile, route owner, workspace prefix or repository root from this installation; corresponding session rows were left unchanged.')` as applicable. `v1.0.2:tui_gateway/methods_session.py:631–658`; `v1.0.2:tui_gateway/methods_projects.py:303–339`. Accepts original data on actual request/refresh; no guessed grant or relocation. **notice**.|

**Other catalogues, not deferred work:** v16 delegate tagging, v18 gateway metadata, v25 prompt interning, v33 subagent delegate restoration, v34 handoff `_chat_adopted`, v35 first-segment marker are **numbered** (`v1.0.2:persistence/sqlite/_schema.py:1220–1316`), not repeatable repairs above their version. Do not run these again on unmarked rows at version 35. Resumable table/UID trigger/tool_names index are **state-schema**; FTS-wide rebuilds **state-fts**. Import/retire `gateway.local_legacy*` et al., scope normalization and mirror saves are **gateway**; existing receipt compression advancement and captured-owner proof are specified here so neither is executed twice. Verdict totals: leave 6 / pull in 1 / notice 1.

## 7. Capabilities and engine gaps

- SQLite JSON1 (`json_valid`, `json_extract`, `json_set`, `json_remove`, JSON null vs SQL NULL), partial indexes/triggers, recursive CTE, FTS5 with trigram and exposed docsize table for healed sessions; SQLite `randomblob`, rowid access, savepoints and per-session transactions. `writable_schema` is **not** required by these row conversions. Keep target schema triggers active so list/transcript revisions advance as they would; do not emulate them twice. Engine supplies staged reader/writer, see `engine/api.py:66–72,107–112`.
- `HomeView` supplies profile ID/name but no resolved original physical path, serving connection roster, platform-specific workspace path or external repo resolver. Do not use staged paths as receipt identity or board prefixes. Older receipt equality, moved/linked homes and route scopes can require an original path binding. Need coordinator-provided evidence or owe. Cross-home adoption/route work must check both data levels and stage both stores atomically; one `Step.datum` auto-checks only the primary file. Use `ctx.homes`/`evidence.level` for other participants. `engine/api.py:28–47,116–134,147–151,180–191`.
- `needed` cannot emit owed from a skipped unit. For unconvertible rows use a read-only `Notice.applies` as well as `ctx.owe` after partial progress; do not mark a malformed queue or bad id done to make `plan` quiet. Preflight means stale holder, not evidence that a specific principal would have asked first. `engine/api.py:164–167,195–207`; DESIGN §5 rules 6–7.

## 8. Unknowns

- UNKNOWN: live request/recipient for stranded conversations, per-renderer serving selection, externally resolved repo roots, board prefix overrides and original scope/path of moved installations when no evidence survives. These are row-level uncertainties, not grounds to stamp all rows in a home.
- UNKNOWN: safe offline progress beyond a permanently malformed refusal queue, invalid UID cursor, or non-unique legacy message IDs where an `UPDATE ... WHERE id=?` can touch multiple sessions. Preserve and report rather than silently normalizing IDs or calling a stricter later algorithm early.
- UNKNOWN: exact golden output of stranded import for every combination of malformed portable fields and historical platform encoding. Use the cited **target tag's** import validator/writer; do not use newest whitelist to import at earlier tags.
