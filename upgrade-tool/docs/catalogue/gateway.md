# Catalogue: gateway

## 1. Data in this area

|Datum|Scope, enumeration and lifetime|
|---|---|
|`state.db`|Each home, existing live main file only; writable SessionDB open creates base routing, later hygiene, heartbeat, admission and lease objects listed below **unconditionally**. Never use `PRAGMA user_version`. Routing index belongs to the gateway launch home; the session named by an entry belongs to the key's routed profile. A receipt's blank scope and a filesystem sessions-directory scope are not interchangeable. `v1.0.2:gateway/session_persistence.py:198-239,649-655`; `v1.0.2:persistence/sqlite/_schema.py:1084-1116`.|
|`sessions/sessions.json`, `sessions/*.jsonl`|Each home, before floor through end. One exact mirror basename per sessions directory; individual transcript by session id, not a second routing index. Preserve other artifacts and exports. `v2026.8.3:gateway/session.py:854-968,1300-1393,3356`; route import does not delete the file.|
|`shared-state.db`, hosted objects in `state.db`|First 0.21.0 root `state.db`; 0.21.2 default standalone location becomes root `shared-state.db` (including when launched in named profile); 0.22.1 canonical gateway also places rooms in its own `state.db`. Both placements remain readable at 1.0.2. Enumerate root shared ONCE, each existing home state independently. No archive or per-profile `shared-state.db` fan-in. `v2026.8.31:gateway/hosted_rooms.py:440-535`; `v2026.9.11:gateway/hosted_rooms.py:402-426`; `v0.22.1:gateway/session_hosted_service.py:94-99`; `v1.0.2:persistence/sqlite/gateway/_hosted_store.py:116-158`. No SessionDB open implicitly opens the rooms repository. Authority schema is mandatory **on room-store open**; driver, replica, policy, work, attachments, router claims and handoff tables are **not** mandatory on that open. Only repair used families. Store's unready ordinary reader can invoke writer; a genuinely read-only handle refuses instead. `v1.0.2:persistence/sqlite/gateway/_hosted_store.py:60-105`.|
|Telegram and delivery tables|Both inside each-home `state.db` from before floor to end. Only on topic/ledger use; gateway boot can itself use the ledger. Absence of both topic tables, or of delivery obligations, is not a request to enable them. `v2026.8.3:hermes_state.py:8468-8567`; `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:99-107`.|
|`gateway_state.json`, `gateway.json`, pid/status files|Each home from before floor. `gateway_state.json` is mixed durable intent/runtime state; root-only seed vs selected-slot conversion below. `gateway.json` is a config fallback, not renamed. `v2026.8.3:gateway/config.py:1256-1270`; `v2026.8.3:gateway/status.py:38,68`; `v1.0.2:hermes_cli/container_boot.py:119-155`.|
|`config.yaml`, `.multiplex_opt_out_rewritten`|Root config predates floor; notice from 0.21.5 onward; not each served home. Standalone-profile flags remain elsewhere. `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:170-218`.|
|`pairing/*.json`, `platforms/pairing/*.json`|Each home before floor onward; direct regular JSON children of alternate pairing dir by basename. `v2026.8.3:gateway/pairing.py:340-376`.|
|Room attachment body files|First 0.22.1, feature-owned, reference by blob id in its actual placement; never scan names to reconstruct grants/expiry. No body format conversion established. `v0.22.1:gateway/hosted_room_attachments.py:302-354`; `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:128-170`.|

## 2. Floor

`v2026.8.3:hermes_state_common.py:155,300-339` and `hermes_state_schema.py:649-667`: numeric `schema_version.version=25` supported; `<25` affirmative below-floor evidence. Missing stamp can be a feature-only creator. `gateway_routing(scope TEXT NOT NULL DEFAULT '',session_key TEXT NOT NULL,entry_json TEXT NOT NULL,updated_at REAL NOT NULL,PRIMARY KEY(scope,session_key))`; floor can still encounter single-key PK in a supported store (`v2026.8.3:hermes_state_schema.py:379-427`). No hygiene/heartbeat/turn-lease/room objects required. Optional topic mode keyed by chat_id; bindings by (chat_id,thread_id), unique session, user/chat lookup, cascade FK and text stamp `2` after activation; old noncascade can still be dormant (`v2026.8.3:hermes_state.py:8468-8567`). Optional obligations PK obligation_id, columns through last_error, no adapter_profile (`v2026.8.3:gateway/delivery_ledger.py:75-112`). No `shared-state.db` or local authority receipts at floor. No negative marker from their absence.

`sessions/sessions.json`: object keyed by route, `_README` documentation, entry with session_key/session_id/created_at/updated_at, optional origin and metadata; even with existing scoped DB rows a downgraded process can append new mirror-only entries. `sessions/*.jsonl` contains messages; not per-session routing records. `v2026.8.3:gateway/session.py:854-968,1330-1393,3356`. Neither `agent:main:` nor an unscoped Slack route proves a pre-floor file. Unversioned state/intent mapping and legacy config fallback, duplicate pairing dirs and flat vs nested multiplex flags likewise lack a trustworthy strictly-older discriminator. Do not refuse any of these in isolation. Floor cross-checks: `0.20.0__0.20.1.stores.md:L201`, `0.20.0__0.20.1.files.md:L165`–`L167`.

## 3. Routines

Conventions for all rows: **S** = `state.db` / each-home; **H** = each actually used hosted placement (§1), instantiated as separate Steps with separate level gates; **J** = `sessions/sessions.json` / each-home. Variant dates below are inclusive, in DATA order; the end is immediately before the next row, or the stated last-carried. `floor` in the membership matrix means variant already present before 0.20.0. Absent lazy family → false, including when unrelated data proves a newer floor. All SQL reads use the overlay; copy the referenced SQL, not the process singleton, plugins, logger, service or connection factories. Unless overridden: stopped-means-stale = none, never-guess = no external inputs, non-determinism = none; verification is persisted completion predicate plus unchanged other rows. A completion fact is **not** a release marker unless explicitly dated. Shared verification method: compare `git show TAG:PATH` at each tag in `upgrade-tool/src/hermes_upgrade/__init__.py:8-33`, `git ls-tree -r --name-only TAG` for moves, `git log --no-merges A..B -- PATH` and `git diff A B -- PATH`. Variants below cite the initial tagged implementation or changed statements; final pointers are additional, not evidence that a recent refactor introduced an old migration.

### multiplex-consume-notice

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.5|1.0.2|Consume preexisting notice on update summary.|`v2026.9.24:hermes_cli/gateway_multiplex_mode.py:207-218`|

- Datum/trigger: `.multiplex_opt_out_rewritten` / root; update summary. Introduced 0.21.5; last carried 1.0.2.
- 0.21.5 — `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:207-218`. Needed = marker exists before summary, whatever its bytes. (1) Unlink. (2) Verify absent **at that phase**, not after later gateway start. Failed unlink does not acknowledge. Fixture: arbitrary bytes → absent. Marker presence dates the producer only. Absorbs `0.21.4__0.21.5.md:L49`, `0.22.0__0.22.2.md:L65`. Order before default resolution unless update already restarted gateway.

### state-gateway-declarations

|First|Last|Declaration delta|Source|
|---|---|---|---|
|floor|0.20.1|Routing, meta, peer lookup.|`v2026.8.3:hermes_state_common.py:300-380`|
|0.20.2|0.20.6|Hygiene and turn leases with expiry index.|`v2026.8.16:hermes_state_common.py:381-398,435-437`|
|0.21.0|0.21.0|Backend heartbeats.|`v2026.8.31:hermes_state_common.py:531-538`|
|0.21.1|0.22.2|Conversation generations.|`v2026.9.7:hermes_state_common.py:431-436`|
|0.22.1|0.22.1|Epoch, admissions, executions, receipts and their indexes.|`v0.22.1:hermes_state_common.py:506-550`|
|0.22.3|0.23.5|Cron request index on admissions.|`v0.22.3:hermes_state_common.py:616-618`|
|0.23.6|0.23.6|Live Inbox expression index.|`v0.23.6:persistence/sqlite/_schema_ddl.py:646-652`|
|1.0.0|1.0.2|Local binding/lineage indexes.|`v1.0.0:persistence/sqlite/_schema_ddl.py:521-543`|

- S / open of writable session store, unconditional, before PK heal; introduced before 0.20.0; last carried 1.0.2. Gateway-owned subset of the shared declarative state step, **not a second execution** of the whole SessionDB DDL. Needed = absent declared object/column from current variant, not absent data rows. (1) Use base CREATE and named missing-column ALTER from target canonical schema. (2) Run deferred indexes only after columns and PK heals. Do not seed counters, heartbeat, lease, admissions, receipt or Inbox rows. Preserve same-name user drift Hermes does not rebuild; report conflicting object. Fixture for each delta: prior schema with sentinel row, missing new objects → exact new declarations, empty new tables, sentinel unchanged. Markers = newly named positive objects. Some DDL below is shared with state-schema; single execution there suffices.
- floor — gateway_routing, state_meta, peer index `v2026.8.3:hermes_state_common.py:300-380`.
- 0.20.2 — add gateway_hygiene_state(session_key PK,failure_streak NOT NULL DEFAULT 0), session_turn_leases(conversation_id PK,holder,acquired_at,expires_at), idx_session_turn_leases_expires(expires_at). `v2026.8.16:hermes_state_common.py:381-398,435-437`.
- 0.21.0 — gateway_heartbeats(backend_id PK,pid,started_at,last_heartbeat,profile DEFAULT '',host DEFAULT ''). `v2026.8.31:hermes_state_common.py:531-538`.
- 0.21.1 — conversation_generations(source,session_key,generation DEFAULT 0, composite PK), no reconstruction by counting ended sessions. `git grep -n 'CREATE TABLE IF NOT EXISTS conversation_generations' v2026.9.7 -- hermes_state_common.py`.
- 0.22.1 — runtime_epoch, session_admissions and session_admissions_pending, worker_executions and idx_worker_executions_session_status, worker_receipts: `v0.22.1:hermes_state_common.py:506-571`. Runtime admission queue, not user-facing Inbox.
- 0.22.3 — idx_session_admissions_cron_request (plus target column declarations, see state-schema); `git grep -n idx_session_admissions_cron_request v0.22.3 -- hermes_state_common.py`.
- 0.23.6 — deferred idx_sessions_model_config_key_live on sessions(started_at DESC), guarded json_extract `$.cron_inbox` IS NOT NULL and COALESCE(end_reason,'') != 'compression'; JSON false/0 qualify; malformed/null/missing do not. No separate `inbox` table. `v0.23.6:persistence/sqlite/_schema_ddl.py:646-652`; `v1.0.2:gateway/session_inbox.py:1-17,60-75`.
- 1.0.0 — deferred local-receipt expression/partial indexes idx_state_meta_local_lineage, idx_state_meta_local_policy_target, idx_state_meta_local_target; copy exact JSON guards, not raw json_extract on malformed receipts. `v1.0.0:persistence/sqlite/_schema_ddl.py:521-543`. Absorbs `0.20.1__0.20.2.stores.md:L36`, `0.20.1__0.20.2.stores.md:L43`, `0.20.6__0.21.0.stores.md:L47`, `0.21.0__0.21.1.state.md:L50`, `0.23.5__0.23.6.stores.md:L29`.

### routing-heal-primary-key

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.21.3|Noncomposite PK rebuilt in timestamp order.|`v2026.8.3:hermes_state_schema.py:379-451`|
|0.21.4|1.0.2|Atomic rebuild helper; same winning rows.|`v2026.9.21:hermes_state_schema.py:793-856`|

- S / writable open, after column reconcile; before route readers/writers. Introduced before 0.20.0; last carried 1.0.2. Needed = table exists and live ordered PK differs from `(scope,session_key)`; same PK false even when empty. Markers = correct ordered PK, no separate stamp.
- floor — `v2026.8.3:hermes_state_schema.py:379-427`; (1) rename old table `_legacy_pk`; (2) create canonical, INSERT OR REPLACE SELECT COALESCE(scope,''),session_key,entry_json,updated_at ORDER BY updated_at ASC; (3) drop old. Fixture NULL scope → '', preserve JSON bytes and actual update timestamp; latest duplicate wins, tie winner unspecified.
- 0.21.4 — same payload in atomic rebuild/savepoint, failure cannot leave half-rebuilt target. `v2026.9.21:hermes_state_schema.py` (`git grep -nE 'def _rebuild_table|def _heal_gateway_routing_pk' v2026.9.21`); newest `v1.0.2:persistence/sqlite/_schema.py:923-952`. Absorbs `0.20.0__0.20.1.stores.md:L198`, `0.21.3__0.21.4.stores.md:L75`.

### gateway-seed-container-intent

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|1.0.2|Recognized supervised legacy argv and missing file only.|`v2026.8.3:hermes_cli/container_boot.py:214-249`|

- `gateway_state.json` / root, start of legacy supervised container only. Introduced before 0.20.0; last carried 1.0.2.
- floor — `v2026.8.3:hermes_cli/container_boot.py:214-249,345-368`. (1) Existing file, including malformed, wins. Require positive legacy `gateway run` invocation per tagged parser and supervision not explicitly disabled. (2) Missing + proven request → JSON `{gateway_state:'running',desired_state:'running',timestamp:<integer epoch>,migrated_from:'legacy-container-cmd'}` plus LF; no slot registration. Completion = file, not just timestamp. Compare timestamps by type/time interval. The invocation/override cannot be inferred from path; owe, no write. Fixture: matching argv/absent → four fields; existing stopped → unchanged. `v1.0.2:hermes_cli/container_boot.py:175-199,263-287`. Absorbs `0.20.0__0.20.1.files.md:L89`, `1.0.1__1.0.2.md:L244`.

### gateway-persist-run-intent

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.23.6|1.0.2|Write selected slot's missing durable run intent.|`v0.23.6:hermes_cli/container_boot.py:314-348`|

- `gateway_state.json` / each-home, selected s6 autostart slot, after root seed. Introduced 0.23.6; last carried 1.0.2.
- 0.23.6 — `v0.23.6:hermes_cli/container_boot.py:105-157,314-348`. (1) Fold multiplexed named intents into root; exclude foreground-owned slots and nonstandalone children. (2) On proven chosen slot, existing mapping, null/missing desired_state and old running/degraded/draining → preserve every other field and atomic compact write `desired_state:'running'`. Absent, invalid, nonnull, stopped: no write. Needed = exactly (1)+(2); marker = non-null intent, not release-specific. Never guess container argv/services; owe. Fixture degraded+null+timestamp=17 → running desired, unchanged old state and timestamp. Absorbs `0.23.5__0.23.6.files.md:L48`, `1.0.1__1.0.2.md:L245`.

### multiplex-persist-default

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.5|0.23.3|Persist resolved implicit topology and retired opt-out notice.|`v2026.9.24:hermes_cli/gateway_multiplex_mode.py:170-198`|
|0.23.4|1.0.2|Count run-elsewhere profiles for eligibility.|`v0.23.4:hermes_cli/gateway_multiplex_mode.py:165-186`|

- `config.yaml` / root; start of gateway after summary, may also write root notice. Introduced 0.21.5; last carried 1.0.2.
- 0.21.5 — `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:107-198,228-289`. (1) Named standalone guard and explicit truthy setting short circuit. Evaluate eligible fleet, blockers for supervision, secondary owner/installed service, conflicting credentials/ports, host capability. Error is blocker. A dead pid is not a live gateway, but stopped does not imply no installed service. (2) Only resolved `default`/`retired-opt-out`, when raw top-level alias or else nested value isn't literal true: remove alias and set nested gateway.multiplex_profiles=true, preserve siblings. (3) Only retired false branch writes `RETIRED_OPT_OUT_REASON+'\n'` after config. No second summary. Fixture retired false plus all guards proven clear → nested true+notice; existing true/no proof → no edit. No global proof from flag alone. Owe missing host/env inputs. `v1.0.2:hermes_cli/gateway_multiplex_mode.py:147-243,253-283,315-328`. Absorbs `0.21.4__0.21.5.md:L41`, `0.22.0__0.22.2.md:L65`.

- 0.23.4 — when counting profiles to determine the single-profile blocker, include profiles running elsewhere as well as parked ones; reversible without restarting the host. This does not authorize assuming a remote profile's secrets or service state. `v0.23.4:hermes_cli/gateway_multiplex_mode.py:165-186`.

### pairing-merge-directories

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.20.5|Active wins; union missing keys from alternate.|`v2026.8.3:gateway/pairing.py:340-376`|
|0.20.6|0.21.5|Resolve default path at construction.|`v2026.8.27:gateway/pairing.py:80-86,451-477`|
|0.21.6|1.0.2|Also accept BOM.|`v0.21.6:gateway/pairing.py:252-275`|

- `pairing/*.json` or `platforms/pairing/*.json` / each-home, start of PairingStore. Introduced before 0.20.0; last carried 1.0.2.
- floor — `v2026.8.3:gateway/pairing.py:340-396`. (1) Select active path by tagged layout resolver, not always new; skip same real dir or missing alternate. For each alternate regular `*.json`, load dictionary; ignore empty/nonmapping/unreadable in accordance with loader. (2) Merge alternate then current, **active wins**. Needed iff any resulting dict differs. Only then write pretty UTF-8 no ASCII escapes, secure 0600; preserve source and untouched files. Completion = no alternate-only key, no release marker. Fixture `{a:1,b:2}` alternate + `{b:3}` active → `{a:1,b:3}` active. No rehash of grants. Absorbs `0.20.0__0.20.1.files.md:L167`, `1.0.1__1.0.2.md:L253`.

- 0.20.6 — default pairing directory is resolved at construction instead of import, explicit profile selects its own active home. `v2026.8.27:gateway/pairing.py:80-86,396-407,451-477`.
- 0.21.6 — UTF-8-sig reader admits an otherwise valid BOM-prefixed alternate or active dictionary. `v0.21.6:gateway/pairing.py:252-275,292-312`; fixture alternate BOM object + absent dest → same keys merged, source retained.

### routing-import-mirror

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.20.0|Import only missing valid entries.|`v2026.8.3:gateway/session.py:1284-1393`|
|0.20.1|0.20.3|Include active-turn fields; mirror failure after successful primary save is nonfatal.|`v2026.8.13:gateway/session.py:1374-1428,1572-1586`|
|0.20.4|0.20.5|Select active or explicit store.|`v2026.8.18:gateway/session.py:1294-1392`|
|0.20.6|0.21.2|Reconcile fallback-only baseline after DB returns.|`v2026.8.27:gateway/session.py:1441-1543`|
|0.21.3|0.21.3|Default peer placement; UTF-8 snapshot.|`v2026.9.14:gateway/session_persistence.py:155-170,474-482`|
|0.21.4|0.21.5|Preserve transport profile.|`v2026.9.21:gateway/session.py:555-598`|
|0.21.6|0.22.2|Accept BOM and prompt pin.|`v0.21.6:gateway/session_persistence.py:265-315`|
|0.22.1|0.22.1|Exclude retired ids.|`v0.22.1:gateway/session_persistence.py:279-364`|
|0.22.3|0.23.4|Scoped retirement fences.|`v0.22.3:gateway/session_persistence.py:316-414`|
|0.23.5|0.23.5|Hold eligible unparsed plugin rows.|`v0.23.5:gateway/session_persistence.py:405-480`|
|0.23.6|1.0.0|Byte-identical rows retain timestamps.|`v0.23.6:persistence/sqlite/gateway/routing.py:133-157`|
|1.0.1|1.0.2|Cold snapshot then combined healed save.|`v1.0.1:gateway/session_persistence.py:393-495`|

Additional absorbs: `0.20.0__0.20.1.files.md:L55`, `0.20.0__0.20.1.stores.md:L58`, `0.20.3__0.20.4.md:L158`, `0.20.5__0.20.6.stores.md:L72`, `0.21.2__0.21.3.md:L70`, `0.21.5__0.21.6.stores.md:L73`, `0.23.4__0.23.5.md:L33`, `0.23.5__0.23.6.stores.md:L68`.

- S / start of SessionStore; reads J, writes only launch-home namespace, possible mirror on normal save. Introduced before 0.20.0; last carried 1.0.2. Needed = parseable or expressly held mirror row missing from both valid and held DB rows in exact scope, not fenced under target rules. No one-shot stamp: a later downgrade can add another entry. Completion = eligible keys in DB with target serializer; J retained.
- floor — `v2026.8.3:gateway/session.py:1284-1393,1525-1545` uses UTF-8, DB first, fills missing on subsequent save. Scope `str(Path(sessions_dir).resolve())`, fallback string. Never blanket-adopt `scope=''`.
- 0.20.1 — updated entry serialization/snapshot save; use target `SessionEntry.from_dict/to_dict`, not today's schema. `v2026.8.13:gateway/session.py:1374-1428`.
- 0.20.4 — active-scope DB accessor, unless explicit DB pinned; failure is fallback, not permission to borrow root. `v2026.8.18:gateway/session.py:1294-1392,1444-1535,1660-1703`.
- 0.20.6 — fallback-only baseline: recover durable entries absent from baseline by setdefault, untouched baseline yields to durable, dirty current wins, never revive baseline key removed in current. Stopped normal scan has no volatile dirty baseline. `v2026.8.27:gateway/session.py:1441-1543,1657-1705,1730-1736`.
- 0.21.3 — default peer DB selection under active secondary scope targets launch store, no wrong-store fallback; mirror emits private UTF-8 rather than default ASCII escaping (surrogate fallback). `v2026.9.14:gateway/session_persistence.py:155-170,474-482`.
- 0.21.4 — keep nonempty string transport_profile, invalid/absent omitted. `v2026.9.21:gateway/session.py:522-526,555-598`.
- 0.21.6 — BOM-tolerant UTF-8-sig. `git grep -n 'utf-8-sig' v0.21.6 -- gateway/session_persistence.py gateway/session.py`.
- 0.22.1 — skip retired session IDs; per-owner lookup, not just launch store. `v0.22.1:gateway/session_persistence.py:279-364`.
- 0.22.3 — fence by routing namespace, skip before entry validation; recheck on write, strip refused entries. `v0.22.3:gateway/session_persistence.py:316-414,551-600`.
- 0.23.5 — preserve raw entries unparseable only because platform unavailable, including in snapshot; never load the plugin to classify. `v0.23.5:gateway/session_persistence.py:405-480`.
- 0.23.6 — replace by delta: snapshot pairs, batches of 5,000 via json_each, delete absent/retired keys only in this scope, upsert with WHERE entry_json IS NOT excluded.entry_json. Preserve timestamp on byte-identical values; older full-scope save replaced rows. `v0.23.6:persistence/sqlite/gateway/routing.py:133-157`; `v0.23.6:persistence/sqlite/gateway/_routes.py:76-141`.
- 1.0.1 — cold snapshot/held map, baseline after origin heal, combined post-evaluation save. `v1.0.1:gateway/session_persistence.py:393-495,753-866,1038-1098`. (1) Load scoped DB JSON; parse by tagged codec; preserve valid held rows. (2) Iterate J object in order, ignore `_` keys, DB/held duplicates, non-dicts, malformed entries; test per-key retirement using session_id, count skipped. No unconditional unlink/rename/write. (3) Heal origins/ended targets per next routines, save once all settled; replace only this scope incl. write-time fence; no overwriting other scopes if read failed. Preserve unknown platform bytes according to target, not dummy `Platform`. Enabled mirror may serialize full snapshot; failed DB write can fall back to J; never confuse failure with successful import. Times on DB writes use writer clock; compare JSON content independent of those stamps. Fixture: DB `a:S`, J `_README`, `a:T`, bad scalar, valid `b:U` → only add `b`, retain other scope; fenced b omitted. Never guess real path after installation move; report unprovable scope.
- Absorbs `0.20.0__0.20.1.files.md:L58`, `0.21.3__0.21.4.stores.md:L81`, `0.22.0__0.22.2.md:L84`, `0.22.2__0.22.1.stores.md:L56`, `0.22.1__0.22.3.stores.md:L93`, `0.22.3__0.22.4.md:L121`, `0.22.4__0.22.5.md:L97`, `0.23.2__0.23.3.files.md:L45`, `1.0.0__1.0.1.stores.md:L56`, `1.0.1__1.0.2.md:L248`.

### routing-normalize-entry

|First|Last|Codec delta|Source|
|---|---|---|---|
|floor|0.20.0|Normalize legacy flush flag, dates, counters and model.|`v2026.8.3:gateway/session.py:854-974`|
|0.20.1|0.21.3|Paired active-turn fields.|`v2026.8.13:gateway/session.py:901-908`|
|0.21.4|0.21.5|Transport profile.|`v2026.9.21:gateway/session.py:555-598`|
|0.21.6|0.22.2|Plain yolo and optional prompt pin.|`v0.21.6:gateway/session.py:545-621`|
|0.22.1|1.0.2|Nullable yolo_toggle distinct from old boolean.|`v0.22.1:gateway/session.py:484-630`|

- S and enabled J / ordinary save of a loaded routing snapshot; introduced before 0.20.0; last carried 1.0.2. Not a reason to create a mirror or rewrite every static transcript. Needed = eligible save with a recognized legacy entry whose target decoder/encoder changes a representation below (not just JSON whitespace). Preserve held plugin rows raw; reject unsafe paths rather than correcting IDs. Completion = target representation round-trips. Fixture `memory_flushed:true` without expiry_finalized → expiry_finalized=true, no obsolete key. A nullable explicit false toggle must survive.
- floor — `v2026.8.3:gateway/session.py:854-974`: require session_key/session_id and both ISO dates, strict filename guard for id, relaxed logical key guard permits interior `/`; optional invalid resume timestamp → None, metadata dict, chat_type default dm, missing numeric counters zero, cost_status unknown, legacy memory_flushed fallback for expiry_finalized, sanitize model_override. Preserve target-declared fields; never rewrite user JSON arbitrarily.
- 0.20.1 — `v2026.8.13:gateway/session.py:901-908,942-954,998-999`: write active_turn_token and optional ISO active_turn_started_at; invalid/empty token clears both.
- 0.21.4 — `v2026.9.21:gateway/session.py:522-526,555-598`: only nonempty string transport_profile survives.
- 0.21.6 — `v0.21.6:gateway/session.py:545-621`: add plain yolo and sanitized optional prompt_pin. Invalid pin omitted.
- 0.22.1 — `v0.22.1:gateway/session.py:484-630`: yolo_toggle present wins, else only literal old yolo=true → True, all other old states unknown; write legacy yolo as boolean and yolo_toggle nullable. No reconstruction of old explicit OFF. Absorbs `0.20.0__0.20.1.files.md:L55`, `0.21.3__0.21.4.stores.md:L81`, `0.21.5__0.21.6.stores.md:L73`, `0.22.1__0.22.3.files.md:L62`.

### routing-restore-origin

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.6|1.0.2|Restore only an origin that regenerates the same key.|`v0.22.6:gateway/session_route_recovery.py:32-68`|

- S / SessionStore load, after DB/J import before stale-owner evaluation. Introduced 0.22.6; last carried 1.0.2.
- 0.22.6 — `v0.22.6:gateway/session_persistence.py:379-401`; `v0.22.6:gateway/session_route_recovery.py:32-68`. Needed = origin None, owning row has reconstructable same-platform source and generated key exactly equals stored key. (1) Read owner via key; prefer valid stored origin else require chat_id; stringify, default chat_type=dm, preserve thread/user/display/profile. (2) Use entry platform else stored source; validate against canonical key generation/config, fill only if equal, persist on save, no new session. Fixture matching DM row → populated origin; same chat/different thread or disabled plugin → unchanged/owed when ambiguous. No marker except value. Absorbs `0.22.5__0.22.6.stores.md:L44`, `1.0.1__1.0.2.md:L249`.

### routing-restore-captured-owner

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.23.6|1.0.2|With bounded ancestry and no competitor, restore captured delegate's owner.|`v0.23.6:gateway/session_recovery.py:36-92`|

- S / gateway load and lookup; after session provenance/backfill and before generic ended-peer recovery. Introduced 0.23.6; last carried 1.0.2.
- 0.23.6 — `v0.23.6:gateway/session_recovery.py:36-92`; `v0.23.6:gateway/session.py:1012-1039,1082-1100,1142-1160`. (1) Classify non-chat-owned delegate (`_delegate_from` or created_source=subagent; explicit reset/adoption excluded); bounded acyclic parent proof, reject >16 hops per source guard, missing/foreign-key/younger ancestor. Require no competing nondelegate live, newer-starting, or later-ending row outside chain; ended owner must be session_switch ended no earlier than child's start. (2) Only if proof succeeds, reopen owner under target guards (freeze reset children, clear only automatic archive), CAS route away from captured child, retain settings/origin, clear active_turn_token, active_turn_started_at, resume_reason, last_resume_marked_at, set resume_pending/suspended false. Never reparent transcript. Needed = referenced child and entire proof; completion = owner routed. Fixture same-key switched parent P→delegate C with no competitor → P; with second live competing row → unchanged. Reopen DB writes use real writer timestamps where applicable. No inference from transcript text. Absorbs `0.23.5__0.23.6.stores.md:L54`.

### routing-heal-ended-peer

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.22.2|Try peer recovery before dropping an ended handle.|`v2026.8.3:gateway/session.py:1390-1510`|
|0.22.1|0.22.1|Resolve owner store by key.|`v0.22.1:gateway/session_persistence.py:317-391`|
|0.22.3|1.0.2|Check local receipt before peer or stale verdict.|`v0.22.3:gateway/session_persistence.py:416-505`|

- S, J / SessionStore startup. Introduced before 0.20.0; last carried 1.0.2. Needed = ended referenced row AND deterministic tagged verdict changes pointer/removes route; missing row not ended. No general purge of ended history.
- floor — `v2026.8.3:gateway/session.py:1390-1510`. Check row end_reason, try peer recovery before dropping stale handle. Do not destroy legacy SQL-less session.
- 0.22.1 — owner store from key rather than launch store, revised local authority and retirement handling. `v0.22.1:gateway/session_persistence.py:317-391`.
- 0.22.3 — local receipt first: same id keep; different id replace shallow copy. Else compare peer, origin, scope, profile, compression/reset. Recovery same id keeps counters, alternate live tip retains prompt pin only for compression tip; definitive stale prune. DB error or missing target is not a deletion decision. `v0.22.3:gateway/session_persistence.py:187-225,416-505`. (1) Evaluate on merged entries. (2) Apply only determined target/removal then save, no disabled-mirror full write after successful DB save. Fixture ended parent with verified live tip → tip; suspended/unavailable owner → do not infer. Completion = resolved mapping. Runtime-specific failed recoveries belong to §6. Absorbs `0.22.1__0.22.3.files.md:L62`, `0.22.4__0.22.5.md:L97`.

### routing-strip-retired-mirror

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.3|1.0.2|Remove fenced mirror keys even when full mirroring is off.|`v0.22.3:gateway/session_persistence.py:43-88`|

- J / SessionStore load/save, after fences in S. Introduced 0.22.3; last carried 1.0.2.
- 0.22.3 — `v0.22.3:gateway/session_persistence.py:43-88,352-414,551-600`; `v0.22.3:hermes_state_mutation_retirement.py:320-368,402`. (1) Require successful DB load and skipped retired entry (not a shadowed duplicate), or direct targeted strip. Use target SQL's own marker/namespace fence, malformed fence JSON conservative, expiries per seven-day horizon, main namespace local-owner check. (2) Enabled mirror: save target `_README` + serialized entries, excluding refused keys. Disabled mirror successful DB save: reread J, preserve underscores/non-dicts/missing/nonstring IDs and all unfenced entries; optionally restrict to supplied IDs. Rewrite only if shrinks. No file creation to acknowledge a strip. Completion = no matching fenced keys, not a release stamp. Fixture same sid under two namespaces with only one fence → only matching key removed, `_notes` remains in disabled mode. Use controlled clock for expiring fences; not dead-process leases. `v1.0.2:persistence/sqlite/gateway/_routes.py:76-138`. Absorbs `0.22.1__0.22.3.files.md:L54`, `0.23.2__0.23.3.files.md:L45`, `1.0.1__1.0.2.md:L250`.

### routing-adopt-slack-peer

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.21.3|Move eligible old key and rewrite peer.|`v2026.8.3:gateway/session.py:1734-1778`|
|0.21.4|0.23.2|Carry receiving transport profile.|`v2026.9.21:gateway/session_recovery.py:239-294`|
|0.23.3|1.0.2|Typed peer writer and explicit messaging lane.|`v0.23.3:gateway/session_recovery.py:339-394`|

- S + J / matching Slack lookup only. Introduced before 0.20.0; last carried 1.0.2. Needed only if old key exists, new absent and scope identity provable. First requesting workspace wins unscoped DM; never choose one offline. Unscoped channel/group cannot be claimed. Preexisting scoped entries never overwritten.
- floor — `v2026.8.3:gateway/session.py:1734-1778,2348-2388`. Move not copy, update session_key/origin/platform/chat_type, save then rewrite peer. Same conversation id, no transcript copy.
- 0.21.4 — receiving bot's actual transport_profile when known, not runtime namespace. `v2026.9.21:gateway/session_recovery.py:239-294,326-349`.
- 0.23.3 — typed peer writer with explicit messaging_lane rather than reduced-signature fallback. `v0.23.3:gateway/session_recovery.py:339-394`. Fixture old entry workspace W, matching source W/new key absent → old gone, new targets same id, peer W; missing request/first claimant → owe not mass-rewrite. `v1.0.2:gateway/session_recovery.py:423-451`. No unique release marker. Absorbs `0.20.0__0.20.1.stores.md:L203`, `0.21.3__0.21.4.stores.md:L81`, `0.23.2__0.23.3.files.md:L46`, `1.0.1__1.0.2.md:L256`.

### telegram-topics-v2

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.21.0|Repair old non-cascading FK and stamp 2.|`v2026.8.3:hermes_state.py:8468-8567`|

- S / enable or bind on used topic family only. Introduced before 0.20.0; last carried 0.21.0. 0.21.1 replaces this standalone FK heal by profile-based rebuild; nonstock profiled broken FK no longer healed.
- floor — `v2026.8.3:hermes_state.py:8468-8567`. (1) Create missing mode/bindings/indexes only in already activated family. Read state_meta version, non-digit/missing=0. (2) If <2 and PRAGMA foreign_key_list binding contains sessions reference with on_delete != CASCADE, rebuild named columns into `_new`, drop/rename and recreate UNIQUE session_id and nonunique (user_id,chat_id) indexes. No FK at all is not this predicate. (3) Set text `2`; never downstamp profiled/later tables. Needed = missing objects or unstamped/old recognized family, not a row count. Fixture v1 with existing session and binding → retained with cascade and `2`; absent both → untouched. Absorbs `0.20.0__0.20.1.stores.md:L202`, `0.21.0__0.21.1.state.md:L59`.

### telegram-topics-v3

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.1|0.21.3|Rebuild preprofile topic tables on write; old profile is default.|`v2026.9.7:hermes_state_telegram.py:25-63`|
|0.21.4|1.0.2|Also repair on missing-column read; filter orphan bindings.|`v2026.9.21:hermes_state_telegram.py:103-169`|

- S / feature open/write; introduced 0.21.1; last carried 1.0.2. Needed = used mode/bindings and either missing target object, preprofile column shape or missing/old text stamp; never create both solely because S exists.
- 0.21.1 — `v2026.9.7:hermes_state_telegram.py:25-63,110-148`. On enable/bind: create/rebuild only table lacking profile_name; copy every old row with literal `'default'` even in named home, FK errors not silently discarded. Reads of old tables can return empty until write. Profile column already present → no arbitrary FK/PK correction.
- 0.21.4 — `v2026.9.21:hermes_state_telegram.py:26-63,103-169,251-257`. Also same upgrade/retry on read failing specifically no such column: profile_name, not missing table. (1) Mode then bindings; drop stale `_new`, rename original `_legacy`, create canonical, copy explicit columns, bindings only WHERE EXISTS sessions.id=session_id, drop old. (2) Unique session_id, nonunique `(profile_name,user_id,chat_id)`; UPSERT stamp `3` last. Complete marker both PKs and indexes on stock histories. Fixture valid + orphan → only valid default binding, both modes preserved; all-profiled custom shape not repaired by deletion. `v1.0.2:persistence/sqlite/gateway/_routes.py:364-402`. Absorbs `0.21.0__0.21.1.state.md:L54`, `0.21.3__0.21.4.stores.md:L78`, `0.22.3__0.22.4.md:L130`, `1.0.1__1.0.2.md:L255`.

### delivery-add-adapter-profile

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.6|1.0.2|Add nullable adapter_profile; no inferred backfill.|`v2026.8.27:gateway/delivery_ledger.py:99-136`|

- S / open delivery obligations ledger (lazy); introduced 0.20.6; last carried 1.0.2.
- 0.20.6 — `v2026.8.27:gateway/delivery_ledger.py:99-136`. (1) If delivery_obligations exists without adapter_profile, ALTER ADD `adapter_profile TEXT`. (2) Verify column; old rows NULL, existing profile never overwritten. Do not infer bot from session owner, send, acquire, reclaim or prune. Fixture pending old item → identical + NULL, no ledger → unchanged. Marker = additive column. `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:33-53`. Absorbs `0.20.5__0.20.6.stores.md:L119`, `0.22.4__0.22.5.md:L148`, `1.0.1__1.0.2.md:L254`.

### rooms-reconcile-authority

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|0.21.1|Core room authority schema and event-byte backfill.|`v2026.8.31:gateway/hosted_rooms.py:440-653`|
|0.21.2|0.22.2|Default standalone placement moves to shared-state.db.|`v2026.9.11:gateway/hosted_rooms.py:402-426`|
|0.22.1|0.22.6|Canonical gateway also opens profile placement.|`v0.22.1:gateway/session_hosted_service.py:94-99`|
|0.22.7|0.23.0|Event-kind index.|`v0.22.7:gateway/hosted_rooms.py:379-407`|
|0.23.1|1.0.2|Owed revokes with no room FK.|`v0.23.1:gateway/hosted_rooms.py:153-170`|

- H / open of room repository, unconditional **within this opener only**; introduced 0.21.0; last carried 1.0.2. Needed = used room store fails tagged `_schema_is_current` (column subsets, ordered remote PK, named indexes), not existence of an isolated disbanded room. Includes first-add backfill and tombstone insert executed inside this initializer. Complete readiness on same physical placement.
- 0.21.0 — `v2026.8.31:gateway/hosted_rooms.py:195-266,440-653`: hosted_rooms, hosted_room_events, hosted_room_retired_ids, hosted_room_links, hosted_room_remote_runs, hosted_room_revoked_grants, hosted_room_peer_reservations, idx_hosted_room_events_cursor. Root state by default.
- 0.21.2 — same declarations, default now root shared; no automatic transfer yet. `v2026.9.11:gateway/hosted_rooms.py:402-426`.
- 0.22.1 — canonical gateway additionally opens its profile state placement. `v0.22.1:gateway/session_hosted_service.py:94-99`; no merging unrelated named rooms.
- 0.22.7 — also idx_hosted_room_events_kind(room_id,kind,seq). `v0.22.7:gateway/hosted_rooms.py:379-407`.
- 0.23.1 — also hosted_room_owed_revokes; exact 10 fields incl held DEFAULT 0 and PK(room_id,member_id,grant_digest), deliberately no room FK. `v0.23.1:gateway/hosted_rooms.py:153-170,407-432`.
- Algorithm: (1) FK on, BEGIN IMMEDIATE; copy target `_SCHEMA_DDL` in order. Add missing room authority_gateway_id DEFAULT 'legacy', authority_epoch DEFAULT 1, event_bytes DEFAULT 0; events actor_json compact sorted `{id:'legacy',kind:'system'}`, nullable authority_epoch. **Only first ADD** of event_bytes computes sum BLOB lengths of event_id,kind,actor_json,payload_json per room, empty→0. (2) INSERT OR IGNORE disbanded ids with disbanded_at as retired_at. Missing lineage or wrong remote PK: staged `_migrating` rebuild using explicit named receipt fields, absent home/gateway/epoch get `'legacy','legacy',1` (not COALESCE for present NULL); INSERT OR IGNORE, swap, create cursor/kind indexes, verify readiness. Preserve evidence/report if inputs would cause loss. `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:29-126,147-248`. Fixture old disbanded R, non-ASCII event → corresponding byte (not char) total, permanent R; existing zero counter remains zero. Latest marker owed table, earlier markers from delta. Absorbs `0.20.6__0.21.0.stores.md:L51`, `0.22.2__0.22.1.stores.md:L70`, `0.22.6__0.22.7.md:L25`, `0.23.0__0.23.1.stores.md:L83`, `1.0.1__1.0.2.md:L194`–`L198`.

### rooms-import-pre-isolation

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.4|0.22.7|Copy missing root rooms into shared store; receipt even for zero.|`v2026.9.21:gateway/hosted_rooms_legacy_import.py:21-143`|
|0.23.0|1.0.2|Exclude router claims before cloning.|`v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29`|

- `shared-state.db` / root, first room store open, including unready reads, immediately after authority DDL. Introduced 0.21.4; last carried 1.0.2; **not reversed or removed** by later handoff. Needed: used standalone destination with no hosted_room_legacy_imports row `source='state.db'`, or pre-isolation room source requiring this destination; missing empty stores alone do not enable rooms. Source only sibling root S.
- 0.21.4 — `v2026.9.21:gateway/hosted_rooms_legacy_import.py:21-143`: skip leases, receipts and `_next`/`_migrating`; copy complete missing rooms plus unscoped rows.
- 0.23.0 — also skip hosted_room_router_claims **before** table cloning. `v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29,69-115`.
- Algorithm: (1) Savepoint; snapshot original target parent ids. RO source: tables GLOB hosted_room*, parents first then lexical. Clone missing table DDL only, intersect columns in source order + explicit legacy defaults, omit other absent fields, no trigger/index cloning. (2) For room_id tables plain INSERT only rows outside original target set (skip whole colliding room); other tables INSERT OR IGNORE. If old parent lacked event_bytes recalc only copied ids. (3) Record `(source='state.db',imported_at=clock,rooms=count)` even when source absent (0). Roll back savepoint on OSError/sqlite error, leave unreceipted and owe/retry; no source writes. Do not import twice after purge. Newest `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35-147`. Fixture source A,B; target B with different history → only A+children, rooms=1; absent source/used target → 0. Compare time range. Markers = receipt row, not schema of S. Absorbs `0.21.3__0.21.4.stores.md:L46`, `0.22.0__0.22.2.md:L99`, `0.22.3__0.22.4.md:L142`, `0.22.4__0.22.5.md:L124`, `0.22.5__0.22.6.stores.md:L65`, `0.22.7__0.23.0.md:L35`, `1.0.1__1.0.2.md:L199`.

### rooms-handoff-standalone

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.6|0.22.7|Fence standalone authority, copy eligible rooms to root gateway, receipt source.|`v0.22.6:gateway/hosted_rooms_gateway_import.py:49-97`|
|0.23.0|1.0.2|Exclude router claims in shared copying helper.|`v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29`|

- Root `shared-state.db` AND root S / startup before canonical service and repeated once after ready; separate from forward import, which the shared opener can perform first. Introduced 0.22.6; last carried 1.0.2. Needed = actual sibling source, durable local installation identity, and handoff schema absent or eligible live local/fenced-unreceipted room. No named-profile fan-in, no global import-complete flag.
- 0.22.6 — `v0.22.6:gateway/hosted_rooms_gateway_import.py:49-97,120-183`; source demote then destination copy with `only=`.
- 0.23.0 — also omit router claims before cloning; both triggers retained. `v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29,69-115`; `v1.0.2:gateway/session_hosted_service.py:326-355`.
- Algorithm: (1) Resolve local `install:<install_id>`, handoff `<local>:gateway-store`. Page live rooms, CAS local authority to handoff epoch+1, append authority.lost; never delete source. Establish `hosted_room_gateway_handoffs(room_id PK,handed_at)` on this feature's access. (2) Select fenced ids without source receipt; exclude destination rooms **and retired_ids** from copy. Shared copier only=missing; skip unscoped rows and driver leases/router claims. For sorted missing append authority.claimed at next_seq in destination, increment epoch again, bump revision/next_seq/time; INSERT OR IGNORE `gateway.hosted.owner.v1:<room_id>` with host owner. (3) After destination commit record ALL fenced ids, even known or retired, at common time. Repeat after ready; offline no interventions → no change. Error after demotion leaves retryable fence, not successful handoff. Exact `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-149`; `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py` (`git grep -n 'def import_fenced_rooms\|def record_room_handoff' v1.0.2`). Fixture local epoch 1 → source handoff 2, dest local 3 with distinct events; known dest untouched, both marked. No owner ID or installation ID invention. Stale runtime writer checks never authorize superseded generation; strip process bootstrap, compare clock/owner as parameters. Source marker, not mere dest existence. Absorbs `0.22.5__0.22.6.stores.md:L73`, `0.22.7__0.23.0.md:L36`, `1.0.1__1.0.2.md:L251`–`L252`.

### rooms-driver-schema

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|1.0.2|Create driver objects or rebuild obsolete task CHECK.|`v2026.8.31:gateway/hosted_room_driver.py:310-473`|

- H / first driver verb, not plain room open. Introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_room_driver.py:310-473`; (1) Used family incomplete → create leases/tasks and status index `(room_id,status,source_event_seq,created_at,task_id)`, validate columns + room FKs. (2) When objects present but CHECK SQL lacks either quoted `'stopping'` or `'deferred'`, rebuild via `_TASK_COLUMN_ORDER` into `_next`, restore index, validate. Repeat readiness check after partial schema initialization. Unsupported column/FK layout refuses, do not erase. Fixture old CHECK one queued task → exact same row accepts both states; empty unused stays absent. No lease reclamation. Completion = objects/current CHECK, marker presence only. `v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154-224`. Absorbs `0.20.6__0.21.0.stores.md:L73`, `0.22.3__0.22.4.md:L150`, `1.0.1__1.0.2.md:L200`–`L201`.

### rooms-replica-schema

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|1.0.2|Complete used replica family without fetching events.|`v2026.8.31:gateway/hosted_room_replicas.py:62-102`|

- H / replica access, lazy; introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_room_replicas.py:62-102`. (1) Ensure base schema first, only on existing used replica family. (2) Create missing hosted_room_replicas (room_id PK), hosted_room_replica_events (room_id,seq PK), no fetch/backfill/index/stamp. Needed = either exists but counterpart absent. Fixture one replica, event table absent → row unchanged, empty event table; neither → neither. Absorbs `0.20.6__0.21.0.stores.md:L81`, `1.0.1__1.0.2.md:L202`.

### rooms-policy-schema

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|0.22.2|Policy tables and pending/active indexes.|`v2026.8.31:gateway/hosted_room_policy_checkpoint.py:56-134`|
|0.22.1|0.22.5|User-thread partial index.|`v0.22.1:gateway/hosted_room_policy_checkpoint.py:21-58`|
|0.22.6|1.0.2|Capacity singleton, only increases.|`v0.22.6:gateway/hosted_room_policy_checkpoint.py:116-132`|

- H / policy service preparation; lazy relative to ordinary room store, mandatory on policy preparation. Introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_room_policy_checkpoint.py:56-134`: `hosted_room_policy_{cursors,threads,events,watermarks,publications,transcript,transcript_state}`, indexes `idx_hosted_room_policy_pending`, `idx_hosted_room_policy_events_active`. No per-room stamp from DDL.
- 0.22.1 — add `idx_hosted_room_user_thread` over room event log (JSON thread id,seq, partial message.user). `v0.22.1:gateway/hosted_room_policy_checkpoint.py:21-58`.
- 0.22.6 — add `hosted_room_policy_capacity`, singleton 1. `v0.22.6:gateway/hosted_room_policy_checkpoint.py:30-62,116-132`. (1) Existing policy family: create missing declarations, then upsert max_active_events=MAX(stored,excluded). Service supplies `1+2*MAX_DISCUSSION_MEMBERS*max_rounds` (default 6 members/3 rounds; bad paired config→defaults), direct ctor 64; clamp [64,2**63-2]. (2) Needed iff missing declaration, singleton absent or below determinable requested capacity. No shrink or replay from capacity increase alone. Unknown effective backend config → owe unknown increase, do not invent. Fixture old max 100, requested 64 → 100; 80→120 for requested 120. Marker table vs row independent. `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:39-109,415-430`. Absorbs `0.20.6__0.21.0.stores.md:L60`, `0.22.2__0.22.1.stores.md:L78`, `0.22.5__0.22.6.stores.md:L81`, `1.0.1__1.0.2.md:L203`.

### rooms-policy-replay

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|0.21.0|Stamp 1; fill transcript through existing cursor.|`v2026.8.31:gateway/hosted_room_policy_checkpoint.py:166-270`|
|0.21.1|0.22.2|Late terminal receipt survives active-thread compaction.|`v2026.9.7:gateway/hosted_room_policy_checkpoint.py:202-233`|
|0.22.1|0.22.5|Stamp 4 resets per-room projections.|`v0.22.1:gateway/hosted_room_policy_checkpoint.py:252-314`|
|0.22.6|0.22.6|Configured capacity.|`v0.22.6:gateway/hosted_room_policy_checkpoint.py:116-145`|
|0.22.7|0.22.7|Interpret assignment events.|`git diff v0.22.6 v0.22.7 -- gateway/hosted_room_policy_checkpoint.py`|
|0.23.0|0.23.0|Interpret routed and continued events.|`git diff v0.22.7 v0.23.0 -- gateway/hosted_room_policy_checkpoint.py`|
|0.23.1|1.0.2|Stamp 5; do not settle an overtaking message.|`v0.23.1:gateway/hosted_room_policy_checkpoint.py:317-379`|

- H / progressive on eligible room sync, after policy schema, handoff and copied events; introduced 0.21.0; last carried 1.0.2. Iterate live rooms with existing projection/actual service authority evidence; default standalone local authority, canonical ownership receipt; not every dormant/disbanded id. Needed per room: missing/old transcript stamp on existing projection, OR through_seq below durable latest; newer stamp skips older variant. Never use MAX(stamp) over rooms. Completion = correct per-room stamp **and cursor caught up**, not either alone.
- 0.21.0 — `v2026.8.31:gateway/hosted_room_policy_checkpoint.py:166-270,440-521`. Stamp 1: backfill only through preexisting cursor: settlements mapped by message_event_id, ordered user/settled member messages with nonempty thread; upsert refs, latest 24 per thread. Then ordinary page replay. No wholesale reset.
- 0.21.1 — `v2026.9.7:gateway/hosted_room_policy_checkpoint.py:90-102,202-233`. After active discussion compacted, a late terminal receipt still updates publications/watermarks and reads a matching durable member event for transcript. Does not recreate the compacted active projection. Fixture late settlement after room.activity → publication persisted, no reopened active thread.
- 0.22.1 — stamp 4, clear/rebuild four projection tables; no released intermediate 2/3 in this chain. `v0.22.1:gateway/hosted_room_policy_checkpoint.py:252-314`.
- 0.22.6 — configurable capacity for bounded replay, shared with schema above; `v0.22.6:gateway/hosted_room_policy_checkpoint.py:116-145`.
- 0.22.7 — lead routing event interpretation; use this release's handler dispatch, not v5 handler. `git diff v0.22.6 v0.22.7 -- gateway/hosted_room_policy_checkpoint.py`.
- 0.23.0 — capped-discussion Continue and router event semantics; stamp still 4. `git diff v0.22.7 v0.23.0 -- gateway/hosted_room_policy_checkpoint.py`.
- 0.23.1 — stamp **5**: old settlement must not close newer message on thread, overtaken Continue must not strand it. `v0.23.1:gateway/hosted_room_policy_checkpoint.py:317-379`.
- Read-only differences, not migration variants: 0.23.2 includes retained source users in `_discussion_events` output; later historical roster expansion is a snapshot read, not a cursor or event rewrite (`v0.23.2:gateway/hosted_room_policy_checkpoint.py:100-130,200-228`; `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:140-166,194-246`).
- Algorithm: (1) Require room; insert zero cursor if absent. For absent/pre-v5 state delete **only this room** from policy events, threads, watermarks, transcript; reset through_seq/stopped_through_seq=0, leave updated_at; upsert 5, commit. Preserve original events, publications, admissions, capacity. (2) To latest_seq=next_seq-1 page ascending bounded by 500 and encoded byte limit; apply each tagged handler in immediate txn; CAS cursor, reload on change; set updated_at=float(last.created_at or 0). Cursor beyond durable tip / empty nonadvancing page → report unfinished, don't skip gap. (3) Verify all eligible rooms, including a 5 stamped before crash with cursor behind. No live discussion or fanout. `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:126-193,247-388,431-472`. Fixture A version 4, B version 5 at tip, C version 5 behind → reset/replay A only, drain C without reset, B unchanged; preserve publications, old settlement must leave newer message pending. Markers 1/4/5 only for respective room, not guaranteed writer of entire DB. Absorbs `0.20.6__0.21.0.stores.md:L64`, `0.22.0__0.22.2.md:L107`, `0.22.2__0.22.1.stores.md:L78`, `0.23.0__0.23.1.stores.md:L91`, `1.0.1__1.0.2.md:L204`–`L205`.

### rooms-attachment-schema

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.1|1.0.2|Catalog-name first-add backfill, viewer access and attachment indexes.|`v0.22.1:gateway/hosted_room_attachments.py:354-414`|

- H / attachment feature open; introduced 0.22.1; last carried 1.0.2.
- 0.22.1 — `v0.22.1:gateway/hosted_room_attachments.py:354-414,1357-1363`. (1) Used family missing declarations: create hosted_room_attachment_blobs, hosted_room_attachments; add viewer_access default 0; only first addition of catalog_name folds **all** stored names in 512-row pages (ASCII lowercase else NFKD/casefold/drop combining marks). (2) Install idx_hosted_room_attachments_{expiry,room_state,event}. Preserve opaque blobs, grants, other metadata. Completion = resulting columns/indexes, not catalog_name nonnull for every future row. Fixture `Écho`→`echo` on first add; existing catalog_name not renormalized. Separate committed-reference reconciliation §6. `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:62-126`. Absorbs `0.22.2__0.22.1.stores.md:L86`, `0.22.3__0.22.4.md:L150`, `1.0.1__1.0.2.md:L206`.

### rooms-work-source-schema

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.1|1.0.0|Source producer layout, immutable evidence and shared pending budget.|`v0.22.1:gateway/hosted_room_work_storage.py:11-157`|
|1.0.1|1.0.2|Stop rebuilding pending; charge source plus invalid only.|`v1.0.1:persistence/sqlite/gateway/_hosted_work.py:34-164`|

- H / first work capture/consumption, only existing feature; introduced 0.22.1; last carried 1.0.2. SRC=`hosted_room_work_records_source`, INV=`hosted_room_work_records_invalid`; no target table initialization based on constant alone.
- 0.22.1 — `v0.22.1:gateway/hosted_room_work_storage.py:11-157`; SRC plus pending budget and transition v2; pending row conversion next subsection.
- 1.0.1 — SRC-only iterations and budget charges; `v1.0.1:persistence/sqlite/gateway/_hosted_work.py:34-164,203-210`. Needed = producer columns/PK absent, invalid/guard family missing, or budget-v4 body still charges pending, not merely name match. (1) Savepoint; create INV, snapshot rows and saved trigger SQL for old SRC without producer_gateway_id, rebuild PK(room_id,producer_gateway_id,producer_epoch). Missing parent → preserve opaque old bytes in INV. Otherwise validate actual v1 record, room/revision/digest; valid → producer home_install_id,1; mismatch with active authority → historical. Invalid parse/content → `'',0,'invalid'`; don't manufacture valid digests. Restore saved triggers after row copy. (2) Install immutable/delete/replace v2, replace budget insert/update v2/v3/v4 with v4 calculating SRC+INV bytes/rows only (4194304/512); create invalid guards; authority trigger update below. No new pending/target, old ones untouched. Fixture orphan preserved as INV, malformed extant room → invalid SRC, old charge includes PEND → replace even though names identical. Markers = actual producer layout and trigger SQL. Absorbs `0.22.2__0.22.1.stores.md:L86`, `0.22.5__0.22.6.stores.md:L65`, `1.0.0__1.0.1.stores.md:L50`, `1.0.1__1.0.2.md:L207`.

### rooms-work-pending-schema

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.1|1.0.0|Upgrade pending producer identity, outcomes and guards.|`v0.22.1:gateway/hosted_room_work_storage.py:30-156`|

- H / work initializer after source; introduced 0.22.1; last carried **1.0.0**. 1.0.1 stops creating/upgrading pending; neither deletes nor acknowledges those rows; never perform this step for 1.0.1/1.0.2.
- 0.22.1 — `v0.22.1:gateway/hosted_room_work_storage.py:30-156`; `v1.0.0:persistence/sqlite/gateway/_hosted_work.py:58-184`. Needed = activated work family missing pending structures or legacy pending lacking producer/guards. (1) Same validated producer rebuild as SRC, plus target_install_id in PK and retained delivery fields (also retained in INV for orphan). (2) Mismatched current producer: acked→historical, others→superseded_authority. Restore original triggers and install pending outcome v2, budget and immutability and shared authority transition v2. Completion = PK/producer and guards, not absence of undelivered work. Fixture two mismatched valid rows with acked vs unacked → historical vs superseded_authority; bad record preserved. No send. See `1.0.0__1.0.1.stores.md:L62`, `0.22.2__0.22.1.stores.md:L86`. Markers not valid as an upper bound: old PEND can survive v3.

### rooms-work-authority-v3

|First|Last|Behaviour|Source|
|---|---|---|---|
|1.0.1|1.0.2|Replace v2 trigger; only source transitions on authority change.|`v1.0.1:persistence/sqlite/gateway/_hosted_work.py:159-164`|

- H / used work initializer after source guards; introduced 1.0.1; last carried 1.0.2.
- 1.0.1 — `v1.0.1:persistence/sqlite/gateway/_hosted_work.py:159-164`. Needed = existing work layout, v2 present or v3 missing. (1) Drop trg_work_authority_transition_v2; install trg_work_authority_transition_v3 AFTER UPDATE OF authority_gateway_id,authority_epoch ON hosted_rooms, marking only mismatching current **SRC** rows historical, no PEND effect. (2) No current row rewritten as consequence of installing a trigger; no deletion of surviving PEND triggers. Verify actual v3 body and no v2. Fixture changing authority after upgrade on disposable copy → SRC historical/PEND unchanged; no work schema → no trigger. Absorbs `1.0.0__1.0.1.stores.md:L37`, `1.0.0__1.0.1.stores.md:L44`.

### rooms-adopt-legacy-authority

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|1.0.2|Fence and adopt only on a matching create request.|`v2026.8.31:gateway/hosted_rooms.py:1454-1548`|

- H / matching room create request on existing old id, not a blanket update. Introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_rooms.py:1454-1548`; newest `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:264-301,640`. (1) Require live existing legacy authority, nonlegacy requested gateway, matching name/member identity under tagged legacy member matcher. A conflict/tombstone does not permit adoption. (2) In same transaction fence old epoch and next_seq; update normalized members/authority/epoch and revision/next_seq, append `system:authority-adopted` event with target payload/timestamp, verify reloaded event. Needed = proven matching request + old shape. No request → owe, never guess which installed gateway claims. Fixture valid same room/members → one event, bumped epoch, subsequent replay no second adoption. No unique release marker. Absorbs `1.0.1__1.0.2.md:L258`.

### local-adopt-legacy-session

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.1|0.22.1|Trusted owner binds idle legacy session.|`v0.22.1:gateway/session_local_migration.py:64-99`|
|0.22.3|0.22.5|Restore saved route without borrowing unrelated credentials.|`git diff v0.22.1 v0.22.3 -- gateway/session_local_migration.py`|
|0.22.6|0.23.0|Admit eligible native-owner phone histories.|`git diff v0.22.5 v0.22.6 -- gateway/session_local_migration.py`|
|0.23.1|0.23.1|Reject pseudo URLs; heal model-only selection.|`git diff v0.23.0 v0.23.1 -- gateway/session_local_migration.py`|
|0.23.2|0.23.6|Bare custom follows profile.|`git diff v0.23.1 v0.23.2 -- gateway/session_local_migration.py`|
|1.0.0|1.0.0|Validate cwd, native owner and durable lease.|`v1.0.0:gateway/session_local_migration.py:67-128`|
|1.0.1|1.0.2|Accept authenticated Nous host owner for eligible GUI source.|`v1.0.1:session_rules/legacy_local.py:161-189`|

- S / native authorized resume only; introduced 0.22.1; last carried 1.0.2. Needed = unrouted eligible local row + authenticated, authorized machine/profile owner + derivable policy/model/endpoint + no conflict with lineage, continuation or existing binding. Neither NULL route nor `nous:` prefix suffices. No global adoption stamp.
- 0.22.1 — `v0.22.1:gateway/session_local_migration.py:64-99`; trusted owner binds idle legacy history.
- 0.22.3 — restore saved route and provider-specific endpoint/credentials, don't borrow unrelated profile credentials; Bot Chat follows profile unless composer pick holds, moved bare usage stamp may fall back. `git diff v0.22.1 v0.22.3 -- gateway/session_local_migration.py`.
- 0.22.6 — eligible phone histories can be adopted by native owner, including a prior read-only mount. Signed-in owner/served-login checks; `git diff v0.22.5 v0.22.6 -- gateway/session_local_migration.py`.
- 0.23.1 — discard pseudo addresses outside http(s), resolve model-only entry rather than pin wrong provider; preserve healed route identity on shared URL. `git diff v0.23.0 v0.23.1 -- gateway/session_local_migration.py`.
- 0.23.2 — bare custom without endpoint follows profile (not a known custom endpoint). `git diff v0.23.1 v0.23.2 -- gateway/session_local_migration.py`.
- 1.0.0 — stale cwd validation/rebase; native owner check for client histories, tolerate idle authority lease only subject to durable turn lease; `v1.0.0:gateway/session_local_migration.py:67-128,265-389`.
- 1.0.1 — GUI `nous:` nonblank suffix also eligible only for authenticated host owner + nous login provider; `v1.0.1:session_rules/legacy_local.py:161-189`. (1) Validate profile/native transport, session:read + session:create, validate legacy row/owner. Resolve saved launch fields, provider, api_mode, model via exact `gateway/session_local_migration.py:286-365`, preserving policy pins on same route, never recover credentials from unrelated endpoint. If model unresolved refuse. (2) Generate local source/key from sid and actor; started_at makes both entry timestamps. Receipt contains profile_id,principal_id,request_id=`legacy:<sid>`,session_id,route,entry,policy,legacy_session_id,lineage=[sid]. Within one write recheck mutation guards, bind original id, local origin/peer and two state_meta namespaces `gateway.local_legacy.v1:<sid>` and `gateway.local_policy.v1:<sid>`; preserve end stamp/history. See `v1.0.1:persistence/sqlite/authority/_local_migration.py:13-50`. (3) Matching completed receipt is not a new adoption. Resolve no live registry/PID offline; proved dead lease is stale, not proof of identity. Never forge actor/secret/host path; owe native resume. Fixture GUI `nous:alice` with proven host native actor and both capabilities vs unknown actor: only former binds, same id/timestamps. Compare policy with fixed config/credentials and timezone. Absorbs `0.23.1__0.23.2.files.md:L95`, `0.23.6__1.0.0.stores.md:L85`, `1.0.0__1.0.1.stores.md:L58`, `1.0.1__1.0.2.md:L257`.

### local-adopt-untracked-compression

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.3|0.23.0|Advance proven local binding to existing compression tip.|`v0.22.3:hermes_state_local_lineage.py:100-164`|
|0.23.1|0.23.2|Missing lineage starts at receipt.session_id.|`v0.23.1:hermes_state_local_lineage.py:138-170`|
|0.23.3|1.0.2|Fence typed binding record and reject malformed expectation.|`v0.23.3:persistence/sqlite/authority/_local.py:269-340`|

- S / boot or restore of local binding, after owner and receipt available, before rejecting stale lineage. Introduced 0.22.3; last carried 1.0.2. Different from adopting a previously unrouted session, and from creating a new compression child. `v0.23.6:gateway/session_local_startup.py:131`.
- 0.22.3 — `v0.22.3:hermes_state_local_lineage.py:55-68,100-164`. Require raw receipt equals expected checked copy; missing lineage starts at lookup session_id. Read exact `scope=''` route still naming receipt tip, not filesystem scope. Walk persisted compression children in batches until exhaustion; reject cycle, nonmatching route, chat_id (logical id), or user_id (principal). No synthetic continuation.
- 0.23.1 — `v0.23.1:hermes_state_local_lineage.py:138-170`: missing lineage now starts with receipt.session_id; validated copy of receipt instead of mutation in place.
- 0.23.3 — `v0.23.3:persistence/sqlite/authority/_local.py:269-340`: compare typed binding_record with expected checked binding, malformed/mismatch skip. In write transaction fence epoch, rerun read-only needed proof, append children in order, change entry.session_id to last child, validate complete lineage, update blank-scope route and `gateway.local_policy.v1:<logical-id>`, increment logical sessions.runtime_revision once. No update to `gateway.local_legacy.v1:*`. Completion = both references at proven tip and lineage includes all verified hops. Fixture R→C→D, all same route/chat/principal, routing still R → `[R,C,D]`, both targets D, revision +1 once; wrong owner, missing route or cycle → no write. Use existing durable authorized binding; if caller proof not reproducible, owe. No acquiring fake runtime epoch. `v1.0.2:persistence/sqlite/authority/_local.py:304-352`. Absorbs `0.23.0__0.23.1.stores.md:L114`, `0.23.5__0.23.6.stores.md:L113`.

## 4. Order within the area

One topological order (independent surfaces need not run synchronously):

1. Update summary: multiplex-consume-notice.
2. Writable conversation open: state-gateway-declarations (base), routing-heal-primary-key, deferred portion of state-gateway-declarations. Coordinate with state-schema/FTS/row backfills; never run two competing canonical DDL passes.
3. Surface start: gateway-seed-container-intent, gateway-persist-run-intent, multiplex-persist-default, pairing-merge-directories. SessionStore: routing-import-mirror, routing-normalize-entry (when publishing that snapshot), local-adopt-untracked-compression (binding restore must see or establish the correct tip), routing-restore-origin, routing-restore-captured-owner, routing-heal-ended-peer, routing-strip-retired-mirror; then routing-adopt-slack-peer on proven access. Before 1.0.1 a retired mirror could save before stale evaluation rather than after it (`1.0.0__1.0.1.stores.md:L56`).
4. Feature opens: telegram-topics-v3 (through 0.21.0 telegram-topics-v2 instead); delivery-add-adapter-profile. Rooms: rooms-reconcile-authority, rooms-import-pre-isolation, rooms-handoff-standalone (ensure base on destination too), rooms-driver-schema, rooms-replica-schema, rooms-policy-schema, rooms-policy-replay, rooms-attachment-schema, rooms-work-source-schema, rooms-work-authority-v3. Through 1.0.0 rooms-work-pending-schema instead of v3 on work initializer. Do not interpret that sequence as authorizing first-use writes. Repeat handoff after ready.
5. Conditional matching requests: rooms-adopt-legacy-authority, local-adopt-legacy-session. No manufactured request to force settlement.

## 5. Membership table

`0.20.0` denotes a variant already at the floor; empty means not carried, not “run the previous version”.

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|multiplex-consume-notice||||||||||||0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|state-gateway-declarations|0.20.0|0.20.2|0.20.2|0.20.2|0.20.2|0.20.2|0.21.0|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.22.1|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.6|1.0.0|1.0.0|1.0.0|
|routing-heal-primary-key|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|gateway-seed-container-intent|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|gateway-persist-run-intent|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|multiplex-persist-default||||||||||||0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|
|pairing-merge-directories|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|0.21.6|
|routing-import-mirror|0.20.1|0.20.1|0.20.1|0.20.4|0.20.4|0.20.6|0.20.6|0.20.6|0.20.6|0.21.3|0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.22.1|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.5|0.23.6|0.23.6|1.0.1|1.0.1|
|routing-normalize-entry|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.20.1|0.21.4|0.21.4|0.21.6|0.21.6|0.21.6|0.21.6|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|
|routing-restore-origin|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|routing-restore-captured-owner|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|routing-heal-ended-peer|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.22.1|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|
|routing-strip-retired-mirror||||||||||||||||||0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|
|routing-adopt-slack-peer|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|
|telegram-topics-v2|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0||||||||||||||||||||||||||
|telegram-topics-v3||||||||0.21.1|0.21.1|0.21.1|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|delivery-add-adapter-profile||||||0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|
|rooms-reconcile-authority|||||||0.21.0|0.21.0|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.21.2|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.7|0.22.7|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|
|rooms-import-pre-isolation|||||||||||0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|
|rooms-handoff-standalone|||||||||||||||||||||0.22.6|0.22.6|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|
|rooms-driver-schema|||||||0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|
|rooms-replica-schema|||||||0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|
|rooms-policy-schema|||||||0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.22.1|0.22.1|0.22.1|0.22.1|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|0.22.6|
|rooms-policy-replay|||||||0.21.0|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.21.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.6|0.22.7|0.23.0|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|
|rooms-attachment-schema|||||||||||||||||0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|
|rooms-work-source-schema|||||||||||||||||0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|1.0.1|1.0.1|
|rooms-work-pending-schema|||||||||||||||||0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|0.22.1|||
|rooms-work-authority-v3|||||||||||||||||||||||||||||||1.0.1|1.0.1|
|rooms-adopt-legacy-authority|||||||0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|0.21.0|
|local-adopt-legacy-session|||||||||||||||||0.22.1|0.22.3|0.22.3|0.22.3|0.22.6|0.22.6|0.22.6|0.23.1|0.23.2|0.23.2|0.23.2|0.23.2|0.23.2|1.0.0|1.0.1|1.0.1|
|local-adopt-untracked-compression||||||||||||||||||0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.22.3|0.23.1|0.23.1|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|0.23.3|

## 6. Left to Hermes

|Action / class|End-release compatibility, dependencies, verdict|
|---|---|
|JSONL transcript append/read, exports and recovery; derived/recovery|Old JSONL isn't the routing map. `git grep -n 'jsonl' v1.0.2 -- gateway/session*.py`; no section 3 step consumes it. Preserve all bytes. **leave**.|
|Gateway PID, heartbeats, hygiene, lease acquisition/expiry, admissions and mailbox redelivery; runtime|`v1.0.2:persistence/sqlite/_schema_ddl.py:316-369,383-446`; runtime holders aren't a version. No old rows required to be removed before declarations. **leave**.|
|Delivery recovery/prune; in-flight/retention|`v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:56-85,99-112`; accepts NULL adapter_profile; no offline claim/send or invented outcome. **leave**.|
|Inbox mark-read/continue; operator action|`v1.0.2:gateway/session_inbox.py:1-17,60-75`; older finished run remains readable, first continuation legitimately changes policy. Not needed for partial index. **leave**.|
|Room attachment event commitment/expiry, replica replication, driver leases, owed grant revoke; in-flight|`v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:303-335`, `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:111-126`; accepts old refs after schema prep. No fabricated bodies, dispatch, expiry, grants or admissions. **leave**.|
|Router claims; lazy runtime|`v0.23.0:tui_gateway/hosted_room_router_call.py:85-125`; `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:67-72,471-508`. First actual router use creates `hosted_room_router_claims(room_id,discussion_event_id,owner,expires_at,PRIMARY KEY(room_id,discussion_event_id))`. No earlier persisted layout conversion; no rows inserted/renewed/released offline. Handoff and legacy copy explicitly exclude this table. **leave**.|
|`agent:main:` vs named main; compatibility/opt-in|0.21.3 `agent:main~:` separates named `main` from default; old namespace ambiguous, not a wholesale rekey. At 0.23.6 local receipt twin can be accepted in memory for matching suffix/entry/profile. Explicit sessions repair-profiles rekeys durable rows; no blanket boot conversion. `0.21.2__0.21.3.md:L81`; `0.23.5__0.23.6.stores.md:L161`–`L162`; `v1.0.2:persistence/sqlite/admin/profile_repair.py:69`. **notice** `routing-namespace`: “Legacy main route cannot be assigned to a named profile without owner evidence.”|
|Unavailable platform/opaque scope and native actor, unsigned owner or deployment mode; externally determined|Most recent tagged paths in corresponding routines still support conditional read/resume. Do not substitute current user, guessed workspace, runtime owner, container mode or random install id. None of those is needed for base DDL. **notice** `gateway-context`: “Complete the affected route, room, local adoption or startup intent on an authorized launch.”|
|Dropped pending-work migration; would strand old producer-less evidence|1.0.1+ neither repairs nor removes pending. **pull in** `rooms-work-pending-schema` only through final carrier 1.0.0; preserves bytes for later releases. `v1.0.0:persistence/sqlite/gateway/_hosted_work.py:58-184`; `v1.0.2:persistence/sqlite/gateway/_hosted_work.py:59-164`.|

## 7. Capabilities and engine gaps

SQLite: transactions/savepoints, PRAGMA table_info/foreign_key_list, FK enforcement enabled **before** transactions for hosted/topic rebuilds, UPSERT, partial and expression indexes, JSON functions (including guarded extraction), SQLite BLOB byte lengths. No FTS5, trigram or writable_schema required by this area itself. `engine/api.py:105-113` hands out staged connections initially FK off. Use read-only peer connections; never ATTACH an original for writing or import arbitrary triggers as trusted code. Rebuilds must preserve genuine feature trigger DDL; fail safely on unsupported/custom destructive conflicts.

`HomeView` lacks a logical original canonical/real path for `_routing_scope`, file identity comparison and source filesystem permission setter for newly created 0600 pairing/mirror files (`engine/api.py:28-113`). A staged path is NOT the old route scope. One Step.datum cannot gate both paths of a handoff, nor both source J and destination S, nor each member of a family. Bind placement-specific units and explicitly compare both evidence levels; do not skip a dormant room projection by an unrelated higher S marker. No actor, container argv, runtime credentials, install-time config overlays or host-owner subject in StepContext. Owe rather than probe current host; retryable failures require notices distinguishable from boolean needed to avoid endless loops. Failure after stage-local demotion must be distinguished from success/atomic tool rollback.

## 8. Unknowns

- UNKNOWN: exhaustive semantic boundaries of `SessionEntry` serialization/normalization, old peer recovery, and deployment-dependent multiplex blockers; tag-specific codecs and guards must not be replaced with a single end-release serializer. No proof an unscoped unknown route belongs to a particular installed profile or platform.
- UNKNOWN: complete per-release effect of policy event-handler changes on every retained bounded history, especially 0.21.1 deferred retry, 0.23.3 persistence cutover, and later roster-aware reads. Stamps 1/4/5 and reset/drain boundaries are verified; handler parity must be tested separately.
- UNKNOWN: how the engine supplies original canonical paths, protected write mode, host-owner/installation identity, safe dynamic DDL, authoritative deployment inputs and independent sub-datum level gates. No synthetic owner or launch decision is safe.
- UNKNOWN: unversioned floor-vs-older discriminator where floor itself accepts the same byte shape, exact error recovery for damaged customized schemas, and a deterministic winner for tied timestamps in a nonstock duplicate-PK rebuild. No Hermes runtime or network used for verification.
