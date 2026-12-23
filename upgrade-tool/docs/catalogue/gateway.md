# Catalogue: gateway

## 1. Data in this area

|Datum|Scope, enumeration and lifetime|
|---|---|
|`state.db`|Each home, existing live main file or required writable startup destination (FRESH.md §§2–3); writable SessionDB open creates base routing, later hygiene, heartbeat, admission and lease objects listed below **unconditionally**. Never use `PRAGMA user_version`. Routing index belongs to the gateway launch home; the session named by an entry belongs to the key's routed profile. A receipt's blank scope and a filesystem sessions-directory scope are not interchangeable. `v1.0.2:gateway/session_persistence.py:198-239,649-655`; `v1.0.2:persistence/sqlite/_schema.py:1084-1116`.|
|`sessions/sessions.json`, `sessions/*.jsonl`|Each home, before floor through end. One exact mirror basename per sessions directory; individual transcript by session id, not a second routing index. Preserve other artifacts and exports. `v2026.8.3:gateway/session.py:854-968,1300-1393,3356`; route import does not delete the file.|
|`shared-state.db`, hosted objects in `state.db`|First 0.21.0 root `state.db`; 0.21.2 default standalone location becomes root `shared-state.db` (including when launched in named profile); 0.22.1 canonical gateway also places rooms in its own `state.db`. Both placements remain readable at 1.0.2. Enumerate root shared ONCE, each eligible home state independently, including startup opens. No archive or per-profile `shared-state.db` fan-in. `v2026.8.31:gateway/hosted_rooms.py:440-535`; `v2026.9.11:gateway/hosted_rooms.py:402-426`; `v0.22.1:gateway/session_hosted_service.py:94-99`; `v1.0.2:persistence/sqlite/gateway/_hosted_store.py:116-158`. No SessionDB open implicitly opens the rooms repository. Authority schema is mandatory **on room-store open**; driver, replica, policy, work, attachments, router claims and handoff tables are **not** mandatory on that open. Evaluate each child gate separately, including eager checkpoint construction through 0.23.2. Store's unready ordinary reader can invoke writer; a genuinely read-only handle refuses instead. `v1.0.2:persistence/sqlite/gateway/_hosted_store.py:60-105`.|
|Telegram and delivery tables|Both inside each-home `state.db` from before floor to end. Only on topic/ledger use; gateway boot can itself use the ledger. An enabled startup sweep creates obligations even with no rows. Topic tables still require topic use. `v2026.8.3:hermes_state.py:8468-8567`; `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:99-107`.|
|`gateway_state.json`, `gateway.json`, pid/status files|Each home from before floor. `gateway_state.json` is mixed durable intent/runtime state; root-only seed vs selected-slot conversion below. `gateway.json` is a config fallback, not renamed. `v2026.8.3:gateway/config.py:1256-1270`; `v2026.8.3:gateway/status.py:38,68`; `v1.0.2:hermes_cli/container_boot.py:119-155`.|
|`config.yaml`, `.multiplex_opt_out_rewritten`|Root config predates floor; notice from 0.21.5 onward; not each served home. Standalone-profile flags remain elsewhere. `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:170-218`.|
|`pairing/*.json`, `platforms/pairing/*.json`|Owned by credentials: see `pairing-merge-directories`; not a second gateway step. Each-home, direct regular JSON children of the alternate directory (native `Path.glob('*.json')`: case-insensitive on Windows only, nothing from an unlistable directory), from before the floor. `v2026.8.3:gateway/pairing.py:340-376`. Damaged-input reports (credentials.md, Damaged input (A13)): `pairing-unreadable-active:<active file>` (that file kept, siblings published), `pairing-unlisted-alternate:<alternate directory>`, `pairing-open` (constructor stop).|
|Room attachment body files|First 0.22.1, feature-owned, `hosted-room-attachments/` is a sibling of the actual room DB (`v1.0.2:gateway/hosted_room_attachments.py:52`); reference by blob id in its actual placement; never scan names to reconstruct grants/expiry. No body format conversion established. `v0.22.1:gateway/hosted_room_attachments.py:302-354`; `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:128-170`.|

Gateway-owned fragment of `state-declared-schema`: routing and peer lookup at floor, hygiene and turn leases at 0.20.2, heartbeats at 0.21.0. All core S and state_meta declarations and later deferred indexes execute once through state-schema. No ledger, room or Telegram feature-opener implied.

|Datum (H = each-home; R = root)|First release (F = 0.20.0)|Owner / evidence|
|---|---|---|
|H channel_aliases.json, gateway_voice_mode.json, platform thread records|F|`v1.0.2:gateway/channel_directory.py:45`; `v1.0.2:hermes_cli/sessions_repair_profiles.py:14,40`; `v2026.8.3:gateway/platforms/helpers.py:247`|
|H pending_messages/, gateway/dead_targets.json, gateway/restart_loop.json, state/gateway.lifecycle.json|0.20.0|`v1.0.2:gateway/shutdown_flush.py:48,415,533`; `v1.0.2:gateway/dead_targets.py:51–79`; `v1.0.2:gateway/restart_loop_guard.py:41–61`; `v1.0.2:gateway/lifecycle_ledger.py:42` `v2026.8.3:gateway/{shutdown_flush.py:43,dead_targets.py:62,restart_loop_guard.py:48,lifecycle_ledger.py:51–74}`.|
|H `telegram_flood_cooldown_<bot-id>.json`|0.23.2|Nothing beyond runtime inventory; persisted backoff, not a token or binding. `v0.23.2:plugins/platforms/telegram/telegram_flood_cooldown.py:39–54`; `v1.0.2` same `:72–102,116–127`.|
|H `gateway/lifecycle_notice_loop.json`|0.23.2|Already under gateway/ but not individually enumerated; distinct notice dedup from restart_loop.json. No conversion. `v0.23.2:gateway/restart_loop_guard.py:47`; `v1.0.2` same `:129–145,183–190`.|

`channel_directory.json` (each-home, 0.20.0–1.0.2) belongs to `channel-index`. Gateway discovery reaches publication with resolved adapter lists, sessions and labels. See `v2026.8.3:gateway/channel_directory.py:142–209`.

`delivery_obligations` in `state.db` (each-home, 0.20.0–1.0.2) belongs to `delivery-ledger`. The enabled gateway sweep or a real ledger open reaches obligations DDL. See `v2026.8.3:gateway/delivery_ledger.py:97,259,339`.

## 2. Floor

`v2026.8.3:hermes_state_common.py:155,300-339` and `hermes_state_schema.py:649-667`: numeric `schema_version.version=25` supported; `<25` affirmative below-floor evidence. Missing stamp can be a feature-only creator. `gateway_routing(scope TEXT NOT NULL DEFAULT '',session_key TEXT NOT NULL,entry_json TEXT NOT NULL,updated_at REAL NOT NULL,PRIMARY KEY(scope,session_key))`; floor can still encounter single-key PK in a supported store (`v2026.8.3:hermes_state_schema.py:379-427`). No hygiene/heartbeat/turn-lease/room objects required. Optional topic mode keyed by chat_id; bindings by (chat_id,thread_id), unique session, user/chat lookup, cascade FK and text stamp `2` after activation; old noncascade can still be dormant (`v2026.8.3:hermes_state.py:8468-8567`). Optional obligations PK obligation_id, columns through last_error, no adapter_profile (`v2026.8.3:gateway/delivery_ledger.py:75-112`). No `shared-state.db` or local authority receipts at floor. No negative marker from their absence.

`sessions/sessions.json`: object keyed by route, `_README` documentation, entry with session_key/session_id/created_at/updated_at, optional origin and metadata; even with existing scoped DB rows a downgraded process can append new mirror-only entries. `sessions/*.jsonl` contains messages; not per-session routing records. `v2026.8.3:gateway/session.py:854-968,1330-1393,3356`. Neither `agent:main:` nor an unscoped Slack route proves a pre-floor file. Unversioned state/intent mapping and legacy config fallback, duplicate pairing dirs and flat vs nested multiplex flags likewise lack a trustworthy strictly-older discriminator. Do not refuse any of these in isolation. Floor cross-checks: `0.20.0__0.20.1.stores.md:L201`, `0.20.0__0.20.1.files.md:L165`–`L167`.

## 3. Routines

Conventions for all rows: **S** = `state.db` / each-home; **H** = each actually used hosted placement (§1), instantiated as separate Steps with separate level gates; **J** = `sessions/sessions.json` / each-home. Variant dates below are inclusive, in DATA order; the end is immediately before the next row, or the stated last-carried. `floor` in the membership matrix means variant already present before 0.20.0. For a missing family require the corresponding startup or first-use opener in FRESH.md §§2–3. Unrelated later evidence cannot enable a feature. All SQL reads use the overlay; copy the referenced SQL, not the process singleton, plugins, logger, service or connection factories. Unless overridden: stopped-means-stale = none, never-guess = no external inputs, non-determinism = none; verification is persisted completion predicate plus unchanged other rows. A completion fact is **not** a release marker unless explicitly dated. Shared verification method: compare `git show TAG:PATH` at each tag in `upgrade-tool/src/hermes_upgrade/__init__.py:8-33`, `git ls-tree -r --name-only TAG` for moves, `git log --no-merges A..B -- PATH` and `git diff A B -- PATH`. Variants below cite the initial tagged implementation or changed statements; final pointers are additional, not evidence that a recent refactor introduced an old migration.

### multiplex-consume-notice

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.5|1.0.2|Consume preexisting notice on update summary.|`v2026.9.24:hermes_cli/gateway_multiplex_mode.py:207-218`|

- Datum/trigger: `.multiplex_opt_out_rewritten` / root; update summary. Introduced 0.21.5; last carried 1.0.2. The 0.21.4 implicit resolver logs the retired opt-out and records guard status but neither writes nor consumes this marker (`v2026.9.21:hermes_cli/gateway_multiplex_mode.py:132–184`); do not backdate the summary operation.
- 0.21.5 — `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:208–218`. Needed = marker exists before summary, whatever its bytes. (1) Unlink. (2) Verify absent **at that phase**, not after later gateway start. Failed unlink does not acknowledge. Fixture: arbitrary bytes → absent. Native outcomes, chosen by the platform the release runs on: `exists()` is false for a dangling link and a link loop (kept, no error); a directory is kept; Windows `DeleteFileW` needs no read-only attribute and DELETE on the entry or FILE_DELETE_CHILD on its directory, for files and links alike, whatever the file's data-write access; POSIX unlink needs the parent directory's write and search permission and, in a sticky directory, ownership of the entry or the directory, or a `CAP_FOWNER` that applies to the entry. The marker is consumed only when its removal is proved possible (engine fact `HomeView.unlinkable`): a regular file or a symbolic link that meets these conditions and is not a mount point; in a sticky directory only when the effective user owns the entry or the directory (exception iii). In every other case, unknown facts included, it is kept without a notice and the pair completes; that is harmless, because the release's own next summary run consumes it. **Deliberate exceptions (coordinator ruling):** (i) a Windows junction or other directory reparse point is kept with its target intact, although the release's unlink would remove the junction and print the notice; a symbolic link to a directory is still unlinked; (ii) a marker that is, or may be, a mount point is kept: native unlink fails with `EBUSY`, so the release prints nothing either. On Linux any mount point with the marker's name in `/proc/self/mountinfo` counts, because the kernel also refuses through another mount of the same directory; an unreadable table counts as a mount; (iii) in a sticky directory only ownership proves the removal: the effective user owns the entry or the directory. An owner ID that is unmapped or equals the overflow ID (`/proc/sys/kernel/overflowuid`; an unreadable one on Linux likewise) never counts as owned. A process that could remove the entry only through a capability, root included, keeps the marker without a notice and the pair commits, although the release would unlink it and print the notice: an effective `CAP_FOWNER` does not apply to an inode whose owner the user namespace does not map; (iv) on Linux a marker whose owner or group is the overflow ID (`overflowuid`, `overflowgid`; an unreadable one likewise) is kept in any directory: the kernel refuses to remove an entry whose IDs the mount does not map (`EOVERFLOW`), and one that really belongs to that ID looks the same. Notice (G29) `gateway-multiplex-rewritten` (PASSES.md §4, trigger `save-result`): the release returns the static `retired_opt_out_notice_lines()` only after its unlink succeeded and the summary prints them (`v1.0.2:hermes_cli/gateway_multiplex_mode.py:225-243`; `v1.0.2:hermes_cli/update_cmd_maint.py:1311-1316`; identical lines at every target). Owe it once, with the staged removal, so that it is reported only when that removal commits; a kept marker, a skipped rerun or a rolled-back pair gives none. Marker presence dates the producer only. Absorbs `0.21.4__0.21.5.md:L49`, `0.22.0__0.22.2.md:L65`. Order before default resolution unless update already restarted gateway.

### routing-heal-primary-key

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.21.3|Noncomposite PK rebuilt in timestamp order.|`v2026.8.3:hermes_state_schema.py:379-451`|
|0.21.4|1.0.2|Atomic rebuild helper; same winning rows.|`v2026.9.21:hermes_state_schema.py:793-856`|

- S / writable open, after column reconcile; before route readers/writers. Introduced before 0.20.0; last carried 1.0.2. Needed = table exists and live ordered PK differs from `(scope,session_key)`; same PK false even when empty. Markers = correct ordered PK, no separate stamp.
- floor — `v2026.8.3:hermes_state_schema.py:379-427`; (1) rename old table `_legacy_pk`; (2) create canonical, INSERT OR REPLACE SELECT COALESCE(scope,''),session_key,entry_json,updated_at ORDER BY updated_at ASC; (3) drop old. Fixture NULL scope → '', preserve JSON bytes and actual update timestamp; latest duplicate wins, tie winner unspecified.
- 0.21.4 — same payload in atomic rebuild/savepoint, failure cannot leave half-rebuilt target. `v2026.9.21:hermes_state_schema.py` (`git grep -nE 'def _rebuild_table|def _heal_gateway_routing_pk' v2026.9.21`); newest `v1.0.2:persistence/sqlite/_schema.py:923-952`. Absorbs `0.20.0__0.20.1.stores.md:L198`, `0.21.3__0.21.4.stores.md:L75`.

- Absorbs: `0.22.0__0.22.2.md:L72`; `0.22.3__0.22.4.md:L84`; `0.22.4__0.22.5.md:L78`; `0.22.5__0.22.6.stores.md:L26`.

### gateway-seed-container-intent

Left for Hermes (G01): Keep root gateway_state absent until real legacy invocation, since any existing file blocks the seed and later intent only edits eligible mappings.

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|1.0.2|Recognized supervised legacy argv and missing file only.|`v2026.8.3:hermes_cli/container_boot.py:214-249`|

- `gateway_state.json` / root, start of legacy supervised container only. Introduced before 0.20.0; last carried 1.0.2.
- floor — `v2026.8.3:hermes_cli/container_boot.py:214-249,345-368`. (1) Existing file, including malformed, wins. Require positive legacy `gateway run` invocation per tagged parser and supervision not explicitly disabled. (2) Missing + proven request → JSON `{gateway_state:'running',desired_state:'running',timestamp:<integer epoch>,migrated_from:'legacy-container-cmd'}` plus LF; no slot registration. Completion = file, not just timestamp. Compare timestamps by type/time interval. The invocation/override cannot be inferred from path; owe, no write. Fixture: matching argv/absent → four fields; existing stopped → unchanged. `v1.0.2:hermes_cli/container_boot.py:175–195,263–270`. Absorbs `0.20.0__0.20.1.files.md:L89`, `1.0.1__1.0.2.md:L244`.

**Supervised selection chronology (reads, not extra writes):**

|Target span|Tagged selection|
|---|---|
|Floor–0.21.0|Supervisor tests the parent's `GATEWAY_MULTIPLEX_PROFILES` directly. Root runs on its own intent or eligible legacy seed; named persisted-runnable slots start only when mux is off (`v2026.8.3:hermes_cli/container_boot.py:138–158,193–197`).|
|0.21.1–0.21.3|Uses typed `load_gateway_config().multiplex_profiles`; on load exception falls back to the parent's override. Still no inheritance of named intent by root (`v2026.9.7:hermes_cli/container_boot.py:81–115`).|
|0.21.4–0.21.5|Supervisor drops that config gate and folds runnable named intents into root; named slots are registered down. 0.21.5 extracts the fold helper without changing this decision (`v2026.9.21:hermes_cli/container_boot.py:101–139`; `v2026.9.24` same path `:101–138`).|
|0.21.6–0.23.1|Explicit `gateway.standalone` profiles are excluded from the fold and can autostart their own slots; other named intents fold into root (`v0.21.6:hermes_cli/container_boot.py:111–144`, `hermes_cli/gateway_multiplex_s6.py:33–44`). The launcher/roster standalone shim already exists at 0.21.5; it is not the supervised autostart exception (`v2026.9.24:hermes_cli/gateway_multiplex_mode.py:108–122,228–242`).|
|0.23.2–1.0.2|Recognized foreground no-supervise CMD owns its service scope. Default/nonstandalone foreground suppresses root launch; standalone foreground suppresses just its own slot. Other eligible slots can start. CLI profile flag wins, else use sticky active profile (`v0.23.2:hermes_cli/container_boot.py:130–153,267–291`).|

The reader already prefers non-null `desired_state` over legacy `gateway_state` at the floor; on fallback the transient states normalize as tagged (`v2026.8.3:hermes_cli/container_boot.py:395–410`; `v2026.9.7` same path `:207–223`). It is not a new 0.23.6 read. Apply the interim boot-evidence rule before offline writes; an early parent environment or foreground argv not present in the input is not proof. Once mux is chosen, later gateway runtime builds its own authority roster rather than opening a separate process ledger for every member (`v0.22.1:gateway/run_runtime.py:24–33`).

### gateway-persist-run-intent

Left for Hermes (G02): Keep missing or null desired_state and old running, degraded or draining status without slot evidence. Actual planning folds multiplexed children, skips foreground slots and honors explicit stops.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.23.6|1.0.2|Write selected slot's missing durable run intent.|`v0.23.6:hermes_cli/container_boot.py:314-348`|

- `gateway_state.json` / each-home, selected s6 autostart slot, after root seed. Introduced 0.23.6; last carried 1.0.2. This is the new persistence of a legacy intent on an actually selected existing slot just before start, not the first `desired_state` read or the legacy absent-root seed.
- 0.23.6 — `v0.23.6:hermes_cli/container_boot.py:105-157,314-348`. (1) Fold multiplexed named intents into root; exclude foreground-owned slots and nonstandalone children. (2) On proven chosen slot, existing mapping, null/missing desired_state and old running/degraded/draining → preserve every other field and atomic compact write `desired_state:'running'`. Absent, invalid, nonnull, stopped: no write. Needed = exactly (1)+(2); marker = non-null intent, not release-specific. Never guess container argv/services; owe. Fixture degraded+null+timestamp=17 → running desired, unchanged old state and timestamp. Absorbs `0.23.5__0.23.6.files.md:L48`, `1.0.1__1.0.2.md:L245`.

### multiplex-persist-default

Left for Hermes (G03): Keep alias and nested flag until real resolution clears blockers. Only then persist the applicable default and retired-false notice. Update consumes existing notices, not ordinary startup.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.5|0.23.3|Persist resolved implicit topology and retired opt-out notice.|`v2026.9.24:hermes_cli/gateway_multiplex_mode.py:170-198`|
|0.23.4|1.0.2|Count run-elsewhere profiles for eligibility.|`v0.23.4:hermes_cli/gateway_multiplex_mode.py:165-186`|

- `config.yaml` / root; start of gateway after summary, may also write root notice. Introduced 0.21.5; last carried 1.0.2. The in-memory implicit/retired-false decision already applies at 0.21.4 (`v2026.9.21:gateway/run.py:1846–1859`, `hermes_cli/gateway_multiplex_mode.py:132–184`); that release logs and writes guard status, not this YAML/marker pair.
- 0.21.5 — `v2026.9.24:hermes_cli/gateway_multiplex_mode.py:107-198,228-289`. (1) Named standalone guard and explicit truthy setting short circuit. Evaluate eligible fleet, blockers for supervision, secondary owner/installed service, conflicting credentials/ports, host capability. Error is blocker. A dead pid is not a live gateway, but stopped does not imply no installed service. (2) Only resolved `default`/`retired-opt-out`, when raw top-level alias or else nested value isn't literal true: remove alias and set nested gateway.multiplex_profiles=true, preserve siblings. (3) Only retired false branch writes `RETIRED_OPT_OUT_REASON+'\n'` after config. No second summary. Fixture retired false plus all guards proven clear → nested true+notice; existing true/no proof → no edit. No global proof from flag alone. Owe missing host/env inputs. `v1.0.2:hermes_cli/gateway_multiplex_mode.py:147-243,253-283,315-328`. Absorbs `0.21.4__0.21.5.md:L41`, `0.22.0__0.22.2.md:L65`.

- 0.23.4 — when counting profiles to determine the single-profile blocker, include profiles running elsewhere as well as parked ones; reversible without restarting the host. This does not authorize assuming a remote profile's secrets or service state. `v0.23.4:hermes_cli/gateway_multiplex_mode.py:165-186`.

### routing-import-mirror

**Inputs (G04).** Installation data: directories, routing DB and JSON. Release constants: cold paths. Machine facts: actual paths. Unavailable: process-only scope. `v1.0.2:gateway/session_persistence.py:392` · `v1.0.2:gateway/session_persistence.py:649` · `v1.0.2:gateway/session_persistence.py:752` · `v1.0.2:gateway/session_persistence.py:1038`. `v2026.8.3:gateway/session.py:1284-1393` · `v1.0.2:gateway/session_persistence.py:429` · `v1.0.2:gateway/session_persistence.py:649-655` · `v1.0.2:gateway/session_persistence.py:821-864`.

1. Use the physical sessions directory and the tagged resolve/string fallback. Gateway startup establishes the lock-held path (PASSES.md §6); do not compare the public first-touch path. Compare only genuinely competing scope selections. Publish common determinate results, retaining conflicting rows, retirements and dependent healing. Test overlapping DB and mirror keys, unrelated scope and a retired-only row.

Preserve undecidable rows and their dependent proof. Report `gateway-routing-scope` only under PASSES.md §4.

Scope (G04): Use the lock-held startup loader. Freeze only unresolved scope, mirror, retirements and dependent ownership; report `gateway-routing-scope` under PASSES.md §4.

Left for Hermes (G06): Keep the old `agent:main:` key and receipt. Named main uses `main~` and only a matching local twin can bridge in memory. Do not repair captured owners across ambiguous namespaces. Explicit profile repair owns durable rekeying.

Left for Hermes (G05): Preserve raw DB and mirror entries including held rows. Before 0.23.5 hold the entire affected scope unless every unrecognised entry survives full replacement in a nonretired authoritative source. Parse failure is not retirement. Skip unknown origins in peer healing so later promotion and exact-key origin recovery remain possible.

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
|1.0.1|1.0.2|Gateway startup strips retired routes before stale evaluation under lock; the public first-touch alternative is not used. See `v1.0.1:gateway/session_persistence.py:752–794`.|`v1.0.1:gateway/session_persistence.py:393-495`|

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
- 0.23.6 — replace by delta: snapshot pairs, batches of 5,000 via json_each, delete absent/retired keys only in this scope, upsert with WHERE entry_json IS NOT excluded.entry_json. Preserve timestamp on byte-identical values; older full-scope saves replaced rows and require the G05 survival check before publication. `v0.23.6:persistence/sqlite/gateway/routing.py:133-157`; `v0.23.6:persistence/sqlite/gateway/_routes.py:76-141`.
- 1.0.1 — gateway startup uses the lock-held loader, not the public cold snapshot. See `v1.0.1:gateway/session_persistence.py:752–794` and `v1.0.2:gateway/session_persistence.py:752–794`. `v1.0.1:gateway/session_persistence.py:393-495,753-866,1038-1098`. (1) Load scoped DB JSON; parse by tagged codec; preserve valid held rows. (2) Iterate J object in order, ignore `_` keys, DB/held duplicates, non-dicts, malformed entries; test per-key retirement using session_id, count skipped. No unconditional unlink/rename/write. (3) Set load flags, heal origins, then snapshot fallback only on DB failure. On a successful DB load with retired mirror skips, save and directly strip if mirror writes are disabled. Only then evaluate ended targets and save eligible changes; replace only this scope incl. write-time fence; no overwriting other scopes if read failed. Enforce G05 even before held rows existed. Do not substitute a dummy `Platform`. Enabled mirror may serialize full snapshot; failed DB write can fall back to J; never confuse failure with successful import. Times on DB writes use writer clock; compare JSON content independent of those stamps. Fixture: DB `a:S`, J `_README`, `a:T`, bad scalar, valid `b:U` → only add `b`, retain other scope; fenced b omitted. Never guess real path after installation move; report unprovable scope.
- Absorbs `0.20.0__0.20.1.files.md:L58`, `0.21.3__0.21.4.stores.md:L81`, `0.22.0__0.22.2.md:L84`, `0.22.2__0.22.1.stores.md:L56`, `0.22.1__0.22.3.stores.md:L93`, `0.22.3__0.22.4.md:L121`, `0.22.4__0.22.5.md:L97`, `0.23.2__0.23.3.files.md:L45`, `1.0.0__1.0.1.stores.md:L56`, `1.0.1__1.0.2.md:L248`.

- Absorbs: `0.22.2__0.22.1.files.md:L103`; `0.22.5__0.22.6.files.md:L77`.

### routing-normalize-entry

Left for Hermes (G05): Preserve raw DB and mirror entries including held rows. Before 0.23.5 hold the entire affected scope unless every unrecognised entry survives full replacement in a nonretired authoritative source. Parse failure is not retirement. Skip unknown origins in peer healing so later promotion and exact-key origin recovery remain possible.

|First|Last|Codec delta|Source|
|---|---|---|---|
|floor|0.20.0|Normalize legacy flush flag, dates, counters and model.|`v2026.8.3:gateway/session.py:854-974`|
|0.20.1|0.21.3|Paired active-turn fields.|`v2026.8.13:gateway/session.py:901-908`|
|0.21.4|0.21.5|Transport profile.|`v2026.9.21:gateway/session.py:555-598`|
|0.21.6|0.22.2|Plain yolo and optional prompt pin.|`v0.21.6:gateway/session.py:545-621`|
|0.22.1|1.0.2|Nullable yolo_toggle distinct from old boolean.|`v0.22.1:gateway/session.py:484-630`|

- S and enabled J / ordinary save of a loaded routing snapshot; introduced before 0.20.0; last carried 1.0.2. An enabled full save creates a missing mirror as specified in FRESH.md §3, Gateway. Mere DB presence does not justify a mirror or transcript rewrite. Needed = eligible save with a recognized legacy entry whose target decoder/encoder changes a representation below (not just JSON whitespace). Preserve held plugin rows raw; reject unsafe paths rather than correcting IDs. Completion = target representation round-trips. Fixture `memory_flushed:true` without expiry_finalized → expiry_finalized=true, no obsolete key. A nullable explicit false toggle must survive.
- floor — `v2026.8.3:gateway/session.py:854-974`: require session_key/session_id and both ISO dates, strict filename guard for id, relaxed logical key guard permits interior `/`; optional invalid resume timestamp → None, metadata dict, chat_type default dm, missing numeric counters zero, cost_status unknown, legacy memory_flushed fallback for expiry_finalized, sanitize model_override. Preserve target-declared fields; never rewrite user JSON arbitrarily.
- 0.20.1 — `v2026.8.13:gateway/session.py:901-908,942-954,998-999`: write active_turn_token and optional ISO active_turn_started_at; invalid/empty token clears both.
- 0.21.4 — `v2026.9.21:gateway/session.py:522-526,555-598`: only nonempty string transport_profile survives.
- 0.21.6 — `v0.21.6:gateway/session.py:545-621`: add plain yolo and sanitized optional prompt_pin. Invalid pin omitted.
- 0.22.1 — `v0.22.1:gateway/session.py:484-630`: yolo_toggle present wins, else only literal old yolo=true → True, all other old states unknown; write legacy yolo as boolean and yolo_toggle nullable. No reconstruction of old explicit OFF. Absorbs `0.20.0__0.20.1.files.md:L55`, `0.21.3__0.21.4.stores.md:L81`, `0.21.5__0.21.6.stores.md:L73`, `0.22.1__0.22.3.files.md:L62`.

- Absorbs: `0.22.2__0.22.1.files.md:L103`; `0.22.5__0.22.6.files.md:L77`.

### routing-restore-origin

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.6|1.0.2|Restore only an origin that regenerates the same key.|`v0.22.6:gateway/session_route_recovery.py:32-68`|

- S / SessionStore load, after DB/J import before stale-owner evaluation. Introduced 0.22.6; last carried 1.0.2.
- 0.22.6 — `v0.22.6:gateway/session_persistence.py:379-401`; `v0.22.6:gateway/session_route_recovery.py:32-68`. Needed = origin None, owning row has reconstructable same-platform source and generated key exactly equals stored key. (1) Read owner via key; prefer valid stored origin else require chat_id; stringify, default chat_type=dm, preserve thread/user/display/profile. (2) Use entry platform else stored source; validate against canonical key generation/config, fill only if equal, persist on save, no new session. Fixture matching DM row → populated origin; same chat/different thread or disabled plugin → unchanged/owed when ambiguous. No marker except value. Absorbs `0.22.5__0.22.6.stores.md:L44`, `1.0.1__1.0.2.md:L249`.

- Absorbs: `0.22.5__0.22.6.files.md:L77`.

### routing-restore-captured-owner

Damaged input (S11): the release handles malformed or nonobject lineage JSON at this routine’s own boundary; the tool applies the target rule: Run the exact guarded candidate and preferred-edge traversal, treating unreadable markers as absent, not a proof failure. It can still stamp the selected ancestors’ source/provenance while leaving raw metadata alone; the worker, preferred-child and surface gates still apply (`v0.22.3:hermes_state_compression.py:28–50,112–170`; `v1.0.2:persistence/sqlite/_schema_ddl.py:24–42`, `persistence/sqlite/conversation/_store/compression.py:104–158,209–222`). Report only the affected store path and row ID; do not dump JSON or add a hold.

Left for Hermes (G07): Preserve candidate route, parent markers and competing rows. Only validated child capture permits reopen and CAS. Do not let generic peer healing bypass undecided or competing ownership.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.23.6|1.0.2|With bounded ancestry and no competitor, restore captured delegate's owner.|`v0.23.6:gateway/session_recovery.py:36-92`|

At gateway startup in 1.0.1 and 1.0.2, exclude entries with a local receipt target from captured-owner repair. Resolve those entries by the receipt rule in `routing-heal-ended-peer` before testing delegate capture on the remainder. Reopen a proved owner immediately, not via a deferred unlocked callback. Save again only if the stale pass pruned or recovered entries. See `v1.0.1:gateway/session_persistence.py:902–960` and `v1.0.2:gateway/session_persistence.py:902–960`.

- S / gateway load and lookup; after session provenance/backfill and before generic ended-peer recovery. Introduced 0.23.6; last carried 1.0.2.
- 0.23.6 — `v0.23.6:gateway/session_recovery.py:36-92`; `v0.23.6:gateway/session.py:1012-1039,1082-1100,1142-1160`. (1) Classify non-chat-owned delegate (`_delegate_from` or created_source=subagent; explicit reset/adoption excluded); bounded acyclic parent proof, reject >16 hops per source guard, missing/foreign-key/younger ancestor. Require no competing nondelegate live, newer-starting, or later-ending row outside chain; ended owner must be session_switch ended no earlier than child's start. (2) Only if proof succeeds, reopen owner under target guards (freeze reset children, clear only automatic archive), CAS route away from captured child, retain settings/origin, clear active_turn_token, active_turn_started_at, resume_reason, last_resume_marked_at, set resume_pending/suspended false. Never reparent transcript. Needed = referenced child and entire proof; completion = owner routed. Fixture same-key switched parent P→delegate C with no competitor → P; with second live competing row → unchanged. Reopen DB writes use real writer timestamps where applicable. No inference from transcript text. Absorbs `0.23.5__0.23.6.stores.md:L54`.

Prioritize valid local binding; reopen proven owner and CAS the existing routed child, preserving settings. Reopen freezes reset children and unarchives only automatic archives. If CAS loses, do not retarget a newer route.

1. At startup local-receipt target has priority. On eligible ended route with origin and not suspended, or lookup of stale child not explicitly reset/local/API-bound, prove owner. Follow `_delegate_from` while delegate (truthy marker or `created_source=='subagent'`, excluding reset/adopted chat). Require string, unseen parent and cap (`len(chain)>16` before hop fails). Require owner same key and started no later than child. Allow live owner or ended `session_switch` with end no earlier than child's start.
2. Scan all other same-key rows incl archived/hidden/children without projected tips. Exclude chain and delegates. Reject if other live, started later than owner, or ended later than ended owner. Reopen proven owner first (including reset freeze, retire queued accepts, clear ended fields, unarchive **only auto-archive**); CAS existing route only while it names child. Keep settings, origin, model/yolo/name; clear active_turn_token, active_turn_started_at, resume_reason, last_resume_marked_at; set resume_pending and suspended false. Save via target gateway routine, respecting retirement fences/mirror scope. `v1.0.2:gateway/session_recovery.py:38–94`; `v1.0.2:gateway/session.py:1184–1201`.
3. Completion: reopened owner and existing route pointing to it; child remains. Fixture: p switched at 5, delegate child c started 4, same-key route→c, no competitors → p open, route→p, child unchanged. Later same-key live competitor → no restore. Never-guess: need both stores, key, proven owner; no fabricated live route. No release marker. Non-determinism: routing save's changed-entry timestamp, compare by range not exact clock. Absorbs `0.23.5__0.23.6.stores.md:L54,L108`.

- Sources and absorbed entries: `v0.23.6:gateway/session_recovery.py:36–92`; `v0.23.6:gateway/session.py:1012–1039,1142–1160`; `v0.23.6:gateway/session_persistence.py:572–635`.

### routing-heal-ended-peer

Left for Hermes (G07): Preserve candidate route, parent markers and competing rows. Only validated child capture permits reopen and CAS. Do not let generic peer healing bypass undecided or competing ownership.

**Reset-marker ownership at START (all target spans):** The lock-held loader can reach a real reopen before any incoming message. Use the launch home’s hydrated `state.db` routing scope and the `sessions.json` mirror under its resolved `sessions_dir` (default `sessions/sessions.json`; respect tagged legacy `gateway.json` `sessions_dir` when it identifies an admitted path) for the actual `session_key`, `session_id` and usable origin; require the tagged stale-entry verdict and source/owner/peer selection on the selected row, using that target's store binding. Origin healing applies only on targets that carry it. Through 0.21.0 peer recovery itself calls `_should_reset` on the recovered entry: use launch `config.yaml` `session_reset` (else `gateway.session_reset` if the top-level key is absent), legacy `gateway.json` `default_reset_policy`, `reset_by_platform` and `reset_by_type` under tagged precedence, the persisted last activity/origin, the target clock and the actual process-inhibit guard. A reset decision promotes a boundary instead of reopening. From 0.21.1 the split **startup peer** wrapper reopens a selected row without that `_should_reset` call; the live get-or-create path still evaluates reset separately. Do not copy its guard into the boot path. For delegate capture, retain that branch's own `_route_reset_reason` veto. See `v2026.8.13:gateway/config.py:1081–1098,1360–1370`, `gateway/session.py:2032–2056,2317–2362`; `v2026.9.7:gateway/session_recovery.py:181–194`; `v1.0.2:gateway/session_recovery.py:298–325`, `gateway/session_persistence.py:930–943`. Pass only the selected ID to the per-parent writer in [sessions-reset-child-marker](state-backfills.md#sessions-reset-child-marker). A missing or undecided route, mere ended row, local receipt repoint without reopen, or unproved candidate is not permission to stamp.

| Target (DATA order) | Reopen reached on a proved startup load | Caller evidence |
|---|---|---|
|0.20.1–0.21.0|Stale route with origin → `_recover_session_from_db`; only success, not reset promotion, reopens the recovered row. The additional get-or-create and switch call sites are live, not startup sweeps.|`v2026.8.13:gateway/run.py:11197–11203,12224–12226`; `v2026.8.13:gateway/session.py:1425–1461,1981–2056,2706,3413`|
|0.21.1–0.22.2|Same startup stale recovery through the split persistence/recovery code, with the target route/owner guards. `_reopen_session_row` catches/logs failure; the child and parent writes still share one transaction.|`v2026.9.7:gateway/session_persistence.py:270–277,310–355`, `gateway/session_recovery.py:181–194,260–269`; `v0.22.0:gateway/run_startup.py:743–749`, `gateway/session_persistence.py:265–284,317–363`, `gateway/session_recovery.py:237–250,316–324`|
|0.22.1–0.23.5|0.22.1 routes to the key's owning store; from 0.22.3 a valid local receipt keeps or repoints its target without reopening here (first admitted turn may reopen it). Other successful recoveries still reopen; from 0.23.3 use the registered writer.|`v0.22.1:gateway/session_persistence.py:331–385`; `v0.22.3:gateway/session_persistence.py:416–478`, `gateway/session_recovery.py:232–245,311–320`; `v0.23.3:gateway/session_persistence.py:487–552`, `gateway/session_recovery.py:240–254,316–326`|
|0.23.6–1.0.2|After receipt veto, a proved delegate capture can also reopen the original owner before repoint; fallback peer success still reopens. 1.0.1–1.0.2 boot takes the locked path, not the public deferred-reopen path.|`v0.23.6:gateway/session_persistence.py:572–642`; `v1.0.2:gateway/run_startup.py:755–759,1696–1705`, `gateway/session_persistence.py:752–794,902–979`, `gateway/session_recovery.py:298–315,374–382`|

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.22.2|Try peer recovery before dropping an ended handle.|`v2026.8.3:gateway/session.py:1390-1510`|
|0.22.1|0.22.1|Resolve owner store by key.|`v0.22.1:gateway/session_persistence.py:317-391`|
|0.22.3|1.0.2|Check local receipt before peer or stale verdict.|`v0.22.3:gateway/session_persistence.py:416-505`|

- S, J / SessionStore startup. Introduced before 0.20.0; last carried 1.0.2. Needed = ended referenced row AND deterministic tagged verdict reopens a selected session or changes/removes a route. A same-ID reopen can write the row and its children without rewriting the mirror; missing row is not ended. No general purge of ended history.
- floor — `v2026.8.3:gateway/session.py:1390-1510`. Check row end_reason, try peer recovery before dropping stale handle. Do not destroy legacy SQL-less session.
- 0.22.1 — owner store from key rather than launch store, revised local authority and retirement handling. `v0.22.1:gateway/session_persistence.py:317-391`.
- 0.22.3 — local receipt first: same id keep; different id replace shallow copy. Else compare peer, origin, scope, profile, compression/reset. Recovery same id keeps counters, alternate live tip retains prompt pin only for compression tip; definitive stale prune. DB error or missing target is not a deletion decision. `v0.22.3:gateway/session_persistence.py:187-225,416-505`. (1) Evaluate on merged entries. (2) Apply only determined target/removal then save, no disabled-mirror full write after successful DB save. Fixture ended parent with verified live tip → tip; suspended/unavailable owner → do not infer. Completion = resolved mapping. Runtime-specific failed recoveries belong to §6. Absorbs `0.22.1__0.22.3.files.md:L62`, `0.22.4__0.22.5.md:L97`.

- Absorbs: `0.22.2__0.22.1.files.md:L103`; `0.22.5__0.22.6.files.md:L77`.

### routing-strip-retired-mirror

Scope (G04): Use the lock-held startup loader. Freeze only unresolved scope, mirror, retirements and dependent ownership; report `gateway-routing-scope` under PASSES.md §4.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.3|1.0.2|Remove fenced mirror keys even when full mirroring is off.|`v0.22.3:gateway/session_persistence.py:43-88`|

- J / SessionStore load/save, after fences in S. Introduced 0.22.3; last carried 1.0.2.
- 0.22.3 — `v0.22.3:gateway/session_persistence.py:43-88,352-414,551-600`; `v0.22.3:hermes_state_mutation_retirement.py:320-368,402`. (1) Require successful DB load and skipped retired entry (not a shadowed duplicate), or direct targeted strip. Use target SQL's own marker/namespace fence, malformed fence JSON conservative, expiries per seven-day horizon, main namespace local-owner check. (2) Enabled mirror: save target `_README` + serialized entries, excluding refused keys. Disabled mirror successful DB save: reread J, preserve underscores/non-dicts/missing/nonstring IDs and all unfenced entries; optionally restrict to supplied IDs. Rewrite only if shrinks. The disabled-mirror strip never creates a file. An enabled full save can create one (FRESH.md §3, Gateway). Completion = no matching fenced keys, not a release stamp. Fixture same sid under two namespaces with only one fence → only matching key removed, `_notes` remains in disabled mode. Use controlled clock for expiring fences; not dead-process leases. `v1.0.2:persistence/sqlite/gateway/_routes.py:76-138`. Absorbs `0.22.1__0.22.3.files.md:L54`, `0.23.2__0.23.3.files.md:L45`, `1.0.1__1.0.2.md:L250`.

- Absorbs: `0.22.5__0.22.6.files.md:L77`.

### routing-adopt-slack-peer

Left for Hermes (G08): Keep the old Slack DM key and matching session, without a fabricated scoped competitor. Class (b), no offline write. A matching non-forced incoming route lookup or, from 0.21.4, a boot watcher processing a pending handoff can reach adoption without a new message. The earlier handoff watcher made a synthetic lookup but did not supply Slack workspace scope, which adoption requires. At 1.0.2 a real active transport, resolved home channel/thread (including the result of live thread creation) and workspace scope still decide who can claim; moving the legacy key now changes the winner. Unscoped DM is first eligible claimant; channel/group requires workspace proof. No replay or fabricated handoff.

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.21.3|Move eligible old key and rewrite peer.|`v2026.8.3:gateway/session.py:1734-1778`|
|0.21.4|0.23.2|Carry receiving transport profile.|`v2026.9.21:gateway/session_recovery.py:239-294`|
|0.23.3|1.0.2|Typed peer writer and explicit messaging lane.|`v0.23.3:gateway/session_recovery.py:339-394`|

- Boot path cutover: `v2026.9.14:gateway/run_startup.py:1460–1492` builds the earlier unscoped source; `v2026.8.13:gateway/session.py:1831–1841` requires Slack scope. `v2026.9.21:gateway/run_startup.py:1421–1438,1534–1536,1613–1644,1684–1694` starts the watcher and constructs the scoped Slack source before get-or-create; `gateway/run_adapters.py:470,508–513` lists/claims pending rows and `gateway/session.py:917` reaches adoption. Final path: `v1.0.2:gateway/run_startup.py:1612–1632,1790–1861,1930–1937`, `gateway/run_adapters.py:552–635`, `gateway/run_topics.py:287–300`, `gateway/session.py:1033–1042`.
- S + J / matching live Slack lookup or scoped handoff. Introduced before 0.20.0; last carried 1.0.2. Needed only if old key exists, new absent and scope identity provable. First requesting workspace wins unscoped DM; never choose one offline. Unscoped channel/group cannot be claimed. Preexisting scoped entries never overwritten.
- floor — `v2026.8.3:gateway/session.py:1734-1778,2348-2388`. Move not copy, update session_key/origin/platform/chat_type, save then rewrite peer. Same conversation id, no transcript copy.
- 0.21.4 — receiving bot's actual transport_profile when known, not runtime namespace. `v2026.9.21:gateway/session_recovery.py:239-294,326-349`.
- 0.23.3 — typed peer writer with explicit messaging_lane rather than reduced-signature fallback. `v0.23.3:gateway/session_recovery.py:339-394`. Fixture old entry workspace W, matching source W/new key absent → old gone, new targets same id, peer W; missing request/first claimant → owe not mass-rewrite. `v1.0.2:gateway/session_recovery.py:423-451`. No unique release marker. Absorbs `0.20.0__0.20.1.stores.md:L203`, `0.21.3__0.21.4.stores.md:L81`, `0.23.2__0.23.3.files.md:L46`, `1.0.1__1.0.2.md:L256`.

### telegram-topics-v2

Left for Hermes (G22): The `telegram-open` pass converts recognized existing families eagerly; no feature activation or seed. For the live operation itself, the target opens/repairs on a real enable/bind (including explicit feature preparation) or, where carried, an active feature read that reaches the missing-column heal below. Mere table presence, config, idle adapter/session-store startup or an old stamp is not that caller. A real handoff can enter the topic path, but its live destination is not reproducible offline. Preserve absence and all bindings not changed by the tagged schema conversion. No notice.

|First|Last|Behaviour|Source|
|---|---|---|---|
|floor|0.21.0|Repair old non-cascading FK and stamp 2.|`v2026.8.3:hermes_state.py:8468-8567`|

- S / enable or bind on used topic family only. Introduced before 0.20.0; last carried 0.21.0. 0.21.1 replaces this standalone FK heal by profile-based rebuild; nonstock profiled broken FK no longer healed.
- floor — `v2026.8.3:hermes_state.py:8468-8567`. (1) On a real enable/bind only, create missing mode/bindings/indexes (`v2026.8.13:hermes_state.py:10717–10728,10830,11075`). Read state_meta version, non-digit/missing=0. (2) If <2 and PRAGMA foreign_key_list binding contains sessions reference with on_delete != CASCADE, rebuild named columns into `_new`, drop/rename and recreate UNIQUE session_id and nonunique (user_id,chat_id) indexes. No FK at all is not this predicate. (3) Set text `2`; never downstamp profiled/later tables. Needed = missing objects or unstamped/old recognized family, not a row count. Fixture v1 with existing session and binding → retained with cascade and `2`; absent both without topic use → untouched; a real topic open initializes both. Absorbs `0.20.0__0.20.1.stores.md:L202`, `0.21.0__0.21.1.state.md:L59`.

### telegram-topics-v3

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.1|0.21.3|Rebuild preprofile topic tables on write; old profile is default.|`v2026.9.7:hermes_state_telegram.py:25-63`|
|0.21.4|1.0.2|Also repair on missing-column read; filter orphan bindings.|`v2026.9.21:hermes_state_telegram.py:103-169`|

- S / live feature request or qualifying active feature read; introduced 0.21.1 and carried through 1.0.2. This round leaves the slot unchanged; EAGER separates the existing-family conversion from request-only creation. Early repair changes 0.21.1–0.21.3 reads from empty to active before enable/bind and installs the cascade before ordinary pruning (`v2026.9.7:hermes_state_telegram.py:98–148`).
- 0.21.1 — `v2026.9.7:hermes_state_telegram.py:25-63,110-148`. On enable/bind: create/rebuild only table lacking profile_name; copy every old row with literal `'default'` even in named home, FK errors not silently discarded. Reads of old tables can return empty until write. Profile column already present → no arbitrary FK/PK correction.
- 0.21.4 — `v2026.9.21:hermes_state_telegram.py:26-63,103-169,251-257`. Also same upgrade/retry on read failing specifically no such column: profile_name, not missing table. (1) Mode then bindings; drop stale `_new`, rename original `_legacy`, create canonical, copy explicit columns, bindings only WHERE EXISTS sessions.id=session_id, drop old. (2) Unique session_id, nonunique `(profile_name,user_id,chat_id)`; UPSERT stamp `3` last. Complete marker both PKs and indexes on stock histories. On 1.0.2 a real missing-`profile_name` read or enable/bind/prepare still rebuilds stock v1/v2 tables with `default` ownership and a cascading binding FK. An already profiled binding table with a non-canonical or missing FK is not rebuilt: the column test short-circuits even on a write request, and the stamp/index work is not FK repair. A read failing because the table is absent returns empty, not initialization. See `v0.21.7:hermes_state_telegram.py:97–135,175,311`, `v1.0.2:persistence/sqlite/gateway/routing.py:68–85,306–316,390–397`, `_routes.py:364–402`. Fixture valid + orphan → only valid default binding, both modes preserved; all-profiled custom shape not repaired by deletion. `v1.0.2:persistence/sqlite/gateway/_routes.py:364-402`. Absorbs `0.21.0__0.21.1.state.md:L54`, `0.21.3__0.21.4.stores.md:L78`, `0.22.3__0.22.4.md:L130`, `1.0.1__1.0.2.md:L255`.

- Absorbs: `0.22.0__0.22.2.md:L91`; `0.22.1__0.22.3.stores.md:L118`; `0.22.2__0.22.1.stores.md:L47`; `0.22.3__0.22.4.md:L128`; `0.22.4__0.22.5.md:L104`; `0.22.5__0.22.6.stores.md:L36`.

### delivery-create-base

Datum and evidence key: `state.db:delivery_obligations`, independently dated from the enclosing `state.db`.

- Trigger class (a): the enabled gateway boot sweep reaches the ledger initializer. Real delivery/reconnect can also open it; do not simulate either, or spend a delivery attempt. On a boot that reaches the sweep, read **that launch home's** effective `config.yaml` `gateway.delivery_ledger` (missing or lookup exception defaults on in the release; a held/unreadable config under the catalogue’s damage policy is not permission to write; stripped case-insensitive strings `false`, `0`, `no`, `off` disable; otherwise ordinary truthiness for nonstrings). This schema gate does not require connected adapters or existing obligations: adapter targets filter claims inside the sweep, not its open. Honor a proved fatal earlier startup veto. See `v2026.8.13:gateway/delivery_ledger.py:236–267,339–352`, `gateway/run.py:11086–11105,12045–12057,12219–12226`, and `v1.0.2:gateway/run_startup.py:376–410`, `gateway/delivery_ledger.py:393–402`.

**Launch selection is not the profile roster.** For each represented boot, resolve process home first. Never assume a default-home boot.

**Launch premise — decided 2026-12-12.** Represent a gateway boot only with gateway-authored persisted evidence resolved by the shared scope reader, not merely an assumed default launch. For each admitted evidence kind exclude shapes writable by non-gateway operations, not just empty stores. In particular routing rows never establish a gateway boot on their own, on any target: session recovery already copies `gateway_routing` with the canonical tables at the first target (`v2026.8.13:hermes_cli/session_recovery.py:33–39,1615–1624`), and `hermes sessions repair-profiles --apply` moves stray rows into the default routing store from 0.21.4 (`v2026.9.21:hermes_cli/sessions_repair_profiles.py:125–133,270–296`; later `v0.22.1:hermes_state_profile_repair.py:323–333`, `v1.0.2:hermes_cli/sessions_repair_profiles.py:174–176,334–368`). The final move carries the same `(scope, session_key, entry_json, updated_at)` and leaves no independent provenance receipt in the row; require separately gateway-authored evidence if its origin cannot be excluded. A genuine recognized `sessions/sessions.json` gateway mirror is evidence; whole-home copies retain proof by policy, not because provenance of a copied original can be determined. Ledger evidence requires a writer proved exclusive in that span/shape, and a table that carries every column all carried tagged declarations of that ledger have (recognition, not schema ownership: no type, index or later optional-column demand; a table merely named `delivery_obligations` or `executions` is not evidence): recovery outputs or other producible declarations are not independent ownership proof. The final cron standalone reconnect helper itself requires a retryable live rejection before recording a row (`v1.0.2:cron/scheduler_delivery_standalone.py:113–137`); do not infer an exclusive writer merely from the table's name. Empty routing, bare home, supervisor marker and desired-state alone never establish a boot. Use [cron §3](cron.md#executions-declared-schema) for shared stored veto chronology; absence or unreadability is unknown, not proved no. The run-elsewhere veto follows the home as written and as resolved and any same-directory marked name of those readings' roots (`v0.23.4:hermes_cli/profiles_run_elsewhere.py:222–293`, unchanged logic through 1.0.2); a reading's marker folder is read through the admitted view at its root (the installation root or any admitted home), and a folder outside every admitted view, or one that cannot be listed, is unknown. Neither topology nor supplied launch facts override a known stored veto. A previously resolved scope belongs only to its target and unchanged fingerprinted inputs.

For a proved default launch its ledger placement is the default home in both mux and standalone modes; a named home is a separate boot only when proved selected, not merely because it has config, a conversation store, or a stale runtime snapshot. A ledger table is evidence of a gateway surface, not proof by itself of the selected topology. For a known supervised container use the per-target selection chronology in [gateway-seed-container-intent](#gateway-seed-container-intent): read intent from the floor, use typed mode from 0.21.1, fold named intent from 0.21.4, allow named standalone slots from 0.21.6 and honor the known foreground owner from 0.23.2. Only persistence of selected legacy intent is new at 0.23.6. This is not a generic service record; no synthetic supervisor and no ambient overrides.

**Topology for a selected launch.** Read the launch home's configured process environment from its tagged `.env` layer (do not borrow the upgrade process's environment). Below that layer the process starts with the stock environment (no overrides, known empty) unless launch overrides are declared per home and target (`--launch-overrides`; owner ruling LAUNCH-ENV = A, 2026-12-18); the administrator's managed `.env` layers over both. A configuration reference to a name nothing declares or binds stays unknown (ruling L2-9), not its literal text; a direct setting nothing declares (e.g. `GATEWAY_MULTIPLEX_PROFILES`) is absent. For ordinary boot the config loader starts from legacy `gateway.json`; a **present** top-level `config.yaml` `multiplex_profiles` replaces the flat value, including null, and YAML `gateway.multiplex_profiles` bridges only if the flat key is absent in both layers. The typed parser falls back from a null flat value to the parsed `gateway` subsection (legacy JSON can supply it); a recognized `GATEWAY_MULTIPLEX_PROFILES` overrides last, blank/invalid does not. Use managed overlays only where the tagged reader uses them; neither an inaccessible config nor an assumed ambient override is positive launch evidence. Through 0.21.3 this is opt-in; through 0.21.2 also apply the tagged `multiplex_profile_allowlist` (top-level key first, otherwise `gateway.multiplex_profile_allowlist`; absent allows all, empty only default). From 0.21.4 `false` is retired and means the same guarded default as unset; explicit true otherwise wins. From 0.21.5 a named `config.yaml` `gateway.standalone` forces standalone when launched and excludes it from the multiplex roster; named `gateway.parked` excludes it from that roster but does not choose an independent launch. From 0.22.1, when the resolved roster calls for multiplex, the named-launch boot guard separately reads `explicit_multiplex_flag` (recognized process env first, then raw named `config.yaml` top-level value if non-null, else nested `gateway.multiplex_profiles`, with no legacy JSON fallback for this check). A true result vetoes the named launch; otherwise the guard downgrades it to standalone. Being *able* to start standalone does not prove selection. Apply known blockers (e.g. single eligible home, supervised slot, independent service, duplicate bot credential, unrouteable listener) and leave any topology-dependent output unresolved if a decisive input is unknown. Sources: `v2026.8.13:gateway/config.py:40–112,1187–1225,1268–1269,1309–1443`, `gateway/run.py:1993–2002,2042–2069`; `v2026.9.14:gateway/config.py:688–695`; `v2026.9.21:hermes_cli/gateway_multiplex_mode.py:93–159`; `v2026.9.24:gateway/config.py:46–63,753–760`, `hermes_cli/gateway_multiplex_mode.py:108–159,228–257`, `hermes_cli/profiles.py:979–1075`; `v0.22.1:gateway/run_bootstrap.py:471–504`; `v1.0.2:gateway/config.py:47–63,864–873,938–978`, `gateway/config_loader.py:98–102,117–144`, `gateway/run_bootstrap.py:632–669,974–1006`. The primary **adapter config** may reload under a scoped home, but that does not move the ledger: through 0.21.5 the mux config reload uses the launch home, from 0.21.6 it uses default-root scope (`v2026.9.24:gateway/run.py:1863–1878`; `v0.21.6:gateway/run.py:1850–1868`). The boot ledger gate above still loads its unscoped launch config.

| Target (DATA order) | Physical destination and open policy |
|---|---|
|0.20.1–0.21.4|The direct opener uses `get_hermes_home()/state.db`; the unscoped boot sweep opens the **launch** home. A later delivery under a served profile override could open that profile's store, but this request path does not authorize an offline secondary open. `v2026.8.13:gateway/delivery_ledger.py:74–112`; `v2026.9.21:gateway/delivery_ledger.py:171–181`.|
|0.21.5–0.23.2|Every call uses `get_process_hermes_home()/state.db`, including when serving another profile. The enabled sweep opens one physical ledger per proved process launch; transport identity is a row field, not a destination. `v2026.9.24:gateway/delivery_ledger.py:171–185`; `v0.23.2:gateway/delivery_ledger.py:171–185`.|
|0.23.3–1.0.2|Same process home through the registered persistence scope. Its `state-open` initialization and persistent policy precede `_ensure_obligations_table`. Do not create a ledger-only file on this branch if the holder prerequisite is not yet available. `v0.23.3:gateway/delivery_ledger.py:168–180`, `persistence/sqlite/_holder.py:524–557`, `persistence/sqlite/gateway/_delivery_ledger.py:99–107`; `v1.0.2:gateway/delivery_ledger.py:168–180`.|

**Direct opener through 0.23.2:** Journal setup precedes unconditional `CREATE TABLE IF NOT EXISTS`, even on a settled table. Through 0.21.2 use the tagged direct WAL helper; 0.21.3–0.23.2 use `open_db` with its target journal policy, tuple rows, 10s busy timeout and FK off. Include pending *persistent policy* work even when no DDL is due; reuse equivalent settled setup from `state-open` rather than republishing an unchanged image. From 0.23.3 the registered writer supplies setup. See `v2026.8.13:gateway/delivery_ledger.py:78–112`, `v0.22.0:gateway/delivery_ledger.py:179–208`, `v2026.9.14:hermes_cli/sqlite_util.py:42–63`. Scope journal decisions to the selected physical file and the tagged config read; do not infer mode from table completeness.

Left for Hermes (G28): From 0.21.5, evaluate `gateway-ledger-multiplex-pending` only when persisted launch selection proves a named profile is served by multiplex from a different physical home. Inspect only its own distinct admitted `state.db:delivery_obligations` for `state IN ('pending','attempting','failed')`; do not infer service from a directory or a stale runtime snapshot. No live owner/transport check, no attempts, no transfer or deduplication between owners. A later proved standalone boot may again read the profile-local ledger. Before the cutover a scoped recording used the profile home; from 0.21.5 both writers and sweep use process home. `v2026.9.21:gateway/delivery_ledger.py:171–181,266–278`; `v2026.9.24:gateway/delivery_ledger.py:171–185,385–409` (the state filter is at 396); `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:188–205`.

Left for Hermes (G21): A mux-served profile is not a separate startup placement. If independent launch is not established, leave its ledger absent or unchanged; likewise preserve an explicitly disabled or unproved boot's ledger. Existing rows/transport profiles are not moved or claimed. A later real standalone boot or delivery can still initialize the same component, so no additional notice. The root launch ledger is still eligible when independent of the undecided secondary input.

- Introduced 0.20.0; last carried 1.0.2. Needed: a proved open and missing table **or** pending persistent opener work; the next slot checks the independently dated column. Deduplicate by physical destination. Fresh content: FRESH.md §3. Apply only tagged DDL/settings; no write on an unchanged settled file.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|0.20.5|Declare the original obligations table.|`v2026.8.3:gateway/delivery_ledger.py:97,259,339`|
|0.20.6|1.0.2|Include nullable adapter_profile in fresh CREATE.|`v2026.8.27:gateway/delivery_ledger.py:113–136`|

1. Freeze topology and evaluate the physical owner and component level before staging. A named profile allowed to launch is not another launch to simulate.
2. Reproduce the opener in order, then declare `delivery_obligations` if missing (only its primary-key autoindex); run the separately owned additive slot when present. Never synthesize a delivery, claim or stamp.
3. Reopen and verify the specified content, mode and any indexes. The output itself is the completion marker, not an installation version. Compare generated times or IDs by format and stability on reread, not by fixture value.

Fixture: with the stated trigger and no output, expect the matching image from FRESH.md §3 (State: one open, then settlement) and no second write. Without the trigger expect no creation. This absorbs the FRESH.md §2 inventory entry for `state.db: delivery_obligations`. Verify the spans with `git show TAG:gateway/delivery_ledger.py` at the cited generators.

### delivery-add-adapter-profile

Datum and evidence key: `state.db:delivery_obligations`; a newer core session schema does not date this component.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.6|1.0.2|Add nullable adapter_profile; no inferred backfill.|`v2026.8.27:gateway/delivery_ledger.py:99-136`|

- S / open delivery obligations ledger (including the enabled startup sweep); introduced 0.20.6; last carried 1.0.2.
- 0.20.6 — `v2026.8.27:gateway/delivery_ledger.py:99-136`. (1) If delivery_obligations exists without adapter_profile, ALTER ADD `adapter_profile TEXT`. (2) Verify column; old rows NULL, existing profile never overwritten. Do not infer bot from session owner, send, acquire, reclaim or prune. Fixture pending old item → identical + NULL, no ledger on a reached sweep → base creation already includes the column. Marker = additive column. `v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:33-53`. Absorbs `0.20.5__0.20.6.stores.md:L119`, `0.22.4__0.22.5.md:L148`, `1.0.1__1.0.2.md:L254`.

- Absorbs: `0.22.1__0.22.3.stores.md:L118`; `0.22.2__0.22.1.stores.md:L47`; `0.22.3__0.22.4.md:L167`; `0.22.4__0.22.5.md:L140`; `0.22.5__0.22.6.stores.md:L36`.

### rooms-reconcile-authority

Left for Hermes (G27): Leave a named authority placement unopened if persisted selection does not settle multiplex or the choice needs live reservation/serving evidence. Preserve the holder and related data as-is; the target opens the selected authority on ordinary service start. No notice for missing live selection or an unused placement.

Fresh branch (FRESH.md §3, Room placement and first touch): Count the first startup list, even an unready read, as use. Initialize the selected placement even without rooms. From 0.23.0 independently ensure `hosted_room_router_claims` only on a real router verb, not on import or list. See `v0.23.0:tui_gateway/hosted_room_router_call.py:85–125`.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|0.21.1|Core room authority schema and event-byte backfill.|`v2026.8.31:gateway/hosted_rooms.py:440-653`|
|0.21.2|0.22.2|Default standalone placement moves to shared-state.db.|`v2026.9.11:gateway/hosted_rooms.py:402-426`|
|0.22.1|0.22.6|Canonical gateway also opens profile placement.|`v0.22.1:gateway/session_hosted_service.py:94-99`|
|0.22.7|0.23.0|Event-kind index.|`v0.22.7:gateway/hosted_rooms.py:379-407`|
|0.23.1|1.0.2|Owed revokes with no room FK.|`v0.23.1:gateway/hosted_rooms.py:153-170`|

- H / open of room repository, unconditional **within this opener only**; introduced 0.21.0; last carried 1.0.2. Needed for authority DDL = selected store is missing or the used room store fails tagged `_schema_is_current` (column subsets, ordered remote PK, named indexes), not existence of an isolated disbanded room. Includes first-add backfill and tombstone insert executed inside this initializer. Complete readiness on same physical placement.
- 0.21.0 — `v2026.8.31:gateway/hosted_rooms.py:195-266,440-653`: hosted_rooms, hosted_room_events, hosted_room_retired_ids, hosted_room_links, hosted_room_remote_runs, hosted_room_revoked_grants, hosted_room_peer_reservations, idx_hosted_room_events_cursor. Root state by default.
- 0.21.2 — same declarations, default now root shared; no automatic transfer yet. `v2026.9.11:gateway/hosted_rooms.py:402-426`.
- 0.22.1 — canonical gateway additionally opens its profile state placement. `v0.22.1:gateway/session_hosted_service.py:94-99`; no merging unrelated named rooms.
- 0.22.7 — also idx_hosted_room_events_kind(room_id,kind,seq). `v0.22.7:gateway/hosted_rooms.py:379-407`.
- 0.23.1 — also hosted_room_owed_revokes; exact 10 fields incl held DEFAULT 0 and PK(room_id,member_id,grant_digest), deliberately no room FK. `v0.23.1:gateway/hosted_rooms.py:153-170,407-432`.
- Algorithm: (1) FK on, BEGIN IMMEDIATE; copy target `_SCHEMA_DDL` in order. Add missing room authority_gateway_id DEFAULT 'legacy', authority_epoch DEFAULT 1, event_bytes DEFAULT 0; events actor_json compact sorted `{id:'legacy',kind:'system'}`, nullable authority_epoch. **Only first ADD** of event_bytes computes sum BLOB lengths of event_id,kind,actor_json,payload_json per room, empty→0. (2) INSERT OR IGNORE disbanded ids with disbanded_at as retired_at. Missing lineage or wrong remote PK: staged `_migrating` rebuild using explicit named receipt fields, absent home/gateway/epoch get `'legacy','legacy',1` (not COALESCE for present NULL); INSERT OR IGNORE, swap, create cursor/kind indexes, verify readiness. Preserve evidence/report if inputs would cause loss. `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:29-126,147-248`. Fixture old disbanded R, non-ASCII event → corresponding byte (not char) total, permanent R; existing zero counter remains zero. Latest marker owed table, earlier markers from delta. Absorbs `0.20.6__0.21.0.stores.md:L51`, `0.22.2__0.22.1.stores.md:L70`, `0.22.6__0.22.7.md:L25`, `0.23.0__0.23.1.stores.md:L83`, `1.0.1__1.0.2.md:L194`–`L198`.

- Absorbs: `0.22.1__0.22.3.stores.md:L101`.

### rooms-router-claims-schema

- Datum / trigger: admitted existing hosted placement / fixed router DDL. Introduced 0.23.0 and carried through 1.0.2. Declare `hosted_room_router_claims(room_id TEXT NOT NULL, discussion_event_id TEXT NOT NULL, owner TEXT NOT NULL, expires_at REAL NOT NULL, PRIMARY KEY(room_id, discussion_event_id))` with the tagged `CREATE TABLE IF NOT EXISTS` SQL; preserve existing table/rows, do not create an absent store or synthesize a claim, owner, release or expired-claim takeover.
- Witnesses: `v0.23.0:tui_gateway/hosted_room_router_call.py:85–87,105–110`; `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:863–884`.

### rooms-import-pre-isolation

Damaged input (G11): the release handles “Source access or copy failure” as follows: Real absent source may get zero receipt; failed copy rolls back source savepoint, handoff retries. See `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35–147`; the tool applies the target rule: Reproduce zero only on established absence. Retain prior successful sources, no failure receipt, no dependent fence or projection of supposed copy. Successful repair leaves no hold; held back: datum only on unresolved input (Source and dependent rooms).

**Inputs (G11).** Installation data: source stores and receipt. Release constants: import savepoint. Machine facts: none beyond the shared writer. `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:41` · `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:119` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:89`. `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35-147` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:89-121`. If the target cannot resolve the affected input, preserve it and report the scoped G11 error, not a §4 notice.

Fresh branch (FRESH.md §3, Room placement and first touch): The first startup list counts as use. Record even a verified zero import only in the root shared destination from 0.21.4. Unreadable sources are not empty.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.4|0.22.7|Copy missing root rooms into shared store; receipt even for zero.|`v2026.9.21:gateway/hosted_rooms_legacy_import.py:21-143`|
|0.23.0|1.0.2|Exclude router claims before cloning.|`v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29`|

- `shared-state.db` / root, first room store open, including unready reads, immediately after authority DDL. Introduced 0.21.4; last carried 1.0.2; **not reversed or removed** by later handoff. Needed: used standalone destination with no hosted_room_legacy_imports row `source='state.db'`, or pre-isolation room source requiring this destination; startup room access enables the destination even without rooms; a bare SessionDB does not. Source only sibling root S.
- 0.21.4 — `v2026.9.21:gateway/hosted_rooms_legacy_import.py:21-143`: skip leases, receipts and `_next`/`_migrating`; copy complete missing rooms plus unscoped rows.
- 0.23.0 — also skip hosted_room_router_claims **before** table cloning. `v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29,69-115`.
- Algorithm: (1) Savepoint; snapshot original target parent ids. RO source: tables GLOB hosted_room*, parents first then lexical. Clone missing table DDL only, intersect columns in source order + explicit legacy defaults, omit other absent fields, no trigger/index cloning. (2) For room_id tables plain INSERT only rows outside original target set (skip whole colliding room); other tables INSERT OR IGNORE. If old parent lacked event_bytes recalc only copied ids. (3) Record `(source='state.db',imported_at=clock,rooms=count)` even when source absent (0). On OSError or SQLite error in the copy, roll back and release its savepoint, leave unreceipted and allow retry. The marker CREATE/INSERT and savepoint release follow outside that catch: their failure propagates to the enclosing schema transaction, not through the retryable copy branch. No source writes. Do not import twice after purge. Newest `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35-147`. Fixture source A,B; target B with different history → only A+children, rooms=1; absent source/used target → 0. Compare time range. Markers = receipt row, not schema of S. Absorbs `0.21.3__0.21.4.stores.md:L46`, `0.22.0__0.22.2.md:L99`, `0.22.3__0.22.4.md:L142`, `0.22.4__0.22.5.md:L124`, `0.22.5__0.22.6.stores.md:L65`, `0.22.7__0.23.0.md:L35`, `1.0.1__1.0.2.md:L199`.

- Absorbs: `0.22.1__0.22.3.stores.md:L101`.

### rooms-handoff-standalone

**Inputs (G12).** Installation data: identity, source fences and destination. Machine facts: OS subject and clock. Release constants: authority naming. `v1.0.2:gateway/hosted_rooms_gateway_import.py:89` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:127` · `v1.0.2:gateway/session_hosted_service.py:326`. `v0.22.6:gateway/hosted_rooms_gateway_import.py:49-154` · `v0.22.6:gateway/session_worker_reservation.py:54-60` · `v1.0.2:gateway/owner_identity.py:17-20` · `v1.0.2:gateway/session_worker_reservation.py:54-60` · `v1.0.2:gateway/hosted_rooms.py:158-164` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-121` · `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:472-534`.

1. Use install:<validated hex>, suffix :gateway-store, Windows sid: plus current process SID or uid: plus decimal POSIX uid. Use target clock after finding fences. No identity → no handoff, no receipt. Test existing and missing targets, local epoch 1 → fence 2 → target 3; retain foreign authority. After interruption retry fenced IDs without duplicate epoch/event on known destinations. Use `install-publish-identity` before the first authority comparison. An unavailable or mismatched former identity follows G13, never a new binding.

Keep unresolved rooms and report G13 for lost identity or G11 for failed import. No separate notice applies.

Damaged input (G13): the release handles “Lost or invalid identity with preexisting local authority or fence” as follows: Mints on missing or malformed, not read failure; selects only exact matches. See `v1.0.2:hermes_cli/install_identity.py:50–84`; the tool applies the target rule: Run identity routine if demanded; keep unmatched rooms and fences, no rebinding by resemblance. Restore matching original identity from trusted backup for those rooms. Successful repair leaves no hold; held back: datum only on unresolved input (Unmatched rooms only).

**Inputs (G13).** Installation data: former authority and identity file. Machine facts: UUID. Unavailable: lost identity. Release constants: the tagged rules below. `v1.0.2:hermes_cli/install_identity.py:55` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:108`. `v1.0.2:hermes_cli/install_identity.py:50-84` · `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-79`. If the target cannot resolve the affected input, preserve it and report the scoped G13 error, not a §4 notice.

Damaged input (G11): the release handles “Source access or copy failure” as follows: Real absent source may get zero receipt; failed copy rolls back source savepoint, handoff retries. See `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35–147`; the tool applies the target rule: Reproduce zero only on established absence. Retain prior successful sources, no failure receipt, no dependent fence or projection of supposed copy. Successful repair leaves no hold; held back: datum only on unresolved input (Source and dependent rooms).

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.6|0.22.7|Fence standalone authority, copy eligible rooms to root gateway, receipt source.|`v0.22.6:gateway/hosted_rooms_gateway_import.py:49-97`|
|0.23.0|1.0.2|Exclude router claims in shared copying helper.|`v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29`|

- Root `shared-state.db` AND root S / startup before canonical service and repeated once after ready; separate from forward import, which the shared opener can perform first. Introduced 0.22.6; last carried 1.0.2. Needed = actual sibling source, durable local installation identity, and handoff schema absent or eligible live local/fenced-unreceipted room. No named-profile fan-in, no global import-complete flag.
- 0.22.6 — `v0.22.6:gateway/hosted_rooms_gateway_import.py:49-97,120-183`; source demote then destination copy with `only=`.
- 0.23.0 — also omit router claims before cloning; both triggers retained. `v0.23.0:gateway/hosted_rooms_legacy_import.py:21-29,69-115`; `v1.0.2:gateway/session_hosted_service.py:326-355`.
- Algorithm: (1) Resolve local `install:<install_id>`, handoff `<local>:gateway-store`. Page live rooms. In an immediate write transaction verify current local authority and increasing epoch, append authority.lost, then update by room ID (not a SQL CAS); never delete source. The fenced-ID scan creates `hosted_room_gateway_handoffs(room_id PK,handed_at)` on the reached existing source even with no matched fences; no table on an absent source. `v0.22.6:gateway/hosted_room_replicas.py:262–283`, `v1.0.2:persistence/sqlite/gateway/hosted_room_replicas.py:220–246`, `v0.22.6:gateway/hosted_rooms_gateway_import.py:78–89`, `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:472–481`. (2) Select fenced ids without source receipt; exclude destination rooms **and retired_ids** from copy. Shared copier only=missing; skip unscoped rows and driver leases/router claims. For sorted missing append authority.claimed at next_seq in destination, increment epoch again, bump revision/next_seq/time; INSERT OR IGNORE `gateway.hosted.owner.v1:<room_id>` with host owner. (3) After destination commit record ALL fenced ids, even known or retired, at common time. Repeat after ready; offline no interventions → no change. Error after demotion leaves retryable fence, not successful handoff. Exact `v1.0.2:gateway/hosted_rooms_gateway_import.py:66-149`; `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py` (`git grep -n 'def import_fenced_rooms\|def record_room_handoff' v1.0.2`). Fixture local epoch 1 → source handoff 2, dest local 3 with distinct events; known dest untouched, both marked. Use only the current OS subject and a validated ID. A new ID does not match an old authority by resemblance. Stale runtime writer checks never authorize superseded generation; strip process bootstrap, compare clock/owner as parameters. Source marker, not mere dest existence. Absorbs `0.22.5__0.22.6.stores.md:L73`, `0.22.7__0.23.0.md:L36`, `1.0.1__1.0.2.md:L251`–`L252`.

### rooms-driver-schema

Fresh branch (FRESH.md §3, Room placement and first touch): On the corresponding actual feature operation only, initialize missing declarations even if none exist yet. Do not fabricate rows or infer use from authority initialization.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|1.0.2|Create driver objects or rebuild obsolete task CHECK.|`v2026.8.31:gateway/hosted_room_driver.py:310-473`|

- H / first driver verb, not plain room open. Introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_room_driver.py:310-473`; (1) Used family incomplete → create leases/tasks and status index `(room_id,status,source_event_seq,created_at,task_id)`, validate columns + room FKs. (2) When objects present but CHECK SQL lacks either quoted `'stopping'` or `'deferred'`, rebuild via `_TASK_COLUMN_ORDER` into `_next`, restore index, validate. Repeat readiness check after partial schema initialization. Unsupported column/FK layout refuses, do not erase. Fixture old CHECK one queued task → exact same row accepts both states; empty unused stays absent. No lease reclamation. Completion = objects/current CHECK, marker presence only. `v1.0.2:persistence/sqlite/gateway/hosted_room_driver.py:154-224`. Absorbs `0.20.6__0.21.0.stores.md:L73`, `0.22.3__0.22.4.md:L150`, `1.0.1__1.0.2.md:L200`–`L201`.

- Absorbs: `0.22.1__0.22.3.stores.md:L101`.

### rooms-replica-schema

Fresh branch (FRESH.md §3, Room placement and first touch): On the corresponding actual feature operation only, initialize missing declarations even if none exist yet. Do not fabricate rows or infer use from authority initialization.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|1.0.2|Complete used replica family without fetching events.|`v2026.8.31:gateway/hosted_room_replicas.py:62-102`|

- H / replica access, lazy; introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_room_replicas.py:62-102`. (1) Ensure base schema first, only on actual replica access. (2) Create missing hosted_room_replicas (room_id PK), hosted_room_replica_events (room_id,seq PK), no fetch/backfill/index/stamp. Needed = either declaration is missing on eligible access. Fixture one replica, event table absent → row unchanged, empty event table; neither on replica access → both empty; without access → neither. Absorbs `0.20.6__0.21.0.stores.md:L81`, `1.0.1__1.0.2.md:L202`.

### rooms-policy-schema

Left for Hermes (G14): Keep existing capacity without a guessed increase. Preparation re-applies MAX independently of the v5 cursor; replay uses the event log while snapshots may refuse overflow.

Fresh branch (FRESH.md §3, Room placement and first touch): Prepare on checkpoint construction through 0.23.2 and on the first repository operation from 0.23.3. Include capacity from 0.22.6. This does not trigger replay, driver, replica, attachment, work or handoff. See `v0.23.3:gateway/hosted_room_policy_checkpoint.py:23`.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|0.22.2|Policy tables and pending/active indexes.|`v2026.8.31:gateway/hosted_room_policy_checkpoint.py:56-134`|
|0.22.1|0.22.5|User-thread partial index.|`v0.22.1:gateway/hosted_room_policy_checkpoint.py:21-58`|
|0.22.6|1.0.2|Capacity singleton, only increases.|`v0.22.6:gateway/hosted_room_policy_checkpoint.py:116-132`|

- H / policy service preparation; lazy relative to ordinary room store, mandatory on policy preparation. Introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_room_policy_checkpoint.py:56-134`: `hosted_room_policy_{cursors,threads,events,watermarks,publications,transcript,transcript_state}`, indexes `idx_hosted_room_policy_pending`, `idx_hosted_room_policy_events_active`. No per-room stamp from DDL.
- 0.22.1 — add `idx_hosted_room_user_thread` over room event log (JSON thread id,seq, partial message.user). `v0.22.1:gateway/hosted_room_policy_checkpoint.py:21-58`.
- 0.22.6 — add `hosted_room_policy_capacity`, singleton 1. `v0.22.6:gateway/hosted_room_policy_checkpoint.py:30-62,116-132`. (1) On eligible preparation, create missing declarations, then upsert max_active_events=MAX(stored,excluded). Service supplies `1+2*MAX_DISCUSSION_MEMBERS*max_rounds` through 0.22.7 (`v0.22.6:tui_gateway/hosted_room_service.py:117`), then `(1+2*MAX_DISCUSSION_MEMBERS*max_rounds+2)*(MAX_DISCUSSION_CONTINUES+1)` from 0.23.0 (`v0.23.0:tui_gateway/hosted_room_service.py:142–146`, `v1.0.2:tui_gateway/hosted_room_service.py:98–121,210–213`; 6 members, default 3 rounds, 5 Continues, invalid paired limits → defaults); direct constructor 64; clamp [64, 2**63-2]. (2) Needed iff missing declaration, singleton absent or below determinable requested capacity. No shrink or replay from capacity increase alone. Unknown effective backend config → owe unknown increase, do not invent. Fixture old max 100, requested 64 → 100; 80→120 for requested 120. Marker table vs row independent. `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:39-109,415-430`. Absorbs `0.20.6__0.21.0.stores.md:L60`, `0.22.2__0.22.1.stores.md:L78`, `0.22.5__0.22.6.stores.md:L81`, `1.0.1__1.0.2.md:L203`.

- Absorbs: `0.22.1__0.22.3.stores.md:L101`.

### rooms-policy-replay

Damaged input (G15): the release handles “Ahead-of-log cursor or nonadvancing page” as follows: Raises projection error for cursor at or beyond next_seq or empty/stuck page below tip. See `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431–472`; the tool applies the target rule: Retain committed prefix, apply complete pages transactionally, do not synthesize missing events or claim completion. Do not invent a contiguous-sequence check beyond the tagged reader. Successful repair leaves no hold; held back: datum only on unresolved input (Affected room projection).

**Inputs (G15).** Installation data: event log and cursor. Release constants: bounded replay. Machine facts: none beyond the shared writer. `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431` · `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:472`. `v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:431-472`. If the target cannot resolve the affected input, preserve it and report the scoped G15 error, not a §4 notice.

Damaged input (G11): the release handles “Source access or copy failure” as follows: Real absent source may get zero receipt; failed copy rolls back source savepoint, handoff retries. See `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_legacy_import.py:35–147`; the tool applies the target rule: Reproduce zero only on established absence. Retain prior successful sources, no failure receipt, no dependent fence or projection of supposed copy. Successful repair leaves no hold; held back: datum only on unresolved input (Source and dependent rooms).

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

- Absorbs: `0.22.1__0.22.3.stores.md:L101`.

### rooms-attachment-schema

Fresh branch (FRESH.md §3, Room placement and first touch): On the corresponding actual feature operation only, initialize missing declarations even if none exist yet. Do not fabricate rows or infer use from authority initialization.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.1|1.0.2|Catalog-name first-add backfill, viewer access and attachment indexes.|`v0.22.1:gateway/hosted_room_attachments.py:354-414`|

- H / attachment feature open; introduced 0.22.1; last carried 1.0.2.
- 0.22.1 — `v0.22.1:gateway/hosted_room_attachments.py:354-414,1357-1363`. (1) Used family missing declarations: create hosted_room_attachment_blobs, hosted_room_attachments; add viewer_access default 0; only first addition of catalog_name folds **all** stored names in 512-row pages (ASCII lowercase else NFKD/casefold/drop combining marks). (2) Install idx_hosted_room_attachments_{expiry,room_state,event}. Preserve opaque blobs, grants, other metadata. Completion = resulting columns/indexes, not catalog_name nonnull for every future row. Fixture `Écho`→`echo` on first add; existing catalog_name not renormalized. Separate committed-reference reconciliation §6. `v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:62-126`. Absorbs `0.22.2__0.22.1.stores.md:L86`, `0.22.3__0.22.4.md:L150`, `1.0.1__1.0.2.md:L206`.

### rooms-work-source-schema

Fresh branch (FRESH.md §3, Room placement and first touch): On the corresponding actual feature operation only, initialize missing declarations even if none exist yet. Do not fabricate rows or infer use from authority initialization.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.22.1|1.0.0|Source producer layout, immutable evidence and shared pending budget.|`v0.22.1:gateway/hosted_room_work_storage.py:11-157`|
|1.0.1|1.0.2|Stop rebuilding pending; charge source plus invalid only.|`v1.0.1:persistence/sqlite/gateway/_hosted_work.py:34-164`|

- H / first work capture/consumption, only on actual feature use; introduced 0.22.1; last carried 1.0.2. SRC=`hosted_room_work_records_source`, INV=`hosted_room_work_records_invalid`; no target table initialization based on constant alone.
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

Left for Hermes (G16): Preserve legacy gateway and roster without a synthetic event. Creation with matching name and members can adopt atomically unless a conflict or tombstone vetoes it.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.21.0|1.0.2|Fence and adopt only on a matching create request.|`v2026.8.31:gateway/hosted_rooms.py:1454-1548`|

- H / matching room create request on existing old id, not a blanket update. Introduced 0.21.0; last carried 1.0.2.
- 0.21.0 — `v2026.8.31:gateway/hosted_rooms.py:1454-1548`; newest `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:264-301,640`. (1) Require live existing legacy authority, nonlegacy requested gateway, matching name/member identity under tagged legacy member matcher. A conflict/tombstone does not permit adoption. (2) In same transaction fence old epoch and next_seq; update normalized members/authority/epoch and revision/next_seq, append `system:authority-adopted` event with target payload/timestamp, verify reloaded event. Needed = proven matching request + old shape. No request → owe, never guess which installed gateway claims. Fixture valid same room/members → one event, bumped epoch, subsequent replay no second adoption. No unique release marker. Absorbs `1.0.1__1.0.2.md:L258`.

### local-adopt-legacy-session

Left for Hermes (G17): Preserve eligible unrouted history without an invented receipt. Authorized resume rechecks capabilities, cwd, transport, model and owner against current restrictions. Do not adopt untracked compression before binding or promise preservation of the old endpoint.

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

### gateway-release-handed-off-receipts

**Inputs (G09).** Installation data: local policy and binding keys, lineage, titles, target session, platform and registration evidence. Release constants: builtin lane tables. Unavailable: plugin registration. Machine facts: none beyond the shared writer. `v1.0.2:gateway/session_authority.py:1887` · `v1.0.2:gateway/session_local_recovery.py:521` · `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:45` · `v1.0.2:gateway/session_bot.py:276`. `v0.22.6:gateway/session_local_recovery.py:427-445` · `v0.23.1:gateway/config.py:217-268` · `v0.23.3:gateway/session_local_recovery.py:441-463` · `v0.23.6:gateway/config.py:223-307` · `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14-106`. See the [target Machine facts and stock defaults](MACHINE-FACTS.md).

1. Read target Platform, bundled names, aliases and registration evidence. Do not equate on-disk executable with a registered lane. Test Yuanbao before and after 0.23.1; canonical case versus padded in set variant; late extracted lane without proof holds both keys, title and lineage. Never use missing receipt as proof of displacement.

Preserve undecidable rows and their dependent proof. Report `gateway-lane-identity` only under PASSES.md §4.

Residual (G09): Use target builtin vocabulary where conclusive, even if later removed. For unresolved registrations retain receipt, title, source and tip as one set. No fallback displacement or adoption. See `gateway-lane-identity` in PASSES.md §4.

- Datum / scope: `state.db` / each-home; start of owning gateway, not an instruction to perform a handoff. Introduced 0.22.6; last carried 1.0.2. The old durable receipt prevents restore **even when no work is in flight** (`v0.22.6:gateway/session_local_recovery.py:427–445`).
- Needed: existing `gateway.local_policy.v1:*` whose valid JSON `entry.session_id` joins the **current** physical target, target has non-NULL `session_key IS NOT` receipt route, target source positively identifies a messaging platform, and lineage (default `[owner]`) is a list of strings. Earlier moved segment alone is not due. Marker: the policy and legacy-binding keys for that owner no longer exist; no release stamp or positive date marker.

|First|Last|Behaviour|First source|
|---|---|---|---|
|0.22.6|0.23.0|For each moved row test `_messaging_platform(source)` locally.|`v0.22.6:gateway/session_local_recovery.py:427–445`; `v0.22.6:hermes_state_local.py:172–267`|
|0.23.1|0.23.2|`yuanbao` is no longer intrinsically a messaging lane: requires external registration. Without established registration, leave receipt and title alone.|`v0.23.1:gateway/config.py:217–268`; `git diff v0.23.0 v0.23.1 -- gateway/config.py plugins/platforms/yuanbao`|
|0.23.3|0.23.5|Build the allowed label set from platform values, bundled names/aliases and registry; pass set into the atomic binding operation. Exact membership matters: unlike direct `Platform(label)` normalization, padded/mixed-case stored source is not itself a member.|`v0.23.3:gateway/session_local_recovery.py:441–463`; `v0.23.3:persistence/sqlite/authority/_local.py:102–115`|
|0.23.6|1.0.2|DingTalk, Feishu, QQBot, WeCom (including callback), Weixin cease to be builtin lanes. Use only provable target registration/aliases. Indexed query at 1.0.0 keeps TEXT affinity on historical numeric IDs; the boot scan does not supply `target_ids`.|`v0.23.6:gateway/config.py:223–307`; `v0.23.6:gateway/session_local_recovery.py:498–524`; `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14–44`|

1. After owner/provenance repair in owner-boot, before title displacement and the later route-load, select the candidate map using `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:14–44`, in the staged authority store. Do not create an epoch or load plugins. Re-read inside the write unit. Unproven plugin source: retain and report `gateway-lane-identity`; do not classify by “not local”.
2. For each validated lineage deduplicate `[owner,*lineage]` in order. Copy the target tuple `(session_key,source,user_id,chat_id,chat_type,thread_id,display_name,origin_json,transport_profile)` including NULL values to other existing segment rows. Walk back along contiguous compression-ended predecessors to segment head; if owner differs and has a nonempty title, transfer only over empty/lower-ranked head title (equal wins at head). Clear both titles first, then set head title/source/hidden. Delete **only** both owner keys for successful handoffs, in the same transaction. Exact SQL `v1.0.2:persistence/sqlite/gateway/_local_lineage.py:45–113`.
3. Stopped-means-stale: strip in-process epoch acquisition/assertion, never mutate live authority state; operate only on proven store. Non-determinism: none for known lanes. Fixtures across variants: receipt O names current T on Telegram while stored route is local; lineage `[O,T]`, O not compression-ended, O has user title, T auto title. Expect O identity copied from T, title moved to T with source/hidden, two owner keys gone, unrelated receipt intact. Same route, missing current target or `lineage:42` → byte-identical. For set variant include an unavailable plugin name → no mutation; for older variant use target's own positive Platform evidence. Absorbs `0.22.5__0.22.6.stores.md:L51`.

- Verified: Across every release in `src/hermes_upgrade/__init__.py:8–33`, compare `git show TAG:<path>` for the named functions and callees, including absent files. AST comparisons of `compact_settled_api_payloads`, `release_handed_off_receipts`, and `release_superseded_bot_chat_at_boot` first find them at 0.22.1/0.22.6/0.22.6; all switch owner code at 0.23.3. Compare `git diff v0.23.2 v0.23.3 -- gateway/session_{api_media,local_recovery,bot}.py persistence/sqlite session_rules/api_payloads.py`; `git diff v0.23.5 v0.23.6 -- persistence/sqlite/authority/{_admission_owner,_runtime}.py`; `git diff v0.23.6 v1.0.0 -- persistence/sqlite/{authority/_runtime,gateway/_local_lineage}.py`. Do not treat type hints, log wording, indexed vs unindexed equivalent lookups or a storage API move alone as different encoded data.
- Also absorbs: `1.0.0__1.0.1.stores.md:L141`.

### gateway-displace-superseded-bot-title

Residual (G09): Use target builtin vocabulary where conclusive, even if later removed. For unresolved registrations retain receipt, title, source and tip as one set. No fallback displacement or adoption. See `gateway-lane-identity` in PASSES.md §4.

Left for Hermes (G10): Keep exact canonical title, root and tip when routing is unproved. The routing index is the serving process's: a served secondary is checked in its own store against the launch home's `gateway_routing` and mirror (`v1.0.2:gateway/run_runtime.py:203–212`, `gateway/session.py:945–953`, `gateway/session_authority.py:1885–1890`). A title left on a label that then needs a registration (yuanbao at 0.23.1, six lanes at 0.23.6) is not retried: `gateway-lane-title`, only where the launch scope's rows, or the mirror for a key they lack or whose row the release rejects, name another live conversation (`v0.23.5:gateway/session_persistence.py:367–379,419–438,458–468,482–485,531–563`; retirement `v0.23.5:persistence/sqlite/gateway/_routes.py:62–101`). Boot can displace an eligible messaging root only for a different current root.

- Datum / scope: `state.db` / each-home plus read-only scoped routing; trigger: start of gateway and actual route transition. Introduced 0.22.6; last carried 1.0.2. Needed: literal title `Bot Chat`, legacy-local creation source, now on recognized messaging lane, and tip's route has a current entry whose compression root differs from this root. Not the ordinary creation of another Bot Chat. Marker/completion: exact holder no longer has the canonical title; no release-level marker.

|First|Last|Behaviour|First source|
|---|---|---|---|
|0.22.6|0.23.0|Guard on persisted title, provenance and superseding route; guarded rename.|`v0.22.6:gateway/session_bot.py:248–273,322–335`|
|0.23.1|0.23.5|Yuanbao now requires plugin registration. Typed lineage/session calls later replace dict reads without changing the boot title assignment. Unlike receipt-set membership, this path still checks `Platform` on the individual label.|`v0.23.1:gateway/config.py:217–268`; `v0.23.1:gateway/session_bot.py:248–273,322–335`|
|0.23.6|1.0.2|As for receipt release, the six remaining retired builtin labels require target-specific registration. Use the actual accepted source as the title label, not a catalog brand name.|`v0.23.6:gateway/config.py:223–307`; `v0.23.6:gateway/session_bot.py:251–277,327–338`; `v1.0.2:gateway/session_bot.py:254–280,330–341`|

**Variant fixtures for both gateway entries:** with no external adapters, positive Yuanbao fixture at 0.22.6; identical old receipt/title stays untouched at 0.23.1. At 0.23.3 a receipt source ` TELEGRAM ` no longer passes exact membership although literal `telegram` does; the separate Bot Chat gate still uses `Platform(label)`. At 0.23.6 repeat both positive fixtures with `feishu` and no external registration: neither runs, whereas ordinary `telegram` still runs. Verify set changes at each carrier with `git grep -h '^name:' TAG -- 'plugins/platforms/*/plugin.yaml'` and `git show TAG:gateway/config.py` (Platform and `_missing_`).

1. After release-handed-off-receipts (which can transfer the title), locate canonical title and compression tip, falling back to titled row. Determine root via its compression lineage, falling back to session ID. Check root has exact `Bot Chat`, `created_source` in `{cli,tui,gui,desktop,oneshot,tool,acp}`, and `_messaging_platform` accepts source. No entry or same root → no action. See `v1.0.2:persistence/authority/vocabulary.py:40`, `v1.0.2:gateway/session_route_recovery.py:33–41`.
2. Set `label='API'` for empty/api_server/bot_peer_dm else source. Name `Bot Chat (<label> <sid>)`; if over MAX_TITLE_LENGTH truncate to first MAX−2 plus `…)`. CAS `UPDATE sessions SET title=?, title_source=?, hidden=0 WHERE id=? AND title='Bot Chat'` with user source (`v1.0.2:persistence/sqlite/conversation/sessions.py:534–541`). Do not fabricate replacement/chat/message or bypass uniqueness on collision.
3. Stopped-means-stale: no PID check; strip mutex/logs, recheck durable route/CAS. Never-guess: unresolved plugin or owner route → keep and report, no inferred topology. Non-determinism: none. Fixture: history root S created by gui, now telegram with canonical hidden title; tip route names distinct root R → `Bot Chat (telegram S)`, user, visible; same root, missing route, or already user-renamed → unchanged. Absorbs `0.22.5__0.22.6.stores.md:L51`.

- Verified: Across every release in `src/hermes_upgrade/__init__.py:8–33`, compare `git show TAG:<path>` for the named functions and callees, including absent files. AST comparisons of `compact_settled_api_payloads`, `release_handed_off_receipts`, and `release_superseded_bot_chat_at_boot` first find them at 0.22.1/0.22.6/0.22.6; all switch owner code at 0.23.3. Compare `git diff v0.23.2 v0.23.3 -- gateway/session_{api_media,local_recovery,bot}.py persistence/sqlite session_rules/api_payloads.py`; `git diff v0.23.5 v0.23.6 -- persistence/sqlite/authority/{_admission_owner,_runtime}.py`; `git diff v0.23.6 v1.0.0 -- persistence/sqlite/{authority/_runtime,gateway/_local_lineage}.py`. Do not treat type hints, log wording, indexed vs unindexed equivalent lookups or a storage API move alone as different encoded data.
- Also absorbs: `1.0.0__1.0.1.stores.md:L142`.

### local-adopt-untracked-compression

Residual (G09): Use target builtin vocabulary where conclusive, even if later removed. For unresolved registrations retain receipt, title, source and tip as one set. No fallback displacement or adoption. See `gateway-lane-identity` in PASSES.md §4.

Left for Hermes (G18): Keep policy and blank-scope route at the same tip and revision. Startup scans open, compression-ended, pending and close records. Ended idle rows can retry on restore; only matching children advance.

|First|Last|Behaviour and source|
|---|---|---|
|0.22.3|0.22.5|Exact stored receipt, local path and identity; absent lineage seeded from lookup id. Only an absent origin profile may be supplied from already matched home/route, never an explicitly different one (`v0.22.3:gateway/session_local_recovery.py:82–98`); this identity check carries forward. `v0.22.3:hermes_state_local_lineage.py:55–68,100–164`.|
|0.22.6|0.23.0|Boot enumerates open/missing or compression-ended tips, pending admissions or stored close; other receipts remain eligible on actual restore. Later variants retain this selector. `v0.22.6:gateway/session_local_recovery.py:93–123,402–411,448–453`.|
|0.23.1|0.23.2|Use minting path for identity check, permit moved home with valid route namespace; absent lineage starts at receipt.session_id. `v0.23.1:gateway/session_local_recovery.py:112–131`; `v0.23.1:hermes_state_local_lineage.py:138–170`.|
|0.23.3|0.23.5|Compare parsed binding record; refuse malformed stored expectation inside writer. `v0.23.3:persistence/sqlite/authority/_local.py:310–340`.|
|0.23.6|1.0.2|Preferred continuation excludes unadopted worker attached to a non-worker chat. `v0.23.6:persistence/sqlite/conversation/_store/compression.py:29–58`.|

- S / boot or restore of local binding, after owner and receipt available, before rejecting stale lineage. Introduced 0.22.3; last carried 1.0.2. Different from adopting a previously unrouted session, and from creating a new compression child. `v0.23.6:gateway/session_local_startup.py:131`.
- 0.22.3 — `v0.22.3:hermes_state_local_lineage.py:55-68,100-164`. Require raw receipt equals expected checked copy; missing lineage starts at lookup session_id. Read exact `scope=''` route still naming receipt tip, not filesystem scope. Walk persisted compression children in batches until exhaustion; reject cycle, nonmatching route, chat_id (logical id), or user_id (principal). No synthetic continuation.
- 0.23.1 — `v0.23.1:hermes_state_local_lineage.py:138-170`: missing lineage now starts with receipt.session_id; validated copy of receipt instead of mutation in place.
- 0.23.3 — `v0.23.3:persistence/sqlite/authority/_local.py:269-340`: compare typed binding_record with expected checked binding, malformed/mismatch skip. In write transaction fence epoch, rerun read-only needed proof, append children in order, change entry.session_id to last child, validate complete lineage, update blank-scope route and `gateway.local_policy.v1:<logical-id>`, increment logical sessions.runtime_revision once. No update to `gateway.local_legacy.v1:*`. Completion = both references at proven tip and lineage includes all verified hops. Fixture R→C→D, all same route/chat/principal, routing still R → `[R,C,D]`, both targets D, revision +1 once; wrong owner, missing route or cycle → no write. Use existing durable authorized binding; if caller proof not reproducible, owe. No acquiring fake runtime epoch. `v1.0.2:persistence/sqlite/authority/_local.py:304-352`. Absorbs `0.23.0__0.23.1.stores.md:L114`, `0.23.5__0.23.6.stores.md:L113`.

1. Enumerate existing local receipt IDs as target does: 0.22.3 reads all keys with the policy prefix (`v0.22.3:gateway/session_local_recovery.py:354–358`). Latest boot scan includes target with NULL ended_at (also a missing LEFT JOIN), ended compression, outstanding queued/started/unknown admissions or an existing viewer-close key (`v1.0.2:persistence/sqlite/authority/_local.py:210–225`); an ended inactive receipt can still be checked on first restore. Never infer that every closed receipt must be deleted. `v1.0.2:gateway/session_local_recovery.py:161–175,538ff`; `v1.0.2:gateway/session_local_adoption.py:26–80`. Check principal/request hash or legacy session ID, profile, source, namespace, stored entry. Do not insert an adoption receipt for an unknown session. Gateway handoff/closed-receipt rules precede this step where carried.
2. Starting at entry.session_id, repeatedly walk preferred compression steps in bounded batches to true end (one cap is not end). Seen includes existing lineage; cycle/empty path → no adoption. Require each child's `(session_key,chat_id,user_id)==(receipt.route,receipt.session_id,receipt.principal_id)` and matching scope `''` routing row still naming tip. Repeat check in write txn with expected binding. Copy full target validation of lineage (including reset boundaries), never just append the first child. `v1.0.2:persistence/sqlite/authority/_local.py:263–348`.
3. Replace only entry.session_id and append children to prior `lineage` or `[logical_id]`; retarget route JSON in scope `''`, update existing policy JSON, `UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=?` for logical session, atomically (`v1.0.2:persistence/sqlite/conversation/_store/local_lineage.py:16–53`). Completion: validated receipt tip and route equal final child; no further adoptable steps. No new release marker. Stopped: retain epoch/expected-identity semantics; do not start an epoch. Never-guess: if namespace/identity/owner cannot be established, leave receipt and owe; a foreign/cyclic/invalid chain is not an invitation to merge.
4. Fixture: receipt `[p]`, p ended compression, route→p, inputs c,d with matching identity → `[p,c,d]`, both targets d, one revision increment, unrelated JSON retained. Swap one principal → no change. Move home → before 0.23.1 refuse; thereafter validate minting path and current route namespace. With non-worker chat parent and an unadopted worker sibling, exclude the worker from preferred continuation only from 0.23.6. Absorbs `0.22.3__0.22.4.md:L114`.

- Absorbs: `0.22.1__0.22.3.stores.md:L79,L86`; `0.23.4__0.23.5.md:L157`; `0.23.5__0.23.6.stores.md:L110`.

- Sources and absorbed entries: `v0.22.3:hermes_state_local_lineage.py:55–66,103–163`; `v0.22.3:gateway/session_local_adoption.py:26–66`; `git show 67c9a47c026 -- gateway/session_local_recovery.py`; `v0.23.6:persistence/sqlite/authority/_local.py:263–348`.

- Absorbs: `0.22.5__0.22.6.stores.md:L58`.

### gateway-forget-finished-closes

**Inputs.** Installation data: stored viewer closes, local receipts, target sessions, admissions and worker executions of one `state.db`. Release constants: key prefixes, pending statuses. Unavailable: none. Machine facts: none.

|First|Last|Behaviour|First source|
|---|---|---|---|
|0.23.6|1.0.2|Delete every stored close with nothing left to finish, in one owner write. The statement and its caller are the same text at all four targets.|`v0.23.6:gateway/session_local_startup.py:127–133`; `v0.23.6:persistence/sqlite/authority/_runtime_ends.py:102–126`|

- Datum / scope: `state.db` `state_meta` / each-home. Trigger: every start of the owning gateway (class (a)), inside the receipt preparation, after `adopt_local_compressions` and before any receipt is read (`v1.0.2:gateway/session_local_startup.py:125–131`). Introduced 0.23.6; last carried 1.0.2. `git grep forget_finished_closes v0.23.5` finds nothing: through 0.23.5 a start restores the session and settles its close itself. Coordinator ruling OB-C1 (2026-12-22): migrate as if each version ran.
- Needed: a key `gateway.viewer_close.v1:<sid>` whose receipt `gateway.local_policy.v1:<sid>` is valid JSON and whose `entry.session_id` names a stored session with `ended_at` set and `end_reason` other than `compression` (NULL counts as other); no `session_admissions` row of `<sid>` in queued, started, unknown; no `worker_executions` row of `<sid>` or of the target in registered, running, unknown. Marker: the key is gone.

1. Run the exact statement `v1.0.2:persistence/sqlite/authority/_runtime_ends.py:102–126` (LIKE prefix, SQL joins, one transaction). Do not end a session, complete a close, or touch the receipt. A missing or undecodable receipt, an open, compression-ended or absent target, or pending work keeps the close for the start's own recovery (`v1.0.2:gateway/session_viewer_close.py:135–151`).
2. Stopped-means-stale: strip the epoch check only; stored admissions and workers count as pending as stored. Non-determinism: none.
3. Fixture: receipt O→T, T ended `agent_close`, close O → key deleted, receipt and session unchanged. T open, ended by compression, or with a queued admission of O or a running worker of O or T → byte-identical. 0.23.5 with the same data → unchanged.

### gateway-create-directory

- Datum / scope: `channel_directory.json` / each-home. Trigger: Gateway discovery reaches publication with resolved adapter lists, sessions and labels.
- Introduced: 0.20.0. Last carried: 1.0.2. Needed: the trigger is proved and the directory is missing or its platform projection differs from the fully determined result. Compare actual aliases and session-derived labels as well as adapter data (`v1.0.2:gateway/channel_directory.py:135–175`). A clock change alone never qualifies.
- Fresh content and generator: FRESH.md §3, Files and directories. Run after route resolution and prompt-index, before any final receipt. Prompt completion is a tie-breaker, not a source of channel data.

|First|Last|Behaviour|Source|
|---|---|---|---|
|0.20.0|1.0.2|Publish the discovered platforms and actual update time.|`v2026.8.3:gateway/channel_directory.py:142–209`|

1. Test the original inputs and each member’s level before staging. Treat locks as stale; report unknown inputs instead of substituting defaults.
2. Build the directory from actual discovery results. Unavailable remote lists are unknown, not empty.
3. Reopen and verify the specified content, mode and any indexes. The output itself is the completion marker, not an installation version. Compare generated times or IDs by format and stability on reread, not by fixture value.

Fixture: with the stated trigger and no output, expect the matching image from FRESH.md §3 (Files and directories) and no second write. Without the trigger expect no creation. This absorbs the FRESH.md §2 inventory entry for `channel_directory.json`. Verify the spans with `git show TAG:gateway/channel_directory.py` at the cited generators.

## 4. Order within the area

One topological order (independent surfaces need not run synchronously):

1. Update summary: multiplex-consume-notice.
2. Writable conversation open: state-declared-schema (base), routing-heal-primary-key, usage PK and reset-marker repairs, then deferred portion of state-declared-schema. Coordinate with state-schema/FTS/row backfills; never run two competing canonical DDL passes.
3. Surface start: gateway-seed-container-intent, gateway-persist-run-intent, multiplex-persist-default. SessionStore: routing-import-mirror, routing-normalize-entry (when publishing that snapshot), routing-restore-origin, routing-strip-retired-mirror, routing-restore-captured-owner, routing-heal-ended-peer; then routing-adopt-slack-peer on proven access. On authority boot after owner and compression provenance: gateway-release-handed-off-receipts → gateway-displace-superseded-bot-title → local-adopt-untracked-compression on eligible restore (`v1.0.2:gateway/session_authority.py:1885–1892`) → from 0.23.6 gateway-forget-finished-closes (`v1.0.2:gateway/session_local_startup.py:125–131`). Gateway startup retains the early retired-mirror save even when the public first-touch alternative changes at 1.0.1 (`1.0.0__1.0.1.stores.md:L56`).
4. Feature opens: telegram-topics-v3 (through 0.21.0 telegram-topics-v2 instead); delivery-create-base then delivery-add-adapter-profile when carried. Rooms: rooms-reconcile-authority, rooms-import-pre-isolation, rooms-handoff-standalone (ensure base on destination too), rooms-driver-schema, rooms-replica-schema, rooms-policy-schema, rooms-policy-replay, rooms-attachment-schema, rooms-work-source-schema, rooms-work-authority-v3. Through 1.0.0 rooms-work-pending-schema instead of v3 on work initializer. Do not interpret that sequence as authorizing first-use writes. Repeat handoff after ready. After route resolution run gateway-create-directory on actual discovery.
5. Conditional matching requests: rooms-adopt-legacy-authority, local-adopt-legacy-session. No manufactured request to force settlement.

Cross-area prerequisites (base = target state declarations before their deferred indexes; a dependency never authorizes creating an unused store):

|Consumer|Input|Phase / condition|
|---|---|---|
|multiplex-persist-default|config: raw root topology setting and per-profile settings; credentials: override evidence|Use effective home roster and config pass before deciding. Never turn unknown service/override status into authorization to write the default. `v1.0.2:hermes_cli/gateway_multiplex_mode.py:61–75,147–243,253–283`.|
|gateway-persist-run-intent|config: multiplex and standalone topology|After applicable root seed and known topology; never synthesize an s6 slot. `v0.23.6:hermes_cli/container_boot.py:105–157,314–348`.|
|routing-restore-captured-owner|state-backfills and ladder session provenance in routed home|After sessions-owner-profile, sessions-reset-child-marker where reopening, state-rung-34 handoff marker, mirror import and origin restore; before generic peer fallback. `v0.23.6:gateway/session.py:1012–1039,1142–1160`; `v1.0.2:gateway/session_recovery.py:38–94`.|
|local-adopt-untracked-compression|state-backfills compression children, state-schema revisions|After base, sessions-owner-profile and sessions-compression-source, and matching local binding; before invalidating stale lineage. `v1.0.2:gateway/session_local_adoption.py:26–80`; `v1.0.2:persistence/sqlite/authority/_local.py:263–352`.|
|local-adopt-legacy-session|core session rows and owning native profile|After base/owner provenance; only known authorized caller and unrouted session. `git grep -n 'def adopt_legacy_session' v1.0.2 -- persistence gateway`.|
|routing-heal-ended-peer, routing-restore-origin, routing-adopt-slack-peer|state-schema/backfills: session identity, origin, end reasons|After base, applicable sessions-owner-profile and route import; heal-ended-peer after captured-owner repair. `v1.0.2:gateway/session_recovery.py:195–239,298–357,423–453`; `v0.23.6:gateway/session.py:1012–1039`.|
|rooms-handoff-standalone|home-layout durable install identity|On real demand use `install-publish-identity` before handoff. A new ID cannot authorize a former room or fence. Room schema/import precedes handoff. `v0.22.6:gateway/hosted_rooms_legacy_import.py` (`git grep -n handoff_gateway_id v0.22.6 -- gateway`); `v1.0.2:hermes_cli/install_identity.py:55–85`.|

## 5. Membership table

`0.20.0` denotes a variant already at the floor; empty means not carried, not “run the previous version”.

|routine|0.20.1|0.20.2|0.20.3|0.20.4|0.20.5|0.20.6|0.21.0|0.21.1|0.21.2|0.21.3|0.21.4|0.21.5|0.21.6|0.21.7|0.22.0|0.22.2|0.22.1|0.22.3|0.22.4|0.22.5|0.22.6|0.22.7|0.23.0|0.23.1|0.23.2|0.23.3|0.23.4|0.23.5|0.23.6|1.0.0|1.0.1|1.0.2|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|multiplex-consume-notice||||||||||||0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|
|routing-heal-primary-key|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|0.21.4|
|gateway-seed-container-intent|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|gateway-persist-run-intent|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|multiplex-persist-default||||||||||||0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.21.5|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|0.23.4|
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
|local-adopt-untracked-compression||||||||||||||||||0.22.3|0.22.3|0.22.3|0.22.6|0.22.6|0.22.6|0.23.1|0.23.1|0.23.3|0.23.3|0.23.3|0.23.6|0.23.6|0.23.6|0.23.6|
|gateway-release-handed-off-receipts|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.23.1|0.23.1|0.23.3|0.23.3|0.23.3|0.23.6|0.23.6|0.23.6|0.23.6|
|gateway-forget-finished-closes|||||||||||||||||||||||||||||0.23.6|0.23.6|0.23.6|0.23.6|
|gateway-displace-superseded-bot-title|||||||||||||||||||||0.22.6|0.22.6|0.22.6|0.23.1|0.23.1|0.23.1|0.23.1|0.23.1|0.23.6|0.23.6|0.23.6|0.23.6|
|gateway-create-directory|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|
|delivery-create-base|0.20.0|0.20.0|0.20.0|0.20.0|0.20.0|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|0.20.6|
|rooms-router-claims-schema|||||||||||||||||||||||0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|0.23.0|

## 6. Left to Hermes

|Action / class|End-release compatibility, dependencies, verdict|
|---|---|
|JSONL transcript append/read, exports and recovery; derived/recovery|Old JSONL isn't the routing map. `git grep -n 'jsonl' v1.0.2 -- gateway/session*.py`; no section 3 step consumes it. Preserve all bytes. **leave**.|
|Gateway PID, heartbeats, hygiene, lease acquisition/expiry, admissions and mailbox redelivery; runtime|`v1.0.2:persistence/sqlite/_schema_ddl.py:316-369,383-446`; runtime holders aren't a version. No old rows required to be removed before declarations. **leave**. Spec: `0.22.1__0.22.3.stores.md:L64`.|
|Delivery recovery/prune; in-flight/retention|`v1.0.2:persistence/sqlite/gateway/_delivery_ledger.py:56-85,99-112`; accepts NULL adapter_profile; no offline claim/send or invented outcome. **leave**.|
|Inbox mark-read/continue; operator action|`v1.0.2:gateway/session_inbox.py:1-17,60-75`; older finished run remains readable, first continuation legitimately changes policy. Not needed for partial index. **leave**.|
|Room attachment event commitment/expiry, replica replication, driver leases, owed grant revoke; in-flight|`v1.0.2:persistence/sqlite/gateway/hosted_room_attachments.py:303-335`, `v1.0.2:persistence/sqlite/gateway/_hosted_rooms_schema.py:111-126`; accepts old refs after schema prep. No fabricated bodies, dispatch, expiry, grants or admissions. **leave**.|
|Router claims; lazy runtime|`v0.23.0:tui_gateway/hosted_room_router_call.py:85-125`; `v1.0.2:persistence/sqlite/gateway/hosted_rooms.py:67-72,471-508`. First actual router use creates `hosted_room_router_claims(room_id,discussion_event_id,owner,expires_at,PRIMARY KEY(room_id,discussion_event_id))`. The first-use DDL belongs to rooms-reconcile-authority; no rows are inserted, renewed or released offline. Handoff and legacy copy explicitly exclude this table. **leave**.|
|`agent:main:` vs named main; compatibility/opt-in|0.21.3 `agent:main~:` separates named `main` from default; old namespace ambiguous, not a wholesale rekey. At 0.23.6 local receipt twin can be accepted in memory for matching suffix/entry/profile. Explicit sessions repair-profiles rekeys durable rows; no blanket boot conversion. `0.21.2__0.21.3.md:L81`; `0.23.5__0.23.6.stores.md:L161`–`L162`; `v1.0.2:persistence/sqlite/admin/profile_repair.py:69`. |
|Unavailable platform/opaque scope and native actor, unsigned owner or deployment mode; externally determined|Most recent tagged paths in corresponding routines still support conditional read/resume. Do not substitute current user, guessed workspace, runtime owner, container mode or random install id. None of those is needed for base DDL. See `gateway-routing-scope`, `gateway-lane-identity`.|
|Dropped pending-work migration; would strand old producer-less evidence|1.0.1+ neither repairs nor removes pending. **pull in** `rooms-work-pending-schema` only through final carrier 1.0.0; preserves bytes for later releases. `v1.0.0:persistence/sqlite/gateway/_hosted_work.py:58-184`; `v1.0.2:persistence/sqlite/gateway/_hosted_work.py:59-164`.|

|Class|Final reader, oldest shape and dependencies|Verdict|
|---|---|---|
|platform routing preferences|Preserve alias map, voice modes and remembered thread IDs. Named-profile voice rekey is an explicit repair, not evidence that every unscoped key belongs to a particular profile. No state.db routing import requires rewriting the preferences. `v1.0.2:gateway/channel_directory.py:45`; `v1.0.2:hermes_cli/sessions_repair_profiles.py:14,40`; `v1.0.2:gateway/platforms/helpers.py:418–438`.|leave|
|recovery / delivery|Dead-target map is written on mark/clear; pending flush contains actual interrupted delivery; boot and notice histories measure live restarts. Accept persisted files through the respective readers; old queued messages may await real delivery. Do not send, discard, fabricate a boot, or clear a negative delivery record offline. `v1.0.2:gateway/dead_targets.py:51–94`; `v1.0.2:gateway/shutdown_flush.py:415,533`; `v1.0.2:gateway/restart_loop_guard.py:50–61,129–145`; `v1.0.2:gateway/lifecycle_ledger.py:42`.|leave|

The only user-facing notices for this area are `gateway-routing-scope`, `gateway-lane-identity`, `gateway-lane-title`, `gateway-ledger-multiplex-pending` (PASSES.md §4). Apply the listed predicates, not mere file presence.

## 7. Capabilities and engine gaps

SQLite: transactions/savepoints, PRAGMA table_info/foreign_key_list, FK enforcement enabled **before** transactions for hosted/topic rebuilds, UPSERT, partial and expression indexes, JSON functions (including guarded extraction), SQLite BLOB byte lengths. No FTS5, trigram or writable_schema required by this area itself. `engine/api.py:105-113` hands out staged connections initially FK off. Use read-only peer connections; never ATTACH an original for writing or import arbitrary triggers as trusted code. Rebuilds must preserve genuine feature trigger DDL; fail safely on unsupported/custom destructive conflicts.

`HomeView` lacks a logical original canonical/real path for `_routing_scope`, file identity comparison and source filesystem permission setter for newly created 0600 pairing/mirror files (`engine/api.py:28-113`). A staged path is NOT the old route scope. One Step.datum cannot gate both paths of a handoff, nor both source J and destination S, nor each member of a family. Bind placement-specific units and explicitly compare both evidence levels; do not skip a dormant room projection by an unrelated higher S marker. No actor, container argv, runtime credentials, install-time config overlays or host-owner subject in StepContext. For G12 obtain the current OS user subject and clock at conversion, not a past actor; retryable failures require notices distinguishable from boolean needed to avoid endless loops. Failure after stage-local demotion must be distinguished from success/atomic tool rollback.

## 8. Unknowns

- UNKNOWN: exhaustive semantic boundaries of `SessionEntry` serialization/normalization, old peer recovery, and deployment-dependent multiplex blockers; tag-specific codecs and guards must not be replaced with a single end-release serializer. No proof an unscoped unknown route belongs to a particular installed profile or platform.
- UNKNOWN: complete per-release effect of policy event-handler changes on every retained bounded history, especially 0.21.1 deferred retry, 0.23.3 persistence cutover, and later roster-aware reads. Stamps 1/4/5 and reset/drain boundaries are verified; handler parity must be tested separately.
- UNKNOWN: how the engine supplies original canonical paths, protected write mode, host-owner/installation identity, safe dynamic DDL, authoritative deployment inputs and independent sub-datum level gates. No synthetic owner or launch decision is safe.
- UNKNOWN: unversioned floor-vs-older discriminator where floor itself accepts the same byte shape, exact error recovery for damaged customized schemas, and a deterministic winner for tied timestamps in a nonstock duplicate-PK rebuild. No Hermes runtime or network used for verification.
